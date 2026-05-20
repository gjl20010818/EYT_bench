"""Parallel-range downloader for a HuggingFace repo, resumable.

For each LFS/xet file in the repo: opens N parallel HTTP Range connections,
each fetching a slice. Writes via os.pwrite at the chunk's offset, so all
threads can write to the same file concurrently. Resumable: skips byte
ranges already fully written.

Target: 4-8x faster than huggingface_hub serial chunk path on this cluster,
where the bottleneck is xet-bridge per-connection throttling, not aggregate
bandwidth.
"""
from __future__ import annotations
import argparse
import os
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from huggingface_hub import HfApi, hf_hub_url
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

CHUNK_MB = 64
NUM_WORKERS = 16
HEAD_TIMEOUT = 60
READ_TIMEOUT = 120

_print_lock = threading.Lock()
def log(msg: str) -> None:
    with _print_lock:
        print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def make_session() -> requests.Session:
    s = requests.Session()
    retry = Retry(
        total=8,
        backoff_factor=1.5,
        status_forcelist=[500, 502, 503, 504, 408, 429],
        allowed_methods=["GET", "HEAD"],
        raise_on_status=False,
    )
    s.mount("https://", HTTPAdapter(max_retries=retry, pool_connections=64, pool_maxsize=64))
    return s


def fetch_range(session: requests.Session, url: str, fd: int, start: int, end: int,
                token: str | None, attempt_budget: int = 6) -> int:
    """Fetch byte range [start, end] (inclusive) and write to fd at offset start.
    Returns bytes written. Retries on transient errors."""
    headers = {"Range": f"bytes={start}-{end}"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    last_exc = None
    for attempt in range(attempt_budget):
        try:
            with session.get(url, headers=headers, stream=True, timeout=(HEAD_TIMEOUT, READ_TIMEOUT)) as resp:
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {resp.status_code}: {resp.text[:200]}")
                written = 0
                offset = start
                for chunk in resp.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        os.pwrite(fd, chunk, offset)
                        offset += len(chunk)
                        written += len(chunk)
                expected = end - start + 1
                if written != expected:
                    raise RuntimeError(f"short read: got {written}, expected {expected}")
                return written
        except (requests.exceptions.RequestException, RuntimeError, OSError) as e:
            last_exc = e
            wait = min(30, 2 ** attempt)
            log(f"  range[{start}..{end}] attempt {attempt+1}/{attempt_budget} {type(e).__name__}: {str(e)[:120]}; retry in {wait}s")
            time.sleep(wait)
    raise RuntimeError(f"range[{start}..{end}] failed after {attempt_budget} attempts: {last_exc}")


def download_file(repo_id: str, filename: str, local_dir: Path, token: str | None,
                  num_workers: int, chunk_mb: int) -> None:
    local_path = local_dir / filename
    if local_path.exists():
        log(f"skip (already present): {filename}")
        return
    local_path.parent.mkdir(parents=True, exist_ok=True)

    incomplete_path = local_path.with_suffix(local_path.suffix + ".incomplete")
    session = make_session()

    # Resolve the redirect (HF -> cas-bridge presigned URL) — has 1h expiry.
    api_url = hf_hub_url(repo_id, filename)
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    log(f"HEAD {filename} ...")
    h = session.head(api_url, headers=headers, allow_redirects=True, timeout=HEAD_TIMEOUT)
    h.raise_for_status()
    final_url = h.url
    total_size = int(h.headers["Content-Length"])
    log(f"  total={total_size/1024/1024/1024:.2f} GB, final URL host={final_url.split('/')[2]}")

    # Ensure the file exists at full size (sparse) so pwrite to high offsets works.
    if incomplete_path.exists():
        existing = incomplete_path.stat().st_size
        if existing < total_size:
            # extend
            with open(incomplete_path, "r+b") as f:
                f.truncate(total_size)
        log(f"  resuming from existing .incomplete ({existing/1024/1024/1024:.2f} GB on disk)")
    else:
        # sparse-allocate
        with open(incomplete_path, "wb") as f:
            f.truncate(total_size)
        existing = 0

    # Determine ranges to fetch. We always re-fetch the last 64 MB beyond
    # `existing` to handle a possibly-truncated tail write. Simpler heuristic:
    # split the entire [0, total) into chunks; skip whole chunks that are
    # entirely below `existing - chunk` (definitely already written) — but
    # in practice the previous downloader wrote sequentially so [0, existing)
    # is contiguous and good.
    chunk_bytes = chunk_mb * 1024 * 1024
    # Re-fetch the last 16 MB of the prior partial in case it was mid-write.
    resume_from = max(0, existing - 16 * 1024 * 1024)
    ranges = []
    pos = resume_from
    while pos < total_size:
        end = min(pos + chunk_bytes - 1, total_size - 1)
        ranges.append((pos, end))
        pos = end + 1
    log(f"  splitting [{resume_from}, {total_size}) into {len(ranges)} chunks × ~{chunk_mb} MB, {num_workers} workers")

    fd = os.open(str(incomplete_path), os.O_WRONLY)
    t0 = time.time()
    bytes_done = 0
    bytes_lock = threading.Lock()

    def worker(rng):
        nonlocal bytes_done
        n = fetch_range(session, final_url, fd, rng[0], rng[1], token)
        with bytes_lock:
            bytes_done += n
        return n

    try:
        with ThreadPoolExecutor(max_workers=num_workers) as pool:
            futures = {pool.submit(worker, r): r for r in ranges}
            n_done = 0
            for fut in as_completed(futures):
                fut.result()
                n_done += 1
                if n_done % 10 == 0 or n_done == len(ranges):
                    elapsed = time.time() - t0
                    rate = bytes_done / 1024 / 1024 / max(elapsed, 1)
                    log(f"  {n_done}/{len(ranges)} chunks done, {bytes_done/1024/1024/1024:.2f} GB this session, {rate:.1f} MB/s")
    finally:
        os.close(fd)

    # All ranges done -> move .incomplete to final path
    incomplete_path.rename(local_path)
    log(f"DONE {filename} in {(time.time()-t0)/60:.1f} min")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id")
    ap.add_argument("local_dir")
    ap.add_argument("--files", nargs="+", help="specific filenames to fetch (else: all LFS files in repo)")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN"))
    ap.add_argument("--num-workers", type=int, default=NUM_WORKERS)
    ap.add_argument("--chunk-mb", type=int, default=CHUNK_MB)
    args = ap.parse_args()

    local_dir = Path(args.local_dir)
    local_dir.mkdir(parents=True, exist_ok=True)

    api = HfApi()
    repo_files = api.list_repo_files(args.repo_id, token=args.token)
    if args.files:
        files = [f for f in args.files if f in repo_files]
    else:
        files = [f for f in repo_files if f.endswith((".safetensors", ".bin", ".pt", ".pth"))]
    log(f"will fetch {len(files)} files: {files}")

    # Also pull small metadata files via standard HF cache (they're tiny, single-threaded is fine).
    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(local_dir),
        token=args.token,
        allow_patterns=["*.json", "*.md", "*.txt", "tokenizer*", "*.jinja", ".gitattributes", "config*", "generation_config*"],
        max_workers=8,
    )

    rc = 0
    for f in files:
        try:
            download_file(args.repo_id, f, local_dir, args.token, args.num_workers, args.chunk_mb)
        except Exception as e:  # noqa: BLE001
            log(f"FAILED {f}: {type(e).__name__}: {e}")
            rc = 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
