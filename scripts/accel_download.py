"""Accelerated HF snapshot_download for one repo.

Wraps huggingface_hub.snapshot_download with the speed tweaks that actually
matter on this cluster, where the bottleneck is repeated ReadTimeouts
against cas-bridge.xethub.hf.co:

  - HF_HUB_ENABLE_HF_TRANSFER=1  (rust transfer + parallel range requests)
  - HF_HUB_DOWNLOAD_TIMEOUT=300  (default 10s is way too tight for xet)
  - HF_XET_NUM_CONCURRENT_RANGE_GETS bumped (hf-xet 1.5+)
  - max_workers=16 inside snapshot_download
  - in-process retry loop (idempotent — HF cli resumes from .incomplete)

Resumable: re-running picks up exactly where the previous attempt died.
"""
from __future__ import annotations
import argparse
import os
import sys
import time

# These MUST be set before importing huggingface_hub.
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# hf_transfer hits SSL EOF errors on this cluster's outbound path; the python
# downloader's range-resume is more robust here.
os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "0"
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "300")
os.environ.setdefault("HF_XET_NUM_CONCURRENT_RANGE_GETS", "16")
os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
# longer chunk read deadlines for the xet client
os.environ.setdefault("HF_XET_CHUNK_CACHE_SIZE_BYTES", "16777216")
os.environ.setdefault("HF_HUB_HTTP_TIMEOUT", "300")

from huggingface_hub import snapshot_download
from huggingface_hub.utils import LocalEntryNotFoundError


def download(repo_id: str, local_dir: str, token: str | None, max_workers: int, retries: int) -> int:
    last_exc = None
    for attempt in range(1, retries + 1):
        try:
            print(f"[attempt {attempt}/{retries}] snapshot_download {repo_id} -> {local_dir}", flush=True)
            t0 = time.time()
            snapshot_download(
                repo_id=repo_id,
                local_dir=local_dir,
                token=token,
                max_workers=max_workers,
                resume_download=True,
                # Skip files we don't need for serving + LFS-pointer files
                ignore_patterns=[
                    "*.bin",           # we always prefer safetensors
                    "*.pt",
                    "*.h5",
                    "*.msgpack",
                    "*.onnx",
                    "*.gguf",
                    "*.pth",
                    "consolidated.*",  # llama-style fp16 monolithic
                    "*.pdf",
                    "original/*",
                ],
                etag_timeout=120,
            )
            print(f"[done] {repo_id} in {(time.time()-t0)/60:.1f} min", flush=True)
            return 0
        except KeyboardInterrupt:
            print("[abort] interrupted", flush=True)
            return 130
        except Exception as e:  # noqa: BLE001 - we want broad catch on retries
            last_exc = e
            print(f"[error attempt {attempt}] {type(e).__name__}: {e}", flush=True)
            # back-off before retry
            time.sleep(min(60, 5 * attempt))
    print(f"[fatal] giving up on {repo_id} after {retries} attempts: {last_exc}", flush=True)
    return 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("repo_id")
    ap.add_argument("local_dir")
    ap.add_argument("--token", default=os.environ.get("HF_TOKEN") or None)
    ap.add_argument("--max-workers", type=int, default=16)
    ap.add_argument("--retries", type=int, default=20)
    args = ap.parse_args()
    return download(args.repo_id, args.local_dir, args.token, args.max_workers, args.retries)


if __name__ == "__main__":
    sys.exit(main())
