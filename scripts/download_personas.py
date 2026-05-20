"""Download open-source persona datasets to persona_data/.

Sources (2026-05 active set):
  - nvidia/Nemotron-Personas-USA (parquet, 1M rows, EN, demographics-rich)
  - bowen-upenn/PersonaMem (already provisioned on disk under
    /data/paper_fixing/Multiturn_data/personamem-v2 — *not* downloaded
    here; left as a note so people know where the data is).

Run:
  HF_ENDPOINT=https://hf-mirror.com python download_personas.py
"""
from __future__ import annotations
import argparse
import os
from pathlib import Path
from huggingface_hub import snapshot_download

DEFAULT_DST = Path(__file__).resolve().parents[1] / "persona_data"

REGISTRY = {
    "nemotron": dict(
        repo_id="nvidia/Nemotron-Personas-USA",
        repo_type="dataset",
        allow_patterns=["*.parquet", "README*", "*.json"],
    ),
}

EXTERNAL_NOTES = {
    "personamem":
        "PersonaMem-v2 is already provisioned under "
        "/data/paper_fixing/Multiturn_data/personamem-v2 — point the persona "
        "config's `sources.personamem` at that path. Not auto-downloaded.",
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", nargs="+", default=list(REGISTRY))
    ap.add_argument("--dst", type=Path, default=DEFAULT_DST)
    args = ap.parse_args()

    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    args.dst.mkdir(parents=True, exist_ok=True)

    for name in args.datasets:
        if name in EXTERNAL_NOTES:
            print(f"[skip] {name}: {EXTERNAL_NOTES[name]}")
            continue
        if name not in REGISTRY:
            print(f"[warn] unknown dataset '{name}', skipping")
            continue
        cfg = REGISTRY[name]
        out = args.dst / name
        out.mkdir(exist_ok=True)
        print(f"[download] {name} <- {cfg['repo_id']} -> {out}")
        snapshot_download(local_dir=str(out), **cfg)
        print(f"[done]     {name}")


if __name__ == "__main__":
    main()
