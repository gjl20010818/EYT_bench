"""Build the EN persona pool from raw downloads.

Usage:
    python scripts/build_persona_pool.py \\
        --config configs/personas/en_1k_balanced.yaml \\
        --out outputs/persona_pool_v1.jsonl
"""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyt_bench.persona.pool_builder import PersonaPoolConfig, build_pool
from eyt_bench.utils.io import load_config, write_json


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg_dict = load_config(args.config)
    # Resolve relative paths against project root; leave absolute paths as-is
    # (personamem-v2 lives outside the repo under /data/paper_fixing/Multiturn_data/...).
    def _resolve(v: str) -> str:
        p = Path(v)
        return str(p if p.is_absolute() else (ROOT / p))
    sources = {k: _resolve(v) for k, v in cfg_dict["sources"].items()}
    cfg = PersonaPoolConfig(
        sources=sources,
        source_mix=cfg_dict["source_mix"],
        sample_size=cfg_dict.get("sample_size", 1000),
        dedup_threshold=cfg_dict.get("dedup_threshold", 0.85),
        embedding_model=cfg_dict.get("embedding_model", "sentence-transformers/all-MiniLM-L6-v2"),
        seed=cfg_dict.get("seed", 13),
        strat_keys=cfg_dict.get("strat_keys", ["occupation_group", "age_bucket"]),
    )
    summary = build_pool(cfg, args.out)
    write_json(Path(args.out).with_suffix(".summary.json"), summary)
    print(f"[done] wrote {summary['n']} personas to {args.out}")
    print(f"       by_source: {summary['by_source']}")


if __name__ == "__main__":
    main()
