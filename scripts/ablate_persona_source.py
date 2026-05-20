"""Persona-source ablation.

Re-runs the full pipeline with multiple `source_mix` configurations to
quantify how much persona-source choice affects simulator output quality
and downstream model rankings.

For each mix:
  1. Build a 1k pool from that mix.
  2. Generate K dialogues with a fixed simulator + a *single* probe target
     model (default: claude-sonnet-4-6).
  3. Compute simulator-quality proxies (proposed in rebuttal §4):
       - persona-faithfulness  : LLM judge on (persona, dialogue) pairs.
       - intent diversity      : entropy over emitted explicit-intent labels.
       - utterance diversity   : self-BLEU on user utterances (lower = better).
  4. Emit a comparison table.
"""
from __future__ import annotations
import argparse
import sys
from itertools import combinations
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from eyt_bench.utils.io import load_config, write_json

# NOTE: implementation deferred — see docs/PROJECT_STATUS.md.

def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--mixes",  nargs="+", required=True,
                    help="Names of preset mix files in configs/personas/")
    ap.add_argument("--out",    required=True)
    args = ap.parse_args()
    print("[ablation] STUB — see docs/PROJECT_STATUS.md for implementation plan.")


if __name__ == "__main__":
    main()
