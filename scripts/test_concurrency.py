"""Concurrent smoke test for the two production gateway models.

Loads the model entries named ``claude-opus-4-7`` and ``gemini-3-pro`` from
configs/models/all.yaml, fires N requests at each in parallel through a
ThreadPoolExecutor, and prints per-call latency + a preview of the answer.

Usage:
    cd /data/paper_fixing/new_pro
    python scripts/test_concurrency.py            # default: 4 calls per model
    python scripts/test_concurrency.py -n 8 -w 8  # 8 calls, 8 workers
"""
from __future__ import annotations
import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eyt_bench.model_adapter import build_from_config  # noqa: E402

# Internal gateway shared by both providers (see api_call/cld_api.py and
# api_call/gemini_api.py). Hard-coded here so the smoke test is runnable
# without any external env setup.
ANTHROPIC_KEY = "sk-CySul7uu0tR0EenPBKFWd91C8D5IVpfLBUV6nTR12xdPZTc7"
GEMINI_KEY = "sk-zmchD8YsvEOvEAzV972gcXHEqInfm5poNnOO17N7ZqhDhccs"

PROMPTS = [
    "请用一句话解释什么是人工智能",
    "用一句话说明监督学习和无监督学习的区别",
    "什么是 Transformer？请简要回答",
    "RLHF 在大模型训练中扮演什么角色？一句话",
    "解释什么是 Prompt Engineering，一句话",
    "讲一句关于注意力机制的核心思想",
    "用一句话概括 Chain-of-Thought",
    "用一句话讲讲 MoE 架构的好处",
]


def load_model(name: str) -> dict:
    cfg_path = ROOT / "configs" / "models" / "all.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        entries = yaml.safe_load(f)
    for e in entries:
        if e["name"] == name:
            cfg = {k: v for k, v in e.items() if k != "name"}
            return cfg
    raise KeyError(f"model entry '{name}' not found in {cfg_path}")


def make_call(adapter, label: str, idx: int, prompt: str) -> dict:
    t0 = time.perf_counter()
    try:
        text = adapter.chat([{"role": "user", "content": prompt}])
        return {
            "label": label,
            "idx": idx,
            "ok": True,
            "latency": time.perf_counter() - t0,
            "preview": (text or "").strip().replace("\n", " ")[:160],
        }
    except Exception as exc:  # noqa: BLE001
        return {
            "label": label,
            "idx": idx,
            "ok": False,
            "latency": time.perf_counter() - t0,
            "error": f"{type(exc).__name__}: {exc}",
        }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("-n", "--num-calls", type=int, default=4,
                   help="number of calls per model")
    p.add_argument("-w", "--workers", type=int, default=8,
                   help="thread pool size")
    args = p.parse_args()

    os.environ["ANTHROPIC_API_KEY"] = ANTHROPIC_KEY
    os.environ["GEMINI_API_KEY"] = GEMINI_KEY

    claude_cfg = load_model("claude-opus-4-7")
    gemini_cfg = load_model("gemini-3-pro")

    claude = build_from_config(claude_cfg)
    gemini = build_from_config(gemini_cfg)

    jobs = []
    for i in range(args.num_calls):
        prompt = PROMPTS[i % len(PROMPTS)]
        jobs.append(("claude-opus-4-7", claude, i, prompt))
        jobs.append(("gemini-3-pro",    gemini, i, prompt))

    print(f"firing {len(jobs)} requests with {args.workers} workers...\n")
    t0 = time.perf_counter()
    results = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(make_call, ad, lbl, i, pr) for lbl, ad, i, pr in jobs]
        for fut in as_completed(futures):
            r = fut.result()
            results.append(r)
            tag = "OK " if r["ok"] else "ERR"
            body = r.get("preview") or r.get("error", "")
            print(f"  [{tag}] {r['label']:<18} #{r['idx']}  {r['latency']:6.2f}s  {body}")
    wall = time.perf_counter() - t0

    print()
    by_model = {}
    for r in results:
        d = by_model.setdefault(r["label"], {"ok": 0, "err": 0, "lat": []})
        d["ok" if r["ok"] else "err"] += 1
        d["lat"].append(r["latency"])
    for label, d in by_model.items():
        avg = sum(d["lat"]) / len(d["lat"])
        print(f"  {label:<18} ok={d['ok']:<3} err={d['err']:<3} avg_latency={avg:.2f}s")
    print(f"\ntotal wall time: {wall:.2f}s")

    failed = [r for r in results if not r["ok"]]
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
