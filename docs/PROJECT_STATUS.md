# EYT-Bench v2 — Project Status (2026-05-11)

This document tracks what is implemented in `/data/paper_fixing/new_pro` and
what is still TODO. It is the single source of truth for project progress;
please update it whenever a module is added or a TODO is closed.

---

## Implemented modules

| Module                          | Path                                              | State |
|---------------------------------|---------------------------------------------------|-------|
| Persona data downloader         | `scripts/download_personas.py`                    | ✅ working, HF-mirror aware |
| Persona pool builder            | `eyt_bench/persona/pool_builder.py`               | ✅ multi-source merge + dedup + stratified sampling |
| Model-adapter base + registry   | `eyt_bench/model_adapter/base.py`                 | ✅ |
| OpenAI-compatible adapter       | `eyt_bench/model_adapter/openai_adapter.py`       | ✅ (covers OpenAI, DeepSeek, Doubao, Qwen DashScope, vLLM) |
| Anthropic adapter               | `eyt_bench/model_adapter/anthropic_adapter.py`    | ✅ Messages API |
| Gemini adapter                  | `eyt_bench/model_adapter/gemini_adapter.py`       | ✅ google-genai SDK |
| Dummy adapter (for tests)       | `eyt_bench/model_adapter/dummy.py`                | ✅ |
| User simulator                  | `eyt_bench/simulator/user_simulator.py`           | ✅ JSON-output, final-intent aware, balanced emotion taxonomy |
| Dialogue runner                 | `eyt_bench/simulator/dialogue_runner.py`          | ✅ |
| Target model wrapper            | `eyt_bench/target/target_model.py`                | ✅ decoupled predict + respond stages |
| LLM judge + ensemble            | `eyt_bench/judge/llm_judge.py`                    | ✅ Likert {0,0.5,1}, FICR adjudication, mean-merge |
| Objective metrics               | `eyt_bench/metrics/objective.py`                  | ✅ accuracy + intent-drift + FICR |
| Turn-aware weighting            | `eyt_bench/metrics/turn_weighting.py`             | ✅ uniform / warmup_emphasis / exponential, warm-up effect size |
| End-to-end eval driver          | `scripts/run_eval.py`                             | ✅ one-shot loop over targets |
| Configs                         | `configs/{default,personas/en_1k_balanced,models/all,eval/main_en}.yaml` | ✅ |
| Smoke tests                     | `tests/test_smoke.py`                             | ✅ all green with dummy adapter |
| README                          | `README.md`                                       | ✅ |

---

## Data status

| Dataset            | Path                                       | Size  | Status |
|--------------------|--------------------------------------------|-------|--------|
| PersonaChat        | `persona_data/personachat`                 | 196 MB | ✅ |
| Nemotron-Personas  | `persona_data/nemotron`                    | 2.1 GB (partial; 11 parquet shards) | ⏳ in progress via `hf-mirror` |
| PersonaHub         | `persona_data/personahub`                  | — | ⏳ scheduled after Nemotron |

The download command is `HF_ENDPOINT=https://hf-mirror.com python scripts/download_personas.py`.

---

## TODO

### P0 — required to reproduce headline experiments
- [ ] **Verify model id availability for 2026-05** — `configs/models/all.yaml` lists ids
      such as `claude-opus-4-7`, `gpt-5`, `gemini-3-pro`. Replace with the
      *actually released* ids in your environment before running.
- [ ] **API key env vars** — set `ANTHROPIC_API_KEY`, `OPENAI_API_KEY`,
      `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, `VOLC_API_KEY`, `DASHSCOPE_API_KEY`.
- [ ] **vLLM serving for open-source models** — `qwen3-8b`, `gemma-3-27b`,
      `llama-3-3-70b` expect a vLLM server at `http://localhost:800{0,1,2}`.
- [ ] **Persona pool build** — once Nemotron + PersonaHub finish downloading:
      `python scripts/build_persona_pool.py --config configs/personas/en_1k_balanced.yaml --out outputs/persona_pool_v1.jsonl`.
- [ ] **Generation + judging full run** — `python scripts/run_eval.py --config configs/eval/main_en.yaml`.

### P1 — content for paper tables marked `TBD`
- [ ] Fill `emnlp_latex/tables/objective_main.tex` with real numbers from
      `outputs/reports/<model>.json::objective.turn_level_accuracy`.
- [ ] Fill `emnlp_latex/tables/subjective_main.tex` from `.subjective.weighted`.
- [ ] Fill `emnlp_latex/tables/trajectory.tex` from `.objective.intent_drift`
      and `.objective.ficr`.
- [ ] Fill `emnlp_latex/tables/warmup_alpha_sensitivity.tex` from
      `.subjective_alpha_sensitivity`.

### P1 — proper persona-source ablation
- [ ] Wire `scripts/ablate_persona_source.py` (currently a stub) to:
      (1) build N pools from preset mixes, (2) generate K dialogues per pool
      with a fixed simulator+target, (3) compute persona-faithfulness via the
      judge, intent-entropy and self-BLEU. Output goes into
      `outputs/reports/persona_ablation.json`.

### P1 — self-evaluation bias control
- [ ] Add a `--self-judge-control` flag to `run_eval.py` that re-judges every
      generated transcript with the *target model itself* as the sole judge,
      and writes the per-model gap into `outputs/reports/self_bias.json`.

### P2 — robustness extras
- [ ] Pairwise calibration of the judge ensemble (Chatbot-Arena style).
- [ ] Human alignment study runner: pull 200 dialogues, emit annotation
      sheets, compute Krippendorff α and RMSE.
- [ ] Bootstrap CI / paired t-test on every leaderboard ranking.
- [ ] Concurrency: per-target asyncio request pool with rate-limit handling.

---

## Reproducibility checklist (EMNLP 2026 hard requirement)

| Item                                    | Status / pointer |
|-----------------------------------------|------------------|
| Code released                           | `new_pro/` (this repo) |
| Random seeds documented                 | `configs/default.yaml::run.seed` + `configs/personas/...::seed` |
| Model versions + endpoints              | `configs/models/all.yaml` |
| Prompt templates verbatim               | `eyt_bench/simulator/user_simulator.py::SIMULATOR_PROMPT`,<br>`eyt_bench/target/target_model.py::PREDICT_PROMPT`,<br>`eyt_bench/judge/llm_judge.py::JUDGE_PROMPT`,<br>`eyt_bench/judge/llm_judge.py::FINAL_INTENT_PROMPT` |
| Compute requirements                    | TODO — record GPU hours + API call counts after full run |
| Inter-judge agreement (Krippendorff α)  | TODO — produced by ensemble after full run |
| Statistical significance                | TODO — bootstrap CI helper to be added |
