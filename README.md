# EYT-Bench v2 — Human-Centered Multi-Turn Dialogue Evaluation

> Reproducible re-implementation of the EYT-Bench evaluation pipeline used in
> our EMNLP 2026 submission *"Enjoy Your Talk: A Human-Centered Benchmark for
> Multi-Turn Dialogue Evaluation."* This refactor replaces the original
> per-model script tree with a **config-driven, model-agnostic** pipeline.

## What this code does

A single benchmark run is the composition of three independent agents:

1. **User Simulator**  — generates persona-grounded user turns with explicit /
   latent intent labels, an emotion tag, and a *final intent* (the goal the
   user must reach by the end of the conversation).
2. **Target Model**    — the model under evaluation. At each turn it (a)
   predicts the user's intent / emotion labels and (b) generates a response.
   Prediction and generation are **decoupled** stages.
3. **Judge Model**     — a third, independent LLM that scores each response
   along {empathy, persona alignment, anthropomorphic interaction} and
   adjudicates final-intent completion.

Every choice (model id, temperature, prompt template, judge ensemble, intent
metric) is set in a YAML config under `configs/`. To add a new target model
you only need to register a model adapter and reference its id in the eval
config.

## Repo layout

```
new_pro/
├── configs/                  YAML configs — sole source of variability.
│   ├── default.yaml          Top-level run config (paths, defaults).
│   ├── models/               One file per model adapter (api_base, params).
│   ├── personas/             Persona-pool sampling configs.
│   ├── simulator/            Simulator prompt + behaviour configs.
│   ├── judges/               Judge model + rubric configs.
│   └── eval/                 End-to-end benchmark configs.
├── eyt_bench/
│   ├── persona/              Persona-pool builder (multi-source merge,
│   │                         dedup, stratified sampling, ablations).
│   ├── simulator/            User simulator (state-tracking + final-intent).
│   ├── target/               Target-model wrapper (predict + respond).
│   ├── judge/                Judge ensemble + Likert / pairwise rubrics.
│   ├── metrics/              Objective metrics:
│   │                           - intent / emotion accuracy
│   │                           - intent-drift (embedding trajectory)
│   ��                           - final-intent completion rate (FICR)
│   ├── model_adapter/        Unified interface to every backend:
│   │                           OpenAI-compatible / Anthropic / Gemini /
│   │                           local vLLM / HF generate.
│   └── utils/                Logging, IO, retry, embeddings, stats.
├── persona_data/             Downloaded raw persona corpora (gitignored).
├── scripts/
│   ├���─ download_personas.py
│   ├── build_persona_pool.py
│   ├── run_dialogue_generation.py
│   ├── run_judge.py
│   ├── run_eval.py           One-shot end-to-end driver.
│   └── ablate_persona_source.py
├── outputs/                  Per-run artefacts (dialogues, scores, reports).
├── docs/
│   ├── PROJECT_STATUS.md     What's done / what's next.
│   ├── METRICS.md            Definitions + references for every metric.
│   └── MODEL_SLATE.md        2026-05 evaluated model list w/ provider notes.
└── tests/                    Smoke tests for each module (no real API calls).
```

## Quick start

```bash
# 1. install
pip install -r requirements.txt

# 2. download persona pools (~hundreds of MB, uses HF mirror)
HF_ENDPOINT=https://hf-mirror.com python scripts/download_personas.py

# 3. build the 1k EN persona pool (stratified by demographics × occupation × Big-5)
python scripts/build_persona_pool.py \
       --config configs/personas/en_1k_balanced.yaml \
       --out outputs/persona_pool_v1.jsonl

# 4. run a single eval (config controls everything)
python scripts/run_eval.py --config configs/eval/main_en.yaml
```

## Design principles

- **Three-party decoupling**. Simulator, target and judge models are loaded
  from independent configs and *must* be different to avoid self-preference
  bias (Zheng et al. 2023; see `docs/METRICS.md`).
- **Configs over flags**. Every variable that could end up in an ablation
  table lives in a YAML file. Scripts only take `--config` + I/O paths.
- **Adapters over branches**. A new model = a new file in `model_adapter/`
  + one entry in `configs/models/`. No edits to pipeline code.
- **Stage decoupling inside the target model**. Intent / emotion *prediction*
  and response *generation* are two separate calls so prompt-side
  contamination cannot inflate either.
- **Trajectory-aware metrics**. Beyond turn-level accuracy we report
  intent-drift in embedding space (cosine trajectory) and Final Intent
  Completion Rate (FICR), both backed by independent literature
  (EMPA, τ-bench, MT-Eval).

See `docs/PROJECT_STATUS.md` for what is implemented, what is stubbed, and
what is planned.
