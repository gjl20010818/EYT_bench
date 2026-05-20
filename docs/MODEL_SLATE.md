# Evaluated Model Slate — 2026-05

This document lists every model we plan to evaluate, with provider notes
and the rationale for inclusion.

## Closed-source frontier

| Name                       | Provider  | Endpoint                                | Role                |
|----------------------------|-----------|-----------------------------------------|---------------------|
| `claude-opus-4-7`          | Anthropic | Messages API                            | Simulator (default) |
| `claude-sonnet-4-6`        | Anthropic | Messages API                            | Target              |
| `gpt-5`                    | OpenAI    | `https://api.openai.com/v1`             | Judge (ensemble)    |
| `gpt-5-instant`            | OpenAI    | `https://api.openai.com/v1`             | Target              |
| `gemini-3-pro`             | Google    | `google-genai` SDK                      | Judge (ensemble)    |
| `gemini-3-flash`           | Google    | `google-genai` SDK                      | Target              |

## Chinese frontier (OpenAI-compatible)

| Name                       | Provider                     | Endpoint                                       |
|----------------------------|------------------------------|------------------------------------------------|
| `deepseek-v3-1`            | DeepSeek                     | `https://api.deepseek.com/v1`                  |
| `deepseek-r1`              | DeepSeek                     | `https://api.deepseek.com/v1`                  |
| `doubao-seed-1-6`          | ByteDance                    | `https://ark.cn-beijing.volces.com/api/v3`     |
| `doubao-seed-1-6-thinking` | ByteDance                    | `https://ark.cn-beijing.volces.com/api/v3`     |
| `qwen3-235b`               | Alibaba (DashScope)          | `https://dashscope.aliyuncs.com/compatible-mode/v1` |
| `qwen3-30b`                | Alibaba (DashScope)          | `https://dashscope.aliyuncs.com/compatible-mode/v1` |

## Open-source (local vLLM)

| Name              | HF id                              |
|-------------------|------------------------------------|
| `qwen3-8b`        | `Qwen/Qwen3-8B`                    |
| `gemma-3-27b`     | `google/gemma-3-27b-it`            |
| `llama-3-3-70b`   | `meta-llama/Llama-3.3-70B-Instruct`|

## Note on speculative ids

The original issue (`paper_idea_2.md` §2) listed several model ids that
were not yet released as of 2026-05: `gpt-5.5`, `gemini-3.1-pro`,
`seed-2.0-{pro,lite}`, `deepseek-v4-{pro,flash}`, `qwen3.5-{397b,35b,27b}`,
`gemma-31b`, and `muse`. The above slate substitutes the latest
known-released checkpoints; the YAML config is the only place that needs
to be edited when the speculative ids actually release. Two operational
notes:

1. The frontier moves fast; before any new full-bench run, re-check
   provider release notes and bump the ids in
   `configs/models/all.yaml`. No code change should be needed.
2. To prevent leak of the `Doubao-Seed-1.6-thinking` simulator into the
   target list (a v1 problem flagged in `promoting.md` §2), the
   `configs/eval/main_en.yaml::targets` list excludes the simulator's
   model family by design.

## Why these models, briefly

- **Why two thinking-mode pairs (`doubao-seed-1-6` vs `*-thinking`,
  `deepseek-v3-1` vs `deepseek-r1`)**: to reproduce the v1 finding that
  reasoning-enhanced training substantially improves multi-turn intent
  understanding and interaction quality, and to test whether that holds
  under the new three-party-decoupled protocol.
- **Why include open-source 8B / 27B**: to characterise the
  "capability cliff" first observed in EMPA \citep{zhang2026empa} and
  measure whether trajectory metrics (intent drift, FICR) capture it
  more sharply than turn-level accuracy.
- **Why exclude `claude-opus-4-7` and `gpt-5` from `targets`**: they are
  used as simulator / judge respectively; including them as targets
  would re-introduce the self-preference bias the protocol is designed
  to avoid.
