# Open-source vLLM deploy scripts (rjob)

Per-model `rjob submit` launchers for the open-source target slate in
EYT-Bench. Each script is ~10 lines: set the per-model variables, then
`exec` the shared `_rjob_vllm_template.sh` which mirrors the `rjob`
flags from `/data/steptron/rjob_deploy.sh` (audio-vllm image, A800
fleet, juicefs mounts, consul gateway).

## Quick start

```bash
# 1. download weights (run once per model; idempotent + resumable):
./scripts/run_accel_downloads.sh    # see new_pro/scripts/accel_download.py

# 2. submit one model:
bash scripts/deploy/rjob_qwen35_27b.sh

# 3. wait for Running:
rjob get eyt-vllm-qwen35-27b

# 4. smoke-test the endpoint:
curl -s http://<host>:<port>/v1/models | python3 -m json.tool

# 5. register the endpoint in configs/models/all.yaml — see
#    eval_pipeline_readme.md §4.2 for the YAML shape.
```

## Model → script → rjob shape

| Model | Script | GPUs | Weight ≈ FP8 | Notes |
|---|---|---:|---:|---|
| Qwen3.5-397B-A17B | `rjob_qwen35_397b_a17b.sh` | 8×A800 | 200 GB | MoE, `--enable-expert-parallel` |
| Qwen3.5-35B-A3B | `rjob_qwen35_35b_a3b.sh` | 2×A800 | 18 GB | MoE, `--enable-expert-parallel` |
| Qwen3.5-27B | `rjob_qwen35_27b.sh` | 2×A800 | 13 GB | dense, TP=2 for throughput |
| gemma-4-31B-it | `rjob_gemma_4_31b.sh` | 2×A800 | 16 GB | |
| gemma-3-27b-it | `rjob_gemma_3_27b.sh` | 2×A800 | 14 GB | gated download |
| DeepSeek-V4-Pro | `rjob_deepseek_v4_pro.sh` | 8×A800 | 240 GB | `--trust-remote-code`, MoE |
| DeepSeek-V4-Flash | `rjob_deepseek_v4_flash.sh` | 4×A800 | 145 GB | `--trust-remote-code`, MoE |

## Overriding the template

The shared template reads these env vars from each driver:
`JOB_NAME`, `MODEL_PATH`, `TP_SIZE`, `MAX_MODEL_LEN` (required);
`SERVED_NAME`, `MAX_NUM_SEQS`, `GPU_MEMORY_UTIL`, `EXTRA_VLLM_FLAGS`,
`IMAGE`, `CHARGED_GROUP`, `POSITIVE_TAGS`, `CPU`, `MEMORY_MB`, `REPLICA`
(optional). To bump KV cache headroom on a single model without
editing the driver, just:

```bash
GPU_MEMORY_UTIL=0.85 bash scripts/deploy/rjob_deepseek_v4_pro.sh
```

## Common failures

| Symptom | Cause | Fix |
|---|---|---|
| `vllm serve` startup log contains `Could not load fp8 cutlass, falling back` | FP8 kernel shape multiples don't fit | bump `TP_SIZE` by one |
| 403 on weight load for `google/gemma-*` | gated repo | `huggingface-cli login` with `read-public-gated` scope, or `export HF_TOKEN=...` before download |
| OOM at `max_num_seqs=32` on V4-Pro | KV cache exceeds 80 GB headroom | drop `MAX_NUM_SEQS` to 8 or 16 |
| `/v1/models` 200s but generation hangs | first-batch warmup on A800 fleet | wait 30 s, retry; if persistent, check rjob host CPU saturation |
