#!/usr/bin/env bash
# gemma-4-31B-it. 2×A800-80G, FP8 ≈ 16 GB.
#
# Pulls weights directly from Hugging Face on first vLLM startup, instead
# of relying on the pre-download under
# /mnt/tianfei-jfs/gongjinglan/models_open/.  The downloaded shards are
# cached under HF_HOME on JuiceFS so subsequent pod restarts skip the
# ~60 GB download.
#
# IMPORTANT — repo existence: as of 2026-01 the public HF index lists the
# Gemma 3 family (google/gemma-3-*) but NOT a "gemma-4-31B-it" slug.
# If `vllm serve` returns 404, verify the exact repo id with:
#     huggingface-cli search google/gemma-4
# and either correct HF_REPO_ID below or fall back to
# google/gemma-3-27b-it (see rjob_gemma_3_27b.sh).
set -euo pipefail

# Pick weights source — flip the comment to use the pre-downloaded
# JuiceFS copy once accel_download.py reports it complete.
export HF_REPO_ID=google/gemma-4-31B-it
# export MODEL_PATH=/mnt/tianfei-jfs/gongjinglan/models_open/gemma-4-31B-it

# HF token is loaded from the project .env (run via scripts/run_with_env.sh)
# or already exported by the calling shell.
: "${HF_TOKEN:?HF_TOKEN must be set — gemma is a gated repo}"

export JOB_NAME=eyt-vllm-gemma-4-31b-it
export TP_SIZE=2
export MAX_MODEL_LEN=16384
export SERVED_NAME=gemma-4-31b
# HF_ENDPOINT + HF_HOME pick up the template's defaults
# (https://hf-mirror.com and /mnt/tianfei-jfs/gongjinglan/hf_cache).
exec bash "$(dirname "${BASH_SOURCE[0]}")/_rjob_vllm_template.sh"
