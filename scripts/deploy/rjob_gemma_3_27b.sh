#!/usr/bin/env bash
# gemma-3-27b-it. 2×A800-80G, FP8 ≈ 14 GB.
#
# Pulls weights directly from Hugging Face on first vLLM startup, instead
# of relying on the pre-download under
# /mnt/tianfei-jfs/gongjinglan/models_open/.  The downloaded shards are
# cached under HF_HOME on JuiceFS so subsequent pod restarts skip the
# ~50 GB download.  google/gemma-3-27b-it is gated — HF_TOKEN must have
# the read-public-gated scope.
set -euo pipefail

export HF_REPO_ID=google/gemma-3-27b-it
# export MODEL_PATH=/mnt/tianfei-jfs/gongjinglan/models_open/gemma-3-27b-it

: "${HF_TOKEN:?HF_TOKEN must be set — gemma is a gated repo}"

export JOB_NAME=eyt-vllm-gemma-3-27b-it
export TP_SIZE=2
export MAX_MODEL_LEN=16384
export SERVED_NAME=gemma-3-27b
exec bash "$(dirname "${BASH_SOURCE[0]}")/_rjob_vllm_template.sh"
