#!/bin/bash
# Run accelerated downloads in size-priority groups.
#
#   Group A (small, parallel):  gemma-4-31B-it, Qwen3.5-27B, Qwen3.5-35B-A3B, gemma-3-27b-it
#   Group B (medium):           DeepSeek-V4-Flash
#   Group C (huge):             DeepSeek-V4-Pro, Qwen3.5-397B-A17B
#
# Each model gets its own log under outputs/logs/downloads_accel/<name>.log.
# Group A is launched in parallel (4 workers, hf_transfer); B starts when A's
# 35B-A3B (largest in A) is done; C kicks off when B is done. The script is
# idempotent — re-running resumes any partial state.
set -uo pipefail

cd /data/paper_fixing/new_pro

VENV=/data/venv/dev_gjl
PY="$VENV/bin/python"
ACCEL=/data/paper_fixing/new_pro/scripts/accel_download.py
DEST=/mnt/tianfei-jfs/gongjinglan/models_open
LOGS=/data/paper_fixing/new_pro/outputs/logs/downloads_accel
mkdir -p "$LOGS"

export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HUB_DOWNLOAD_TIMEOUT=300
export HF_HUB_HTTP_TIMEOUT=300
export HF_XET_NUM_CONCURRENT_RANGE_GETS=16
export HF_XET_HIGH_PERFORMANCE=1
export HF_XET_CHUNK_CACHE_SIZE_BYTES=16777216
# Token is needed for the gated gemma repo. Other repos accept it silently.
export HF_TOKEN="${HF_TOKEN:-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}"

run_dl() {
    local repo_id="$1"; local name="$2"; local workers="${3:-16}"
    "$PY" "$ACCEL" "$repo_id" "$DEST/$name" --max-workers "$workers" \
        >> "$LOGS/$name.log" 2>&1
}

echo "[$(date -Iseconds)] === Group A (small, parallel) ===" | tee -a "$LOGS/_master.log"
run_dl "google/gemma-4-31B-it"     "gemma-4-31B-it"     12 &
PA1=$!
run_dl "Qwen/Qwen3.5-27B"          "Qwen3.5-27B"        12 &
PA2=$!
run_dl "Qwen/Qwen3.5-35B-A3B"      "Qwen3.5-35B-A3B"    12 &
PA3=$!
run_dl "google/gemma-3-27b-it"     "gemma-3-27b-it"     12 &
PA4=$!

# Wait for Group A
wait $PA1; echo "[$(date -Iseconds)] gemma-4-31B-it    -> $?" | tee -a "$LOGS/_master.log"
wait $PA2; echo "[$(date -Iseconds)] Qwen3.5-27B       -> $?" | tee -a "$LOGS/_master.log"
wait $PA3; echo "[$(date -Iseconds)] Qwen3.5-35B-A3B   -> $?" | tee -a "$LOGS/_master.log"
wait $PA4; echo "[$(date -Iseconds)] gemma-3-27b-it    -> $?" | tee -a "$LOGS/_master.log"

echo "[$(date -Iseconds)] === Group B/C disabled (huge models skipped per user request 2026-05-20) ===" | tee -a "$LOGS/_master.log"
# Re-enable by uncommenting the block below if/when the huge-model targets
# are re-prioritised:
# echo "[$(date -Iseconds)] === Group B (medium) ===" | tee -a "$LOGS/_master.log"
# run_dl "deepseek-ai/DeepSeek-V4-Flash" "DeepSeek-V4-Flash" 16
# echo "[$(date -Iseconds)] DeepSeek-V4-Flash -> $?" | tee -a "$LOGS/_master.log"
#
# echo "[$(date -Iseconds)] === Group C (huge, sequential) ===" | tee -a "$LOGS/_master.log"
# run_dl "deepseek-ai/DeepSeek-V4-Pro"   "DeepSeek-V4-Pro"   16
# echo "[$(date -Iseconds)] DeepSeek-V4-Pro   -> $?" | tee -a "$LOGS/_master.log"
#
# run_dl "Qwen/Qwen3.5-397B-A17B"        "Qwen3.5-397B-A17B" 16
# echo "[$(date -Iseconds)] Qwen3.5-397B-A17B -> $?" | tee -a "$LOGS/_master.log"

echo "[$(date -Iseconds)] === ALL DONE ===" | tee -a "$LOGS/_master.log"
