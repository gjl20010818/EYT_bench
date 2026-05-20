#!/usr/bin/env bash
# Shared rjob + vLLM launcher for EYT-Bench open-source targets.
#
# Each per-model driver (e.g. rjob_qwen35_27b.sh) just `source`s this
# file with the per-model variables defined.  Pattern mirrors
# /data/steptron/rjob_deploy.sh so the rjob flags stay identical to
# what audio-vllm has been running in prod.
#
# === Weights source ===
# Set EXACTLY ONE of:
#   MODEL_PATH    absolute path on JuiceFS to a pre-downloaded HF dir
#                 (the default; matches scripts/accel_download.py output)
#   HF_REPO_ID    a Hugging Face repo id like "google/gemma-3-27b-it";
#                 vLLM will snapshot_download it on first start.  When
#                 set, the template also exports HF_ENDPOINT, HF_TOKEN,
#                 and HF_HOME so the cache survives pod restarts.
#
# Required vars (set by the caller):
#   JOB_NAME        rjob job name, also vLLM served-model-name
#   TP_SIZE         tensor-parallel size = --gpu count
#   MAX_MODEL_LEN   --max-model-len
#
# Optional vars (defaults shown):
#   SERVED_NAME            $JOB_NAME            # name the eyt-bench client uses
#   MAX_NUM_SEQS           32
#   GPU_MEMORY_UTIL        0.90
#   EXTRA_VLLM_FLAGS       ""                   # appended verbatim to vllm serve
#   IMAGE                  audio-vllm:250401.dev
#   CHARGED_GROUP          tts
#   POSITIVE_TAGS          A800
#   CPU                    16
#   MEMORY_MB              160000
#   REPLICA                1
#   # When HF_REPO_ID mode is used:
#   HF_ENDPOINT            https://hf-mirror.com   # avoids cas-bridge.xethub.hf.co
#   HF_TOKEN               (from .env or shell)    # required for gated repos
#   HF_HOME                /mnt/tianfei-jfs/gongjinglan/hf_cache
#
# Once the rjob is Running:
#   rjob get $JOB_NAME       # discover host + port
#   curl -s http://<host>:<port>/v1/models | python3 -m json.tool
# Then register the endpoint in configs/models/all.yaml — see
# eval_pipeline_readme.md §4.2.
set -euo pipefail

: "${JOB_NAME:?JOB_NAME must be set}"
: "${TP_SIZE:?TP_SIZE must be set}"
: "${MAX_MODEL_LEN:?MAX_MODEL_LEN must be set}"

# Resolve weights source: prefer MODEL_PATH if set, else HF_REPO_ID.
if [[ -n "${MODEL_PATH:-}" && -n "${HF_REPO_ID:-}" ]]; then
    echo "[deploy][err] both MODEL_PATH and HF_REPO_ID are set — pick one" >&2
    exit 2
fi
if [[ -z "${MODEL_PATH:-}" && -z "${HF_REPO_ID:-}" ]]; then
    echo "[deploy][err] one of MODEL_PATH or HF_REPO_ID must be set" >&2
    exit 2
fi

if [[ -n "${MODEL_PATH:-}" ]]; then
    MODEL_REF="$MODEL_PATH"
    WEIGHTS_MODE="local"
    if [[ ! -d "$MODEL_PATH" ]]; then
        echo "[deploy][warn] $MODEL_PATH does not exist on this host — " \
             "the rjob pod will mount /mnt/tianfei-jfs and look for it there." >&2
    fi
else
    MODEL_REF="$HF_REPO_ID"
    WEIGHTS_MODE="hf-pull"
fi

SERVED_NAME="${SERVED_NAME:-$JOB_NAME}"
MAX_NUM_SEQS="${MAX_NUM_SEQS:-32}"
GPU_MEMORY_UTIL="${GPU_MEMORY_UTIL:-0.90}"
EXTRA_VLLM_FLAGS="${EXTRA_VLLM_FLAGS:-}"
IMAGE="${IMAGE:-hub.i.basemind.com/stepcloud_user/audio-vllm:250401.dev}"
CHARGED_GROUP="${CHARGED_GROUP:-tts}"
POSITIVE_TAGS="${POSITIVE_TAGS:-A800}"
CPU="${CPU:-16}"
MEMORY_MB="${MEMORY_MB:-160000}"
REPLICA="${REPLICA:-1}"

# HF environment vars only matter in HF_REPO_ID mode, but harmless to set
# in both modes — the pod just ignores them when the weights are local.
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
HF_HOME="${HF_HOME:-/mnt/tianfei-jfs/gongjinglan/hf_cache}"
HF_TOKEN="${HF_TOKEN:-}"

echo "==================================================================="
echo "  job:        $JOB_NAME"
echo "  served as:  $SERVED_NAME"
echo "  model_ref:  $MODEL_REF   (mode=$WEIGHTS_MODE)"
echo "  tp_size:    $TP_SIZE         max_model_len: $MAX_MODEL_LEN"
echo "  max_seqs:   $MAX_NUM_SEQS    gpu_mem_util:  $GPU_MEMORY_UTIL"
echo "  extra:      $EXTRA_VLLM_FLAGS"
if [[ "$WEIGHTS_MODE" == "hf-pull" ]]; then
    echo "  hf_endpoint: $HF_ENDPOINT"
    echo "  hf_home:     $HF_HOME"
    echo "  hf_token:    $([[ -n "$HF_TOKEN" ]] && echo 'set' || echo 'UNSET (gated repos will 401)')"
fi
echo "==================================================================="

rjob submit --name "$JOB_NAME" \
    --delete \
    --replica "$REPLICA" --preemptible=no \
    --image="$IMAGE" \
    --charged-group="$CHARGED_GROUP" \
    --private-machine=group \
    --namespace=shai-core \
    --positive-tags "$POSITIVE_TAGS" \
    --cpu "$CPU" --gpu "$TP_SIZE" --memory "$MEMORY_MB" \
    --mount=juicefs+s3://oss.i.shaipower.com/ttsjfs:/mnt/ttsjfs \
    --mount=juicefs+s3://oss.i.shaipower.com/tianfei-jfs:/mnt/tianfei-jfs \
    --mount=juicefs+s3://oss.i.shaipower.com/tianfei-intern-jfs:/mnt/tianfei-intern-jfs \
    --auto-port-num 1 --host-network \
    -e STEPCLOUD_SERVICE_NAME="$JOB_NAME" \
    -e STEPCAST_CONSUL_GATEWAY='127.0.0.1:8500' \
    -e STEPCAST_ENV=eval \
    -e VLLM_CONSUL_ENABLED=1 \
    -e HF_ENDPOINT="$HF_ENDPOINT" \
    -e HF_HOME="$HF_HOME" \
    -e HF_TOKEN="$HF_TOKEN" \
    -e HF_HUB_ENABLE_HF_TRANSFER=0 \
    -e HF_HUB_DOWNLOAD_TIMEOUT=300 \
    -e http_proxy=http://proxy.i.shaipower.com:3128 \
    -e https_proxy=http://proxy.i.shaipower.com:3128 \
    -e no_proxy=i-stepfun.com,stepfun-inc.com,shaipower,shaipower.com,shaipower.local,basemind.com,127.0.0.1,localhost,artifactory.stepfun-inc.com,10.0.0.0/8 \
    -- bash -c "mkdir -p $HF_HOME && /entrypoint.sh vllm serve \
        $MODEL_REF \
        --port \$PORT_AUTO0 \
        --served-model-name $SERVED_NAME \
        --tensor-parallel-size $TP_SIZE \
        --gpu-memory-utilization $GPU_MEMORY_UTIL \
        --max-model-len $MAX_MODEL_LEN \
        --max-num-seqs $MAX_NUM_SEQS \
        --quantization fp8 \
        --kv-cache-dtype fp8_e4m3 \
        --enable-prefix-caching \
        --enable-log-requests \
        $EXTRA_VLLM_FLAGS"
