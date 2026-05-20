#!/usr/bin/env bash
# gemma-4-31B-it served in THINKING MODE on 2×A800-80G.
#
# Architecture: Gemma4ForConditionalGeneration (dense, hidden=5376).  BF16 ≈ 62 GB.
# We serve BF16 (no quantization) on TP=2, leaving ~50 GB/card for KV cache.
#
# THINK mode: gemma-4 exposes `enable_thinking` as a chat-template kwarg
# (see chat_template.jinja line 179). The client must pass
#     extra_body={"chat_template_kwargs": {"enable_thinking": true}}
# vLLM passes that into the template at render time. No server-side flag
# is needed; just keep the upstream chat template intact (vLLM loads it
# from the model dir by default).
#
# Image note: audio-vllm:250401.dev is Apr-2025 (vLLM 0.6.x), released
# before Gemma-4. We pip-upgrade vllm + transformers at container start so
# the new Gemma4 modeling code is available. Adds ~60 s to startup.
set -euo pipefail

export JOB_NAME=eyt-vllm-gemma-4-31b-think
export MODEL_PATH=/mnt/tianfei-jfs/gongjinglan/models_open/gemma-4-31B-it
export TP_SIZE=2
export MAX_MODEL_LEN=16384
export SERVED_NAME=gemma-4-31b-it-think

# BF16 — no quantization (FP8 cutlass kernels in old vLLM don't know about
# Gemma4 yet; let it run native bf16 and rely on TP=2 for headroom).
# Lower max_num_seqs since thinking generates ~1k extra tokens per turn,
# which inflates KV-cache footprint.
export GPU_MEMORY_UTIL=0.88
export MAX_NUM_SEQS=24
export EXTRA_VLLM_FLAGS="--dtype bfloat16 --reasoning-parser deepseek_r1"

# Custom entrypoint that upgrades vLLM/transformers in-place, then serves.
# We can't `exec` the shared template because we need to inject the pip
# upgrade step before vllm serve; copy the rjob block but add the upgrade.
IMAGE=hub.i.basemind.com/stepcloud_user/audio-vllm:250401.dev

rjob submit --name "$JOB_NAME" \
    --delete \
    --replica 1 --preemptible=best-effort \
    --restart-policy onfailure --backoff_limit 8 \
    --image="$IMAGE" \
    --charged-group=tts \
    --private-machine=group \
    --namespace=shai-core \
    --positive-tags A800 \
    --cpu 16 --gpu "$TP_SIZE" --memory 160000 \
    --mount=juicefs+s3://oss.i.shaipower.com/ttsjfs:/mnt/ttsjfs \
    --mount=juicefs+s3://oss.i.shaipower.com/tianfei-jfs:/mnt/tianfei-jfs \
    --mount=juicefs+s3://oss.i.shaipower.com/tianfei-intern-jfs:/mnt/tianfei-intern-jfs \
    --auto-port-num 1 --host-network \
    -e STEPCLOUD_SERVICE_NAME="$JOB_NAME" \
    -e STEPCAST_CONSUL_GATEWAY='127.0.0.1:8500' \
    -e STEPCAST_ENV=eval \
    -e VLLM_CONSUL_ENABLED=1 \
    -- bash -c "set -e; \
        echo '[$JOB_NAME] upgrading huggingface_hub (dep for new transformers)...'; \
        /root/.local/bin/uv pip install --python /opt/venv/bin/python3 --upgrade 'huggingface_hub>=0.30.0' 2>&1 | tail -5; \
        echo '[$JOB_NAME] installing transformers HEAD from local JuiceFS clone (no network needed)...'; \
        /root/.local/bin/uv pip install --python /opt/venv/bin/python3 --force-reinstall --no-deps /mnt/tianfei-jfs/gongjinglan/transformers_src/transformers/ 2>&1 | tail -10; \
        echo '[$JOB_NAME] installed versions:'; \
        /opt/venv/bin/python3 -c 'import transformers, vllm, huggingface_hub; print(\"transformers\", transformers.__version__); print(\"vllm\", vllm.__version__); print(\"huggingface_hub\", huggingface_hub.__version__)'; \
        echo '[$JOB_NAME] starting vllm serve...'; \
        /entrypoint.sh vllm serve \
            $MODEL_PATH \
            --port \$PORT_AUTO0 \
            --served-model-name $SERVED_NAME \
            --tensor-parallel-size $TP_SIZE \
            --gpu-memory-utilization $GPU_MEMORY_UTIL \
            --max-model-len $MAX_MODEL_LEN \
            --max-num-seqs $MAX_NUM_SEQS \
            --enable-prefix-caching \
            --enable-log-requests \
            --trust-remote-code \
            $EXTRA_VLLM_FLAGS"
