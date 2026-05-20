#!/usr/bin/env bash
# gemma-4-26B-A4B-it served in THINKING MODE on 2×A800-80G.
#
# Architecture: Gemma4ForConditionalGeneration MoE
#   (enable_moe_block=True, hidden=2816, ~4B activated, ~26B total params).
# BF16 ≈ 52 GB. TP=2 + expert-parallel keeps activation memory comfortable.
#
# Same THINK mode wiring as the 31B sibling (see rjob_gemma_4_31b_think.sh):
# client sets extra_body.chat_template_kwargs.enable_thinking = true and
# the unmodified upstream chat template flips on the <|think|> channel.
#
# Image: audio-vllm:250401.dev (vLLM 0.6.x, pre-Gemma-4) — pip-upgrade at
# container start so Gemma4 + MoE kernels are recognised.
set -euo pipefail

export JOB_NAME=eyt-vllm-gemma-4-26b-a4b-think
export MODEL_PATH=/mnt/tianfei-jfs/gongjinglan/models_open/gemma-4-26B-A4B-it
export TP_SIZE=2
export MAX_MODEL_LEN=16384
export SERVED_NAME=gemma-4-26b-a4b-it-think

export GPU_MEMORY_UTIL=0.88
export MAX_NUM_SEQS=32       # A4B activates only 4B → cheaper per-token KV;
                              # we can hold more concurrent sequences than 31B.
export EXTRA_VLLM_FLAGS="--dtype bfloat16 --reasoning-parser deepseek_r1 --enable-expert-parallel"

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
