#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROJECT_DIR=$(cd "$ROOT_DIR/../.." && pwd)
IMAGE_NAME=${IMAGE_NAME:-spark-qwen36-dflash:latest}
SGLANG_IMAGE=${SGLANG_IMAGE:-lmsysorg/sglang@sha256:44abe1937f1f55f38fc175399a885d0db3a16adac9fe903f8643491b30e40b09}
CONTAINER_NAME=${CONTAINER_NAME:-sglang-qwen36-dflash}
TARGET_MODEL=${TARGET_MODEL:-nvidia/Qwen3.6-35B-A3B-NVFP4}
DRAFT_MODEL=${DRAFT_MODEL:-z-lab/Qwen3.6-35B-A3B-DFlash}
HF_CACHE=${HF_CACHE:-"$PROJECT_DIR/cache/huggingface"}
PORT=${PORT:-8001}
CONTEXT_LENGTH=${CONTEXT_LENGTH:-131072}
MAX_RUNNING_REQUESTS=${MAX_RUNNING_REQUESTS:-32}
MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-1000000}
MAX_MAMBA_CACHE_SIZE=${MAX_MAMBA_CACHE_SIZE:-64}
MEM_FRACTION_STATIC=${MEM_FRACTION_STATIC:-0.85}
DFLASH_BLOCK_SIZE=${DFLASH_BLOCK_SIZE:-8}
DRAFT_WINDOW_SIZE=${DRAFT_WINDOW_SIZE:-4096}
CUDA_GRAPH_MAX_BS=${CUDA_GRAPH_MAX_BS:-32}
RANDOM_SEED=${RANDOM_SEED:-999751739}
STARTUP_TIMEOUT=${STARTUP_TIMEOUT:-480}
OFFLINE=${OFFLINE:-0}
HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-0}
TRANSFORMERS_OFFLINE=${TRANSFORMERS_OFFLINE:-0}

command -v docker >/dev/null || { echo "docker is required" >&2; exit 1; }
mkdir -p "$HF_CACHE"

if [[ ${BUILD_IMAGE:-0} == 1 ]] || ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
  if [[ "$OFFLINE" == 1 ]] && ! docker image inspect "$SGLANG_IMAGE" >/dev/null 2>&1; then
    echo "Required SGLang base image is not local: $SGLANG_IMAGE" >&2
    echo "Offline mode prevents Docker from pulling it. Set OFFLINE=0 only if that download is intentional." >&2
    exit 1
  fi
  docker build --build-arg "SGLANG_IMAGE=$SGLANG_IMAGE" -t "$IMAGE_NAME" "$ROOT_DIR"
fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

docker run -d \
  --name "$CONTAINER_NAME" \
  --restart no \
  --gpus all \
  --ipc host \
  --network host \
  --privileged \
  --shm-size 64g \
  --ulimit memlock=-1 \
  --ulimit stack=67108864 \
  -v "$HF_CACHE:/root/.cache/huggingface" \
  -e HF_TOKEN_FILE=/root/.cache/huggingface/token \
  -e HF_HUB_OFFLINE="$HF_HUB_OFFLINE" \
  -e TRANSFORMERS_OFFLINE="$TRANSFORMERS_OFFLINE" \
  -e SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  "$IMAGE_NAME" \
  python3 -m sglang.launch_server \
    --model-path "$TARGET_MODEL" \
    --trust-remote-code \
    --context-length "$CONTEXT_LENGTH" \
    --reasoning-parser qwen3 \
    --tool-call-parser qwen3_coder \
    --max-running-requests "$MAX_RUNNING_REQUESTS" \
    --max-total-tokens "$MAX_TOTAL_TOKENS" \
    --max-mamba-cache-size "$MAX_MAMBA_CACHE_SIZE" \
    --mem-fraction-static "$MEM_FRACTION_STATIC" \
    --model-loader-extra-config '{"enable_multithread_load": true, "num_threads": 3}' \
    --speculative-algorithm DFLASH \
    --speculative-draft-model-path "$DRAFT_MODEL" \
    --speculative-draft-model-quantization unquant \
    --speculative-dflash-block-size "$DFLASH_BLOCK_SIZE" \
    --speculative-draft-window-size "$DRAFT_WINDOW_SIZE" \
    --speculative-draft-attention-backend flashinfer \
    --cuda-graph-max-bs-decode "$CUDA_GRAPH_MAX_BS" \
    --random-seed "$RANDOM_SEED" \
    --host 0.0.0.0 \
    --port "$PORT" >/dev/null

printf 'Waiting for SGLang'
for ((elapsed=0; elapsed<STARTUP_TIMEOUT; elapsed+=5)); do
  if curl -fsS --max-time 3 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    docker update --restart=unless-stopped "$CONTAINER_NAME" >/dev/null
    echo
    echo "Ready: http://127.0.0.1:$PORT/v1"
    echo "Restart policy enabled after successful startup."
    exit 0
  fi
  state=$(docker inspect -f '{{.State.Status}}' "$CONTAINER_NAME" 2>/dev/null || true)
  if [[ "$state" == exited || "$state" == dead || -z "$state" ]]; then
    echo
    echo "Container stopped during startup:" >&2
    docker logs --tail 200 "$CONTAINER_NAME" >&2 || true
    exit 1
  fi
  printf '.'
  sleep 5
done

echo
echo "Startup timed out. Automatic restart remains disabled for safety." >&2
docker logs --tail 200 "$CONTAINER_NAME" >&2
exit 1
