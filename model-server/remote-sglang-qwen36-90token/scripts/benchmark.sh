#!/usr/bin/env bash
set -euo pipefail

CONTAINER_NAME=${CONTAINER_NAME:-sglang-qwen36-dflash}
MODEL=${MODEL:-nvidia/Qwen3.6-35B-A3B-NVFP4}
PORT=${PORT:-8001}
NUM_PROMPTS=${NUM_PROMPTS:-4}
CONCURRENCY=${CONCURRENCY:-1}
INPUT_LEN=${INPUT_LEN:-1024}
OUTPUT_LEN=${OUTPUT_LEN:-256}
EXTRA_REQUEST_BODY=${EXTRA_REQUEST_BODY:-'{"chat_template_kwargs":{"enable_thinking":false}}'}
BENCH_HF_HUB_OFFLINE=${BENCH_HF_HUB_OFFLINE:-0}
BENCH_TRANSFORMERS_OFFLINE=${BENCH_TRANSFORMERS_OFFLINE:-0}

docker exec \
  -e HF_HUB_OFFLINE="$BENCH_HF_HUB_OFFLINE" \
  -e TRANSFORMERS_OFFLINE="$BENCH_TRANSFORMERS_OFFLINE" \
  "$CONTAINER_NAME" python3 -m sglang.benchmark.serving \
  --backend sglang-oai \
  --host 127.0.0.1 \
  --port "$PORT" \
  --model "$MODEL" \
  --dataset-name random \
  --random-input-len "$INPUT_LEN" \
  --random-output-len "$OUTPUT_LEN" \
  --random-range-ratio 1.0 \
  --num-prompts "$NUM_PROMPTS" \
  --max-concurrency "$CONCURRENCY" \
  --temperature 0 \
  --extra-request-body "$EXTRA_REQUEST_BODY" \
  --disable-tqdm
