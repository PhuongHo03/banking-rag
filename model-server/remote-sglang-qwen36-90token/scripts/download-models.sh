#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PROJECT_DIR=$(cd "$ROOT_DIR/../.." && pwd)
TARGET_MODEL=${TARGET_MODEL:-nvidia/Qwen3.6-35B-A3B-NVFP4}
DRAFT_MODEL=${DRAFT_MODEL:-z-lab/Qwen3.6-35B-A3B-DFlash}
HF_HOME=${HF_HOME:-"$PROJECT_DIR/cache/huggingface"}
export HF_HOME

command -v hf >/dev/null || {
  echo "Install the Hugging Face CLI first: pipx install huggingface_hub" >&2
  exit 1
}

hf download "$TARGET_MODEL"
hf download "$DRAFT_MODEL"
echo "Models downloaded to the Hugging Face cache at $HF_HOME"
