#!/usr/bin/env bash

# Configure HuggingFace and WandB caches to live on scratch space.
# Usage:
#   source scripts/setup_hpc_env.sh /scratch/<project>/<user>/bridge-lora
# If no argument is provided, defaults to /scratch/$USER/bridge-lora.

set -euo pipefail

DEFAULT_BASE="/scratch/${USER}/bridge-lora"
BASE_DIR="${1:-${HF_SCRATCH_DIR:-$DEFAULT_BASE}}"

export HF_SCRATCH_DIR="$BASE_DIR"
export HF_HOME="${HF_HOME:-${BASE_DIR}/hf_cache}"
export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${HF_HOME}/datasets}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-${HF_HOME}/hub}"
export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${HF_HOME}/transformers}"
export WANDB_DIR="${WANDB_DIR:-${BASE_DIR}/wandb}"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"

mkdir -p "$HF_HOME" "$HF_DATASETS_CACHE" "$HUGGINGFACE_HUB_CACHE" "$TRANSFORMERS_CACHE" "$WANDB_DIR"

echo "✓ Scratch base        : ${BASE_DIR}"
echo "  HF_HOME             : ${HF_HOME}"
echo "  HF_DATASETS_CACHE   : ${HF_DATASETS_CACHE}"
echo "  HUGGINGFACE_HUB_CACHE: ${HUGGINGFACE_HUB_CACHE}"
echo "  TRANSFORMERS_CACHE  : ${TRANSFORMERS_CACHE}"
echo "  WANDB_DIR           : ${WANDB_DIR}"
