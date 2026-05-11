#!/usr/bin/env bash

# Launch multiple SLURM jobs on LUMI-G for all configs in a directory.
# ====================================================================
# Usage:
#   ./scripts/lumi_launch.sh                              # Submit all collaborative configs
#   ./scripts/lumi_launch.sh configs/experiments/final/   # Submit configs from custom dir
#
# Environment Variables:
#   PARTITION - SLURM partition (default: small-g)
#   NODES     - Number of nodes (default: 1)
#   TIME      - Job time limit (default: 24:00:00)
#   ACCOUNT   - Billing account (required)
#
# For collaborative training, the configs should have:
#   collaborative:
#     enabled: true
#     min_latency_ms: 10.0
#     max_latency_ms: 100.0

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_DIR="${1:-${ROOT_DIR}/configs/experiments/collaborative}"
ENV_FILE="${ROOT_DIR}/.env"

# LUMI-G defaults
PARTITION="${PARTITION:-small-g}"
NODES="${NODES:-1}"
TIME="${TIME:-24:00:00}"
GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
CPUS_PER_TASK="${CPUS_PER_TASK:-7}"
MEM="${MEM:-480G}"

# Account is required on LUMI
if [ -z "${ACCOUNT:-}" ]; then
    echo "Error: ACCOUNT environment variable is required for LUMI."
    echo "Set it with: export ACCOUNT=project_XXXXXXX"
    exit 1
fi

# Scratch directory
SCRATCH_BASE="${HF_SCRATCH_DIR:-/scratch/${ACCOUNT}/${USER}/bridge-lora}"

# Validate time format
if [[ ! "${TIME}" =~ ^([0-9]+-)?[0-9]{2}:[0-9]{2}:[0-9]{2}$ ]]; then
    echo "Invalid TIME format '${TIME}', using 24:00:00" >&2
    TIME="24:00:00"
fi

# Check config directory exists
if [ ! -d "${CONFIG_DIR}" ]; then
    echo "Error: Config directory not found: ${CONFIG_DIR}" >&2
    exit 1
fi

# Load environment file if present
if [ -f "${ENV_FILE}" ]; then
    echo "Loading environment from ${ENV_FILE}"
    set -a
    # shellcheck disable=SC1090
    source "${ENV_FILE}"
    set +a
fi

echo "=========================================="
echo "LUMI-G Batch Job Submission"
echo "=========================================="
echo "Config directory: ${CONFIG_DIR}"
echo "Partition: ${PARTITION}"
echo "Nodes: ${NODES}"
echo "GPUs/node: ${GPUS_PER_NODE}"
echo "Time limit: ${TIME}"
echo "Account: ${ACCOUNT}"
echo "Scratch: ${SCRATCH_BASE}"
echo "=========================================="
echo ""

# Create a temporary job script
JOB_SCRIPT="$(mktemp)"
cat > "${JOB_SCRIPT}" << 'HEREDOC'
#!/bin/bash -e

set -euo pipefail

CONFIG_FILE="$1"
ROOT_DIR="$2"
SCRATCH_BASE="$3"

cd "${ROOT_DIR}"

# Load LUMI base module
module load LUMI/24.03

# Use pre-installed PyTorch container directly (no EasyBuild module needed)
# See: https://lumi-supercomputer.github.io/LUMI-EasyBuild-docs/p/PyTorch/
export SIFPYTORCH=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.3-python-3.12-pytorch-v2.5.1.sif
export SINGULARITY_BIND="/pfs,/scratch,/projappl,/project,/flash,/appl"

# RCCL configuration for Slingshot
export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3
export NCCL_NET_GDR_LEVEL=3

# MIOpen cache
export MIOPEN_USER_DB_PATH="/tmp/$(whoami)-miopen-cache-${SLURM_NODEID}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
mkdir -p "${MIOPEN_USER_DB_PATH}"

# CXI configuration
export CXI_FORK_SAFE=1
export CXI_FORK_SAFE_HP=1
export FI_CXI_DISABLE_CQ_HUGETLB=1

# HuggingFace cache setup
export HF_HOME="${SCRATCH_BASE}/hf_cache"
export HF_DATASETS_CACHE="${SCRATCH_BASE}/datasets"
export HUGGINGFACE_HUB_CACHE="${SCRATCH_BASE}/hub"
# Note: TRANSFORMERS_CACHE is deprecated, HF_HOME is used instead
export WANDB_DIR="${SCRATCH_BASE}/wandb"
mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}" "${HUGGINGFACE_HUB_CACHE}" "${WANDB_DIR}"

export PYTHONUNBUFFERED=1

# Pip cache and user install directory (for installing wandb etc.)
export PIP_CACHE_DIR="${SCRATCH_BASE}/pip_cache"
export PYTHONUSERBASE="${SCRATCH_BASE}/python_user"
export PATH="${PYTHONUSERBASE}/bin:${PATH}"
mkdir -p "${PIP_CACHE_DIR}" "${PYTHONUSERBASE}"

# Python and pip paths inside the container
PYTHON_PATH="/opt/miniconda3/envs/pytorch/bin/python"
PIP_PATH="/opt/miniconda3/envs/pytorch/bin/pip"

# Install wandb if not already installed
echo "Checking/installing Python dependencies..."
singularity exec "${SIFPYTORCH}" ${PIP_PATH} install --user --quiet wandb
echo "Dependencies ready."

# CPU binding masks
MYMASKS="0xfe000000000000,0xfe00000000000000,0xfe0000,0xfe000000,0xfe,0xfe00,0xfe00000000,0xfe0000000000"

# Distributed training setup
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=$(( 10000 + SLURM_JOB_ID % 50000 ))
export WORLD_SIZE=$(( SLURM_NNODES * SLURM_GPUS_PER_NODE ))

echo "Training config: ${CONFIG_FILE}"
echo "Master: ${MASTER_ADDR}:${MASTER_PORT}, World size: ${WORLD_SIZE}"

mkdir -p "${ROOT_DIR}/logs"

# Create wrapper script for per-process environment setup
# Placed in ROOT_DIR so it's accessible inside the container
#
# Per LUMI documentation (https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/lumig-job/):
# - ROCR_VISIBLE_DEVICES should be set to SLURM_LOCALID to assign each rank to its GPU
WRAPPER_SCRIPT="${ROOT_DIR}/.slurm_wrapper_${SLURM_JOB_ID}.sh"
cat > "${WRAPPER_SCRIPT}" << 'WRAPPER_INNER_EOF'
#!/bin/bash
export RANK=${SLURM_PROCID}
export LOCAL_RANK=${SLURM_LOCALID}
# GPU selection per LUMI docs - each rank sees only its assigned GPU
export ROCR_VISIBLE_DEVICES=${SLURM_LOCALID}
exec "$@"
WRAPPER_INNER_EOF
chmod +x "${WRAPPER_SCRIPT}"

# Export distributed training variables with SINGULARITYENV_ prefix
# so they're available inside the Singularity container
export SINGULARITYENV_MASTER_ADDR="${MASTER_ADDR}"
export SINGULARITYENV_MASTER_PORT="${MASTER_PORT}"
export SINGULARITYENV_WORLD_SIZE="${WORLD_SIZE}"

# Export HuggingFace token for authenticated downloads
# This prevents 429 rate limiting errors
if [ ! -z "${HF_TOKEN:-}" ]; then
    export SINGULARITYENV_HF_TOKEN="${HF_TOKEN}"
fi

srun --ntasks=$((SLURM_NNODES * SLURM_GPUS_PER_NODE)) \
     --cpu-bind=mask_cpu:${MYMASKS} \
     --export=ALL \
     singularity exec "${SIFPYTORCH}" \
       bash "${WRAPPER_SCRIPT}" ${PYTHON_PATH} -u scripts/train.py --config "${CONFIG_FILE}"

rm -f "${WRAPPER_SCRIPT}"
HEREDOC

chmod +x "${JOB_SCRIPT}"

# Submit a job for each config file (recursively finds all .yaml files)
SUBMITTED=0
while IFS= read -r -d '' cfg; do
    JOB_NAME="bridge-lora-$(basename "${cfg}" .yaml)"

    echo "Submitting: ${cfg}"
    sbatch \
        --job-name="${JOB_NAME}" \
        --account="${ACCOUNT}" \
        --partition="${PARTITION}" \
        --nodes="${NODES}" \
        --gpus-per-node="${GPUS_PER_NODE}" \
        --ntasks-per-node="${GPUS_PER_NODE}" \
        --cpus-per-task="${CPUS_PER_TASK}" \
        --mem="${MEM}" \
        --time="${TIME}" \
        --output="logs/${JOB_NAME}_%j.out" \
        --error="logs/${JOB_NAME}_%j.err" \
        --export=ALL \
        "${JOB_SCRIPT}" "${cfg}" "${ROOT_DIR}" "${SCRATCH_BASE}"

    SUBMITTED=$((SUBMITTED + 1))
done < <(find "${CONFIG_DIR}" -name "*.yaml" -type f -print0 | sort -z)

# Clean up
rm -f "${JOB_SCRIPT}"

echo ""
echo "=========================================="
echo "Submitted ${SUBMITTED} jobs"
echo "=========================================="
