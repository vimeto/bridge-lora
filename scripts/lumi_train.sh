#!/bin/bash -e
#SBATCH --job-name=bridge-lora
#SBATCH --account=YOUR_SLURM_ACCOUNT  # edit this for your HPC project
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --mem=480G
#SBATCH --time=24:00:00

# LUMI-G Training Script for BridgeLoRA
# =======================================
# Usage: sbatch scripts/lumi_train.sh configs/experiments/datasets/finemath_transformer_gap2.yaml
#
# This script is specifically configured for LUMI-G AMD GPU nodes.
# For collaborative training with simulated edge devices, use:
#   sbatch scripts/lumi_train.sh configs/collaborative/your_config.yaml

# SLURM_SUBMIT_DIR is the directory where sbatch was called from
# This is more reliable than BASH_SOURCE in SLURM context
ROOT_DIR="${SLURM_SUBMIT_DIR}"

# Logs directory should already exist (created by SLURM for --output)

# Parse arguments
CONFIG_FILE="${1:-}"
if [ -z "$CONFIG_FILE" ]; then
    echo "Error: No config file provided"
    echo "Usage: sbatch scripts/lumi_train.sh <config_file>"
    exit 1
fi

echo "=========================================="
echo "LUMI-G BridgeLoRA Training"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Nodes: $SLURM_NNODES"
echo "GPUs per node: $SLURM_GPUS_PER_NODE"
echo "Tasks per node: $SLURM_NTASKS_PER_NODE"
echo "Node list: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "Config: $CONFIG_FILE"
echo "=========================================="

# Load LUMI base module
module load LUMI/24.03

# Use pre-installed PyTorch container directly (no EasyBuild module needed)
# This avoids home directory quota issues
# See: https://lumi-supercomputer.github.io/LUMI-EasyBuild-docs/p/PyTorch/
export SIFPYTORCH=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.3-python-3.12-pytorch-v2.5.1.sif

# Verify container exists
if [ ! -f "$SIFPYTORCH" ]; then
    echo "Error: PyTorch container not found at $SIFPYTORCH"
    echo "Available containers:"
    ls /appl/local/containers/sif-images/ | grep -i pytorch | head -5
    exit 1
fi
echo "Using container: $SIFPYTORCH"

# Set up Singularity bindings for LUMI filesystem
export SINGULARITY_BIND="/pfs,/scratch,/projappl,/project,/flash,/appl"

# RCCL (AMD's NCCL equivalent) configuration for Slingshot interconnect
export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3
export NCCL_NET_GDR_LEVEL=3

# MIOpen cache configuration (avoid Lustre locking issues)
export MIOPEN_USER_DB_PATH="/tmp/$(whoami)-miopen-cache-${SLURM_NODEID}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
mkdir -p "${MIOPEN_USER_DB_PATH}"

# CXI (Slingshot) configuration
export CXI_FORK_SAFE=1
export CXI_FORK_SAFE_HP=1
export FI_CXI_DISABLE_CQ_HUGETLB=1

# Scratch directory for HuggingFace cache and checkpoints
# Adjust project number as needed
SCRATCH_BASE="${HF_SCRATCH_DIR:-/scratch/${SLURM_JOB_ACCOUNT}/$(whoami)/bridge-lora}"
mkdir -p "${SCRATCH_BASE}"

# Load environment variables from .env file (contains WANDB_API_KEY, HF_TOKEN)
if [ -f "${SCRATCH_BASE}/.env" ]; then
    echo "Loading environment from ${SCRATCH_BASE}/.env"
    set -a
    source "${SCRATCH_BASE}/.env"
    set +a
elif [ -f "${ROOT_DIR}/.env" ]; then
    echo "Loading environment from ${ROOT_DIR}/.env"
    set -a
    source "${ROOT_DIR}/.env"
    set +a
fi

export HF_HOME="${SCRATCH_BASE}/hf_cache"
export HF_DATASETS_CACHE="${SCRATCH_BASE}/datasets"
export HUGGINGFACE_HUB_CACHE="${SCRATCH_BASE}/hub"
# Note: TRANSFORMERS_CACHE is deprecated, HF_HOME is used instead
export WANDB_DIR="${SCRATCH_BASE}/wandb"

mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}" "${HUGGINGFACE_HUB_CACHE}" "${WANDB_DIR}"

echo "Scratch base: ${SCRATCH_BASE}"
echo "HF cache: ${HF_HOME}"

# Python settings
export PYTHONUNBUFFERED=1

# Pip cache and user install directory (for installing wandb etc.)
export PIP_CACHE_DIR="${SCRATCH_BASE}/pip_cache"
export PYTHONUSERBASE="${SCRATCH_BASE}/python_user"
export PATH="${PYTHONUSERBASE}/bin:${PATH}"
mkdir -p "${PIP_CACHE_DIR}" "${PYTHONUSERBASE}"

# WandB settings
if [ ! -z "${WANDB_API_KEY:-}" ]; then
    echo "WandB API key set"
else
    echo "Warning: WANDB_API_KEY not set. WandB logging may not work."
fi

# Python path inside the container
PYTHON_PATH="/opt/miniconda3/envs/pytorch/bin/python"
PIP_PATH="/opt/miniconda3/envs/pytorch/bin/pip"

# Install wandb and other dependencies if not already installed
# Using --user to install to PYTHONUSERBASE (on scratch filesystem)
echo ""
echo "Checking/installing Python dependencies..."
singularity exec "${SIFPYTORCH}" ${PIP_PATH} install --user --quiet wandb
echo "Dependencies ready."

# CPU binding masks for optimal GPU-CPU affinity on LUMI-G
# Each GPU is assigned to specific CPU cores for optimal performance
MYMASKS="0xfe000000000000,0xfe00000000000000,0xfe0000,0xfe000000,0xfe,0xfe00,0xfe00000000,0xfe0000000000"

# Master node setup for distributed training
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$(( 10000 + SLURM_JOB_ID % 50000 ))

export MASTER_ADDR
export MASTER_PORT
export WORLD_SIZE=$(( SLURM_NNODES * SLURM_GPUS_PER_NODE ))

echo ""
echo "Distributed Training Setup:"
echo "Master: ${MASTER_ADDR}:${MASTER_PORT}"
echo "World size: ${WORLD_SIZE}"
echo "ROOT_DIR: ${ROOT_DIR}"
echo "=========================================="
echo ""
echo "Starting training..."

# Run with srun + singularity
cd "${ROOT_DIR}"

# Create a wrapper script that sets up per-process environment variables
# SLURM_PROCID gives the global rank, SLURM_LOCALID gives the local rank within the node
# The script is placed in the project directory so it's accessible inside the container
#
# Per LUMI documentation (https://docs.lumi-supercomputer.eu/runjobs/scheduled-jobs/lumig-job/):
# - ROCR_VISIBLE_DEVICES should be set to SLURM_LOCALID to assign each rank to its GPU
# - This is the standard approach for GPU selection on LUMI-G
WRAPPER_SCRIPT="${ROOT_DIR}/.slurm_wrapper_${SLURM_JOB_ID}.sh"
cat > "${WRAPPER_SCRIPT}" << 'WRAPPER_EOF'
#!/bin/bash
# Set distributed training environment variables from SLURM
export RANK=${SLURM_PROCID}
export LOCAL_RANK=${SLURM_LOCALID}
# GPU selection per LUMI docs - each rank sees only its assigned GPU
export ROCR_VISIBLE_DEVICES=${SLURM_LOCALID}
# Execute the training script
exec "$@"
WRAPPER_EOF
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
    echo "HF_TOKEN exported to container"
fi

srun --ntasks=$((SLURM_NNODES * SLURM_GPUS_PER_NODE)) \
     --cpu-bind=mask_cpu:${MYMASKS} \
     --export=ALL \
     singularity exec "${SIFPYTORCH}" \
       bash "${WRAPPER_SCRIPT}" ${PYTHON_PATH} -u scripts/train.py --config "${CONFIG_FILE}"

EXIT_CODE=$?

# Clean up wrapper script
rm -f "${WRAPPER_SCRIPT}"

echo ""
echo "=========================================="
echo "Job finished with exit code: ${EXIT_CODE}"
echo "End Time: $(date)"
echo "=========================================="

exit ${EXIT_CODE}
