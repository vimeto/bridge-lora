#!/bin/bash -e
#SBATCH --job-name=dist-train
#SBATCH --account=YOUR_SLURM_ACCOUNT  # edit this for your HPC project
#SBATCH --output=logs/dist-train_%j.out
#SBATCH --error=logs/dist-train_%j.err
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=10:00:00

# SLURM job script for distributed training on LUMI-G.
# =====================================================================
# This script automatically detects the edge_mode from the config file and
# launches the appropriate processes on a single node.
#
# Time limit: 6 hours (configurable via --time flag when submitting)
#   sbatch --time=12:00:00 scripts/lumi_distributed_train.sh config.yaml  # Override to 12h
#
# Usage:
#   sbatch scripts/lumi_distributed_train.sh configs/experiments/distributed/lora_gap2_distributed.yaml
#
# Or via the launcher (submits multiple configs):
#   ./scripts/lumi_distributed_train_launch.sh configs/experiments/distributed/
#
# Supports two modes (auto-detected from config):
#
# SERVER MODE (edge_mode: server) - Default
#   GPU 7: Edge training server (connectors, optimizer)
#   GPU 0: Backbone training (embedding, frozen backbone, LM head, loss)
#
# EDGE MODE (edge_mode: edge)
#   GPU 0: Backbone server (frozen transformer layers only)
#   GPU 7: Edge training (embedding, connectors, LM head, loss, optimizer)
#
# Communication: TCP over localhost

# SLURM_SUBMIT_DIR is the directory where sbatch was called from
ROOT_DIR="${SLURM_SUBMIT_DIR}"

# Parse arguments
CONFIG_FILE="${1:-}"
if [ -z "${CONFIG_FILE}" ]; then
    echo "Error: No config file provided"
    echo "Usage: sbatch scripts/lumi_distributed_train.sh <config_file>"
    exit 1
fi

if [ ! -f "${CONFIG_FILE}" ]; then
    echo "Error: Config file not found: ${CONFIG_FILE}"
    exit 1
fi

# Detect edge_mode from config file
# Default to "server" if not found or grep fails
EDGE_MODE=$(grep -E "^\s*edge_mode:" "${CONFIG_FILE}" | head -1 | sed 's/.*edge_mode:\s*//' | tr -d ' "' || echo "server")
if [ -z "${EDGE_MODE}" ]; then
    EDGE_MODE="server"
fi

echo "==========================================="
echo "LUMI Distributed Training Job"
echo "==========================================="
echo "Job ID: ${SLURM_JOB_ID}"
echo "Job Name: ${SLURM_JOB_NAME}"
echo "Node: ${SLURM_NODELIST}"
echo "Config: ${CONFIG_FILE}"
echo "Edge Mode: ${EDGE_MODE}"
echo "ROOT_DIR: ${ROOT_DIR}"
echo "Start Time: $(date)"
echo "==========================================="

# Load LUMI modules
module load LUMI/24.03

# PyTorch container
export SIFPYTORCH=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.3-python-3.12-pytorch-v2.5.1.sif

# Verify container exists
if [ ! -f "${SIFPYTORCH}" ]; then
    echo "Error: PyTorch container not found at ${SIFPYTORCH}"
    echo "Available containers:"
    ls /appl/local/containers/sif-images/ | grep -i pytorch | head -5
    exit 1
fi
echo "Using container: ${SIFPYTORCH}"

export SINGULARITY_BIND="/pfs,/scratch,/projappl,/project,/flash,/appl"

# RCCL/NCCL configuration
export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3
export NCCL_NET_GDR_LEVEL=3

# MIOpen cache (avoid Lustre locking issues)
export MIOPEN_USER_DB_PATH="/tmp/$(whoami)-miopen-cache-${SLURM_NODEID}"
export MIOPEN_CUSTOM_CACHE_DIR="${MIOPEN_USER_DB_PATH}"
mkdir -p "${MIOPEN_USER_DB_PATH}"

# CXI configuration
export CXI_FORK_SAFE=1
export CXI_FORK_SAFE_HP=1
export FI_CXI_DISABLE_CQ_HUGETLB=1

# Scratch directory for HuggingFace cache and checkpoints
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

# WandB settings
if [ ! -z "${WANDB_API_KEY:-}" ]; then
    echo "WandB API key configured"
else
    echo "Warning: WANDB_API_KEY not set. WandB logging will not work."
fi

export HF_HOME="${SCRATCH_BASE}/hf_cache"
export HF_DATASETS_CACHE="${SCRATCH_BASE}/datasets"
export HUGGINGFACE_HUB_CACHE="${SCRATCH_BASE}/hub"
export WANDB_DIR="${SCRATCH_BASE}/wandb"
mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}" "${HUGGINGFACE_HUB_CACHE}" "${WANDB_DIR}"

echo "Scratch base: ${SCRATCH_BASE}"
echo "HF cache: ${HF_HOME}"

# Python user install
export PIP_CACHE_DIR="${SCRATCH_BASE}/pip_cache"
export PYTHONUSERBASE="${SCRATCH_BASE}/python_user"
export PATH="${PYTHONUSERBASE}/bin:${PATH}"
mkdir -p "${PIP_CACHE_DIR}" "${PYTHONUSERBASE}"

# Python paths inside container
PYTHON_PATH="/opt/miniconda3/envs/pytorch/bin/python"
PIP_PATH="/opt/miniconda3/envs/pytorch/bin/pip"

# Install dependencies if needed
echo ""
echo "Checking/installing Python dependencies..."
singularity exec "${SIFPYTORCH}" ${PIP_PATH} install --user --quiet wandb
echo "Dependencies ready."

export PYTHONUNBUFFERED=1

# Distributed training settings
# Use dynamic port based on SLURM_JOB_ID to avoid conflicts when multiple jobs run on same node
BASE_PORT=$(( 50000 + (SLURM_JOB_ID % 10000) ))
EDGE_DEVICE="cuda:0"  # Each process sees only its assigned GPU as cuda:0
BACKBONE_DEVICE="cuda:0"

# Output directory
OUTPUT_DIR="${ROOT_DIR}/distributed_results/$(basename ${CONFIG_FILE} .yaml)_${SLURM_JOB_ID}"
mkdir -p "${OUTPUT_DIR}"

# Checkpoint path for edge server
CHECKPOINT_PATH="${OUTPUT_DIR}/connectors_final.pt"

echo ""
echo "Output directory: ${OUTPUT_DIR}"
echo "Base port: ${BASE_PORT}"
echo "==========================================="

# Export HuggingFace token for authenticated downloads
if [ ! -z "${HF_TOKEN:-}" ]; then
    export SINGULARITYENV_HF_TOKEN="${HF_TOKEN}"
    echo "HF_TOKEN exported to container"
fi

cd "${ROOT_DIR}"

# =============================================================================
# Launch training based on edge_mode
# =============================================================================

if [ "${EDGE_MODE}" = "edge" ]; then
    # =========================================================================
    # EDGE MODE: Backbone server on GPU 0, Edge training on GPU 1
    # =========================================================================
    echo ""
    echo "==========================================="
    echo "Running in EDGE MODE"
    echo "  GPU 0: Backbone server (frozen layers)"
    echo "  GPU 1: Edge training (embed + connectors + LM head + loss)"
    echo "==========================================="

    echo ""
    echo "Starting backbone server on GPU 0..."

    # Start backbone server on GPU 0
    ROCR_VISIBLE_DEVICES=0 singularity exec "${SIFPYTORCH}" \
        ${PYTHON_PATH} -u scripts/backbone_server.py \
        --config "${CONFIG_FILE}" \
        --device "${BACKBONE_DEVICE}" \
        --base-port ${BASE_PORT} \
        > "${OUTPUT_DIR}/backbone_server.log" 2>&1 &

    SERVER_PID=$!
    echo "Backbone server started with PID ${SERVER_PID}"

    # Wait for backbone server to start
    echo "Waiting for backbone server to initialize..."
    sleep 20

    # Check if backbone server is still running
    if ! kill -0 ${SERVER_PID} 2>/dev/null; then
        echo "Error: Backbone server failed to start. Check ${OUTPUT_DIR}/backbone_server.log"
        cat "${OUTPUT_DIR}/backbone_server.log"
        exit 1
    fi

    echo ""
    echo "Starting edge training on GPU 1..."

    # Run edge training on GPU 1
    ROCR_VISIBLE_DEVICES=1 singularity exec "${SIFPYTORCH}" \
        ${PYTHON_PATH} -u scripts/edge_mode_train.py \
        --config "${CONFIG_FILE}" \
        --device "${EDGE_DEVICE}" \
        --base-port ${BASE_PORT} \
        2>&1 | tee "${OUTPUT_DIR}/edge_train.log"

    TRAIN_EXIT_CODE=$?

    echo ""
    echo "Training finished with exit code: ${TRAIN_EXIT_CODE}"

    # Stop backbone server gracefully
    echo "Stopping backbone server..."
    if kill -0 ${SERVER_PID} 2>/dev/null; then
        kill -TERM ${SERVER_PID}
        sleep 5
        if kill -0 ${SERVER_PID} 2>/dev/null; then
            kill -KILL ${SERVER_PID}
        fi
    fi

else
    # =========================================================================
    # SERVER MODE (default): Edge server on GPU 1, Backbone training on GPU 0
    # =========================================================================
    echo ""
    echo "==========================================="
    echo "Running in SERVER MODE"
    echo "  GPU 1: Edge server (connectors + optimizer)"
    echo "  GPU 0: Backbone training (embed + backbone + LM head + loss)"
    echo "==========================================="

    echo ""
    echo "Starting edge training server on GPU 1..."

    # Start edge training server on GPU 1
    ROCR_VISIBLE_DEVICES=1 singularity exec "${SIFPYTORCH}" \
        ${PYTHON_PATH} -u scripts/edge_training_server.py \
        --config "${CONFIG_FILE}" \
        --device "${EDGE_DEVICE}" \
        --host localhost \
        --base-port ${BASE_PORT} \
        --save-checkpoint "${CHECKPOINT_PATH}" \
        > "${OUTPUT_DIR}/edge_server.log" 2>&1 &

    SERVER_PID=$!
    echo "Edge server started with PID ${SERVER_PID}"

    # Wait for edge server to start
    echo "Waiting for edge server to initialize..."
    sleep 15

    # Check if edge server is still running
    if ! kill -0 ${SERVER_PID} 2>/dev/null; then
        echo "Error: Edge server failed to start. Check ${OUTPUT_DIR}/edge_server.log"
        cat "${OUTPUT_DIR}/edge_server.log"
        exit 1
    fi

    echo ""
    echo "Starting backbone training on GPU 0..."

    # Run backbone training on GPU 0
    ROCR_VISIBLE_DEVICES=0 singularity exec "${SIFPYTORCH}" \
        ${PYTHON_PATH} -u scripts/distributed_train.py \
        --config "${CONFIG_FILE}" \
        --device "${BACKBONE_DEVICE}" \
        --host localhost \
        --base-port ${BASE_PORT} \
        --output-dir "${OUTPUT_DIR}" \
        2>&1 | tee "${OUTPUT_DIR}/backbone_train.log"

    TRAIN_EXIT_CODE=$?

    echo ""
    echo "Training finished with exit code: ${TRAIN_EXIT_CODE}"

    # Stop edge server gracefully
    echo "Stopping edge server..."
    if kill -0 ${SERVER_PID} 2>/dev/null; then
        kill -TERM ${SERVER_PID}
        sleep 5
        if kill -0 ${SERVER_PID} 2>/dev/null; then
            kill -KILL ${SERVER_PID}
        fi
    fi
fi

echo ""
echo "==========================================="
echo "Job Complete"
echo "==========================================="
echo "Output directory: ${OUTPUT_DIR}"
echo "Edge mode: ${EDGE_MODE}"
if [ "${EDGE_MODE}" = "edge" ]; then
    echo "Backbone server log: ${OUTPUT_DIR}/backbone_server.log"
    echo "Edge training log: ${OUTPUT_DIR}/edge_train.log"
else
    echo "Edge server log: ${OUTPUT_DIR}/edge_server.log"
    echo "Backbone training log: ${OUTPUT_DIR}/backbone_train.log"
fi
if [ -f "${CHECKPOINT_PATH}" ]; then
    echo "Checkpoint saved: ${CHECKPOINT_PATH}"
fi
echo "End Time: $(date)"
echo "==========================================="

exit ${TRAIN_EXIT_CODE}
