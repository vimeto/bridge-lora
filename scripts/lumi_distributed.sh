#!/bin/bash -e
#SBATCH --job-name=bridge-lora-dist
#SBATCH --account=YOUR_SLURM_ACCOUNT  # edit this for your HPC project
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --partition=small-g
#SBATCH --nodes=1
#SBATCH --gpus-per-node=8
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=56
#SBATCH --mem=480G
#SBATCH --time=02:00:00

# LUMI-G Distributed Inference Script for BridgeLoRA
# =====================================================
# This script launches BOTH the edge server and distributed inference
# on a single node with 8 GPUs:
#   - GPU 7: Edge server (runs connectors)
#   - GPUs 0-6: Backbone (runs frozen transformer layers)
#
# Usage:
#   sbatch scripts/lumi_distributed.sh configs/experiments/distributed/lora_gap2_distributed.yaml
#
# The edge server and inference communicate via TCP on localhost.

ROOT_DIR="${SLURM_SUBMIT_DIR}"

# Parse arguments
CONFIG_FILE="${1:-}"
if [ -z "$CONFIG_FILE" ]; then
    echo "Error: No config file provided"
    echo "Usage: sbatch scripts/lumi_distributed.sh <config_file>"
    exit 1
fi

# Optional: custom input text for generation
INPUT_TEXT="${2:-Hello, how are you today?}"
MAX_TOKENS="${3:-50}"

echo "=========================================="
echo "LUMI-G Distributed Inference"
echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "Config: $CONFIG_FILE"
echo "Input: $INPUT_TEXT"
echo "Max tokens: $MAX_TOKENS"
echo "=========================================="

# Load LUMI base module
module load LUMI/24.03

# PyTorch container
export SIFPYTORCH=/appl/local/containers/sif-images/lumi-pytorch-rocm-6.2.3-python-3.12-pytorch-v2.5.1.sif

if [ ! -f "$SIFPYTORCH" ]; then
    echo "Error: PyTorch container not found at $SIFPYTORCH"
    exit 1
fi
echo "Using container: $SIFPYTORCH"

# Singularity bindings
export SINGULARITY_BIND="/pfs,/scratch,/projappl,/project,/flash,/appl"

# AMD GPU settings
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

# Scratch directory
SCRATCH_BASE="${HF_SCRATCH_DIR:-/scratch/${SLURM_JOB_ACCOUNT}/$(whoami)/bridge-lora}"
mkdir -p "${SCRATCH_BASE}"

export HF_HOME="${SCRATCH_BASE}/hf_cache"
export HF_DATASETS_CACHE="${SCRATCH_BASE}/datasets"
export HUGGINGFACE_HUB_CACHE="${SCRATCH_BASE}/hub"
export WANDB_DIR="${SCRATCH_BASE}/wandb"
mkdir -p "${HF_HOME}" "${HF_DATASETS_CACHE}" "${HUGGINGFACE_HUB_CACHE}" "${WANDB_DIR}"

# Pip/Python user install
export PIP_CACHE_DIR="${SCRATCH_BASE}/pip_cache"
export PYTHONUSERBASE="${SCRATCH_BASE}/python_user"
export PATH="${PYTHONUSERBASE}/bin:${PATH}"
mkdir -p "${PIP_CACHE_DIR}" "${PYTHONUSERBASE}"

export PYTHONUNBUFFERED=1

# Python paths inside container
PYTHON_PATH="/opt/miniconda3/envs/pytorch/bin/python"
PIP_PATH="/opt/miniconda3/envs/pytorch/bin/pip"

# Install dependencies
echo ""
echo "Checking/installing Python dependencies..."
singularity exec "${SIFPYTORCH}" ${PIP_PATH} install --user --quiet wandb
echo "Dependencies ready."

# Export HF token
if [ ! -z "${HF_TOKEN:-}" ]; then
    export SINGULARITYENV_HF_TOKEN="${HF_TOKEN}"
    echo "HF_TOKEN exported to container"
fi

# Output directory for stats
STATS_DIR="${ROOT_DIR}/distributed_results"
mkdir -p "${STATS_DIR}"
STATS_FILE="${STATS_DIR}/stats_${SLURM_JOB_ID}.json"

echo ""
echo "=========================================="
echo "Starting Distributed Inference"
echo "=========================================="
echo ""

cd "${ROOT_DIR}"

# Create a script to launch both processes
LAUNCHER_SCRIPT="${ROOT_DIR}/.dist_launcher_${SLURM_JOB_ID}.sh"
cat > "${LAUNCHER_SCRIPT}" << 'LAUNCHER_EOF'
#!/bin/bash
set -e

CONFIG_FILE="$1"
INPUT_TEXT="$2"
MAX_TOKENS="$3"
STATS_FILE="$4"
PYTHON_PATH="$5"

# GPU assignments
# Edge server: GPU 7 (connectors)
# Backbone: GPU 0 (main inference - uses all model layers)

echo "[Launcher] Starting edge server on GPU 7..."

# Start edge server in background
ROCR_VISIBLE_DEVICES=7 ${PYTHON_PATH} -u scripts/edge_server.py \
    --config "${CONFIG_FILE}" \
    --device cuda:0 \
    2>&1 | sed 's/^/[EdgeServer] /' &
EDGE_PID=$!

# Wait for edge server to start
echo "[Launcher] Waiting for edge server to initialize..."
sleep 10

# Check if edge server is running
if ! kill -0 $EDGE_PID 2>/dev/null; then
    echo "[Launcher] Error: Edge server failed to start"
    exit 1
fi
echo "[Launcher] Edge server running (PID: $EDGE_PID)"

echo "[Launcher] Starting distributed inference on GPU 0..."

# Run inference on GPU 0
ROCR_VISIBLE_DEVICES=0 ${PYTHON_PATH} -u scripts/distributed_inference.py \
    --config "${CONFIG_FILE}" \
    --input "${INPUT_TEXT}" \
    --max-tokens ${MAX_TOKENS} \
    --device cuda:0 \
    --output-stats "${STATS_FILE}" \
    2>&1 | sed 's/^/[Inference] /'
INFERENCE_EXIT=$?

echo "[Launcher] Inference completed with exit code: $INFERENCE_EXIT"

# Stop edge server
echo "[Launcher] Stopping edge server..."
kill $EDGE_PID 2>/dev/null || true
wait $EDGE_PID 2>/dev/null || true

exit $INFERENCE_EXIT
LAUNCHER_EOF
chmod +x "${LAUNCHER_SCRIPT}"

# Run the launcher inside the container
singularity exec "${SIFPYTORCH}" \
    bash "${LAUNCHER_SCRIPT}" \
    "${CONFIG_FILE}" \
    "${INPUT_TEXT}" \
    "${MAX_TOKENS}" \
    "${STATS_FILE}" \
    "${PYTHON_PATH}"

EXIT_CODE=$?

# Clean up
rm -f "${LAUNCHER_SCRIPT}"

echo ""
echo "=========================================="
echo "Job finished with exit code: ${EXIT_CODE}"
echo "Stats saved to: ${STATS_FILE}"
echo "End Time: $(date)"
echo "=========================================="

exit ${EXIT_CODE}
