#!/usr/bin/env bash

# Launch distributed training jobs on LUMI-G for all configs in a directory.
# ============================================================================
# Usage:
#   ./scripts/lumi_distributed_train_launch.sh                                    # Submit all distributed configs
#   ./scripts/lumi_distributed_train_launch.sh configs/experiments/distributed/   # Submit configs from custom dir
#
# Environment Variables:
#   ACCOUNT   - Billing account (required)
#   PARTITION - SLURM partition (default: small-g)
#   TIME      - Job time limit (default: 12:00:00)
#
# This script submits one job per config file. Each job runs both the
# edge training server and backbone training on a single node.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

CONFIG_DIR="${1:-${ROOT_DIR}/configs/experiments/distributed}"
ENV_FILE="${ROOT_DIR}/.env"

# LUMI-G defaults for distributed training
PARTITION="${PARTITION:-small-g}"
NODES="${NODES:-1}"
TIME="${TIME:-6:00:00}"
GPUS_PER_NODE="${GPUS_PER_NODE:-2}"
CPUS_PER_TASK="${CPUS_PER_TASK:-14}"  # All CPUs for single node
MEM="${MEM:-120G}"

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
    echo "Invalid TIME format '${TIME}', using 12:00:00" >&2
    TIME="12:00:00"
fi

# Check config directory exists
if [ ! -d "${CONFIG_DIR}" ]; then
    echo "Error: Config directory not found: ${CONFIG_DIR}" >&2
    echo "Creating it with a sample config..."
    mkdir -p "${CONFIG_DIR}"
    echo "Please add YAML config files to ${CONFIG_DIR}"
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

echo "==========================================="
echo "LUMI-G Distributed Training Batch"
echo "==========================================="
echo "Config directory: ${CONFIG_DIR}"
echo "Partition: ${PARTITION}"
echo "Nodes: ${NODES}"
echo "GPUs/node: ${GPUS_PER_NODE}"
echo "Time limit: ${TIME}"
echo "Account: ${ACCOUNT}"
echo "Scratch: ${SCRATCH_BASE}"
echo "==========================================="
echo ""

# Ensure directories exist
mkdir -p "${ROOT_DIR}/logs"
mkdir -p "${ROOT_DIR}/distributed_results"

# Count config files
CONFIG_COUNT=$(find "${CONFIG_DIR}" -name "*.yaml" -type f | wc -l)
if [ "${CONFIG_COUNT}" -eq 0 ]; then
    echo "No YAML config files found in ${CONFIG_DIR}"
    exit 1
fi

echo "Found ${CONFIG_COUNT} config file(s)"
echo ""

# Submit a job for each config file
SUBMITTED=0
while IFS= read -r -d '' cfg; do
    JOB_NAME="dist-train-$(basename "${cfg}" .yaml)"

    echo "Submitting: ${cfg}"
    sbatch \
        --job-name="${JOB_NAME}" \
        --account="${ACCOUNT}" \
        --partition="${PARTITION}" \
        --nodes="${NODES}" \
        --gpus-per-node="${GPUS_PER_NODE}" \
        --ntasks-per-node=1 \
        --cpus-per-task="${CPUS_PER_TASK}" \
        --mem="${MEM}" \
        --time="${TIME}" \
        --output="logs/${JOB_NAME}_%j.out" \
        --error="logs/${JOB_NAME}_%j.err" \
        --export=ALL,CONFIG_FILE="${cfg}",HF_SCRATCH_DIR="${SCRATCH_BASE}" \
        "${ROOT_DIR}/scripts/lumi_distributed_train.sh" "${cfg}"

    SUBMITTED=$((SUBMITTED + 1))
done < <(find "${CONFIG_DIR}" -name "*.yaml" -type f -print0 | sort -z)

echo ""
echo "==========================================="
echo "Submitted ${SUBMITTED} distributed training jobs"
echo "==========================================="
echo ""
echo "Monitor jobs with: squeue -u ${USER}"
echo "View logs in: ${ROOT_DIR}/logs/"
echo "Results in: ${ROOT_DIR}/distributed_results/"
