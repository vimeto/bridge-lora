#!/usr/bin/env bash

# Launch a SLURM job per config under configs/experiments/final.
# Usage:
#   ./scripts/launch_slurm.sh
# Environment:
#   HF_SCRATCH_DIR (optional): scratch path for caches/logs. If unset, defaults to /scratch/$USER/bridge-lora
#   PARTITION, TIME, GPUS, CPUS, MEM: override defaults below if needed.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_DIR="${ROOT_DIR}/configs/experiments/final"
ENV_FILE="${ROOT_DIR}/.env"

# SLURM defaults (override via env if needed)
PARTITION="${PARTITION:-gpusmall}"
TIME="${TIME:-04:00:00}"
GPUS="${GPUS:-a100:1}"
CPUS="${CPUS:-12}"
MEM="${MEM:-64G}"

# Validate time format (D-HH:MM:SS or HH:MM:SS)
if [[ ! "${TIME}" =~ ^([0-9]+-)?[0-9]{2}:[0-9]{2}:[0-9]{2}$ ]]; then
  echo "Invalid TIME format '${TIME}', falling back to 04:00:00" >&2
  TIME="04:00:00"
fi

# Scratch base; fallback to project path if provided
SCRATCH_BASE="${HF_SCRATCH_DIR:-${SCRATCH_BASE:-/scratch/${USER}/bridge-lora}}"

# If a project-specific scratch is known, prefer it
if [ -z "${HF_SCRATCH_DIR:-}" ] && [ -z "${SCRATCH_BASE:-}" ] && [ -n "${PROJECT_SCRATCH:-}" ]; then
  SCRATCH_BASE="${PROJECT_SCRATCH}/bridge-lora"
fi

if [ ! -d "${CONFIG_DIR}" ]; then
  echo "Config directory not found: ${CONFIG_DIR}" >&2
  exit 1
fi

if [ -f "${ENV_FILE}" ]; then
  echo "Loading environment from ${ENV_FILE}"
  set -a
  # shellcheck disable=SC1090
  source "${ENV_FILE}"
  set +a
fi

JOB_SCRIPT="$(mktemp)"
cat > "${JOB_SCRIPT}" <<'EOF'
#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR="${ROOT_DIR}"
CONFIG_FILE="$1"
SCRATCH_BASE="${SCRATCH_BASE}"

# Load env if present
if [ -f "${ROOT_DIR}/.env" ]; then
  set -a
  # shellcheck disable=SC1090
  source "${ROOT_DIR}/.env"
  set +a
fi

# Activate venv if present
if [ -f "${ROOT_DIR}/.venv/bin/activate" ]; then
  # shellcheck disable=SC1091
  source "${ROOT_DIR}/.venv/bin/activate"
fi

export HF_SCRATCH_DIR="${SCRATCH_BASE}"
export DISABLE_TORCH_COMPILE="${DISABLE_TORCH_COMPILE:-1}"
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1
export PYTHONUNBUFFERED=1
cd "${ROOT_DIR}"
source scripts/setup_hpc_env.sh "${SCRATCH_BASE}"

# Get number of GPUs
GPUS_PER_NODE=$(echo $SLURM_GPUS_ON_NODE | cut -d: -f2)
if [ -z "$GPUS_PER_NODE" ]; then
    GPUS_PER_NODE=1
fi

# Master node setup
MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
MASTER_PORT=$(expr 10000 + $(echo -n $SLURM_JOBID | tail -c 4))

echo "Launching training for ${CONFIG_FILE}"
echo "Nodes: $SLURM_NNODES, GPUs/node: $GPUS_PER_NODE, Master: $MASTER_ADDR:$MASTER_PORT"

# Use torchrun for distributed training
uv run torchrun \
    --nnodes=$SLURM_NNODES \
    --nproc_per_node=$GPUS_PER_NODE \
    --rdzv_id=$SLURM_JOB_ID \
    --rdzv_backend=c10d \
    --rdzv_endpoint=$MASTER_ADDR:$MASTER_PORT \
    scripts/train.py --config "${CONFIG_FILE}"
EOF

chmod +x "${JOB_SCRIPT}"

for cfg in "${CONFIG_DIR}"/*.yaml; do
  echo "Submitting ${cfg}"
  sbatch \
    --job-name="bridge-lora" \
    --partition="${PARTITION}" \
    --time="${TIME}" \
    --gres="gpu:${GPUS}" \
    --cpus-per-task="${CPUS}" \
    --mem="${MEM}" \
    --output="slurm-%j.out" \
    ${ACCOUNT:+--account="${ACCOUNT}"} \
    --export=ALL,ROOT_DIR="${ROOT_DIR}",SCRATCH_BASE="${SCRATCH_BASE}" \
    "${JOB_SCRIPT}" "${cfg}"
done

echo "Submitted jobs for configs in ${CONFIG_DIR}"
