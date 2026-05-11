#!/bin/bash
#SBATCH --job-name=bridge-lora-sweep
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4
#SBATCH --array=0-3

# Usage: sbatch scripts/slurm_array.sh
# This will run all configs in configs/experiments/ as an array job

echo "=========================================="
echo "Array Job ID: $SLURM_ARRAY_JOB_ID"
echo "Task ID: $SLURM_ARRAY_TASK_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "=========================================="

# Define array of config files
CONFIGS=(
    "configs/experiments/aya_lora_rank4.yaml"
    "configs/experiments/aya_ffn_glu.yaml"
    "configs/experiments/aya_transformer_block.yaml"
    "configs/experiments/aya_mixed_strategy.yaml"
)

# Get config for this task
CONFIG_FILE=${CONFIGS[$SLURM_ARRAY_TASK_ID]}

echo "Config file: $CONFIG_FILE"
echo ""

# Load modules (adjust for your cluster)
module load cuda/12.1 2>/dev/null || echo "CUDA module not found, skipping"
module load python/3.11 2>/dev/null || echo "Python module not found, skipping"

# Activate virtual environment
if [ -d ".venv" ]; then
    source .venv/bin/activate
    echo "✓ Virtual environment activated"
else
    echo "Warning: No .venv found, using system Python"
fi

# Print environment info
echo ""
echo "Environment:"
python --version
which python
echo ""

# Check GPU availability
if command -v nvidia-smi &> /dev/null; then
    echo "GPU Info:"
    nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
    echo ""
fi

# Create logs directory
mkdir -p logs

# Set WandB API key if available
if [ ! -z "$WANDB_API_KEY" ]; then
    export WANDB_API_KEY=$WANDB_API_KEY
    echo "✓ WandB API key set"
fi

# Run training
echo "Starting training with config: $CONFIG_FILE"
echo "=========================================="
echo ""

python scripts/train.py --config "$CONFIG_FILE"

EXIT_CODE=$?

echo ""
echo "=========================================="
echo "Task $SLURM_ARRAY_TASK_ID finished with exit code: $EXIT_CODE"
echo "End Time: $(date)"
echo "=========================================="

exit $EXIT_CODE
