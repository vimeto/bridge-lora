#!/bin/bash
#SBATCH --job-name=bridge-lora
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err
#SBATCH --time=24:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --cpus-per-task=4

# Usage: sbatch scripts/slurm_train.sh configs/experiments/aya_lora_rank4.yaml

echo "=========================================="
echo "Job ID: $SLURM_JOB_ID"
echo "Job Name: $SLURM_JOB_NAME"
echo "Node: $SLURM_NODELIST"
echo "Start Time: $(date)"
echo "Config: $1"
echo "=========================================="

# Check if config file provided
if [ -z "$1" ]; then
    echo "Error: No config file provided"
    echo "Usage: sbatch scripts/slurm_train.sh <config_file>"
    exit 1
fi

CONFIG_FILE=$1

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

# Create logs directory if it doesn't exist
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
echo "Job finished with exit code: $EXIT_CODE"
echo "End Time: $(date)"
echo "=========================================="

exit $EXIT_CODE
