# Training Scripts Usage

## Local Training

### Quick Test (100 samples, 1 epoch)
```bash
python scripts/train.py --config configs/experiments/test_local.yaml
```

### Full Training with WandB
```bash
# Make sure wandb is installed
pip install wandb

# Login to WandB (one time)
wandb login

# Run training
python scripts/train.py --config configs/experiments/aya_lora_rank4.yaml
```

### Disable WandB
```bash
python scripts/train.py --config configs/experiments/aya_lora_rank4.yaml --no-wandb
```

## HPC/SLURM Training

### Single Job
```bash
# Create logs directory
mkdir -p logs

# Submit single job
sbatch scripts/slurm_train.sh configs/experiments/aya_lora_rank4.yaml

# Check job status
squeue -u $USER

# View logs (while running or after)
tail -f logs/bridge-lora_<JOB_ID>.out
```

### Array Job (Multiple Configs)
```bash
# Runs all 4 example configs in parallel
sbatch scripts/slurm_array.sh

# Check array job status
squeue -u $USER

# View specific task log
tail -f logs/bridge-lora-sweep_<ARRAY_JOB_ID>_<TASK_ID>.out
```

### Cancel Jobs
```bash
# Cancel specific job
scancel <JOB_ID>

# Cancel all your jobs
scancel -u $USER

# Cancel array job
scancel <ARRAY_JOB_ID>
```

## Configuration Tips

### For Quick Testing
- Use `configs/experiments/test_local.yaml`
- Small batch size (2)
- Limited samples (100)
- Short sequences (256)
- No checkpointing

### For Full Training
- Batch size: 4-8 (depending on GPU memory)
- All samples (~9,850 for Aya)
- Longer sequences (512)
- Enable checkpointing every 1000 steps
- Enable WandB for tracking

### Connector Types
1. **LoRA** (`aya_lora_rank4.yaml`)
   - Fastest training
   - ~20K params per connector
   - Good for rapid iteration

2. **FFN** (`aya_ffn_glu.yaml`)
   - Balanced
   - ~650K params per connector
   - More expressive than LoRA

3. **Transformer** (`aya_transformer_block.yaml`)
   - Most expressive
   - ~2M params per connector
   - Requires more GPU memory

4. **Mixed** (`aya_mixed_strategy.yaml`)
   - Different connectors at different depths
   - Best of all worlds

## Monitoring

### WandB Dashboard
- Login to wandb.ai
- Navigate to project "bridge-lora"
- View real-time metrics, curves, system stats

### Local Logs
```bash
# Watch training progress
tail -f logs/bridge-lora_*.out

# Check for errors
tail -f logs/bridge-lora_*.err

# View all recent logs
ls -lt logs/ | head -20
```

## Checkpoints

### Location
Checkpoints are saved to the directory specified in config:
- `logging.save_dir`: e.g., `./checkpoints/aya_lora_rank4/`

### Files
- `step_1000.pt`: Intermediate checkpoint
- `step_2000.pt`: Intermediate checkpoint
- `final.pt`: Final checkpoint after training

### Resume Training
```bash
python scripts/train.py --config configs/experiments/aya_lora_rank4.yaml --resume checkpoints/aya_lora_rank4/step_1000.pt
```

Note: Resume functionality will be implemented in Phase 2

## Troubleshooting

### Out of Memory
- Reduce batch size in config
- Reduce max_length
- Use gradient accumulation (to be added)
- Switch to smaller connector type

### Slow Training
- Check GPU utilization: `nvidia-smi`
- Reduce max_length if sequences are too long
- Use fewer samples for testing
- Enable mixed precision (to be added)

### WandB Not Working
- Check API key: `echo $WANDB_API_KEY`
- Login: `wandb login`
- Disable with `--no-wandb` flag
- Check network connectivity

### SLURM Issues
- Module not found: Edit module load commands in script
- GPU not allocated: Check partition and gres settings
- Time limit exceeded: Increase `--time` in script
- Check cluster documentation for specific requirements
