#!/usr/bin/env python3
"""Fetch the 5 compression rerun experiments from WandB and output data for figures."""

import wandb
import pandas as pd
from pathlib import Path

api = wandb.Api(timeout=60)

# Get the 5 most recent runs (the compression reruns)
runs = list(api.runs('bridge-lora', order='-created_at'))[:5]

print("=" * 70)
print("COMPRESSION RERUN DATA FOR FIGURES")
print("=" * 70)

data = []
for run in runs:
    summary = run.summary._json_dict
    config = run.config

    # Extract compression type from name
    name = run.name
    if 'nocomp' in name:
        compression = 'none'
        compression_k = 1.0
    elif 'int8' in name:
        compression = 'int8'
        compression_k = 1.0
    elif 'topk10' in name:  # Check topk10 before topk1 to avoid false match
        compression = 'topk'
        compression_k = 0.10
    elif 'topk5' in name:
        compression = 'topk'
        compression_k = 0.05
    elif 'topk1' in name:
        compression = 'topk'
        compression_k = 0.01
    else:
        compression = 'unknown'
        compression_k = None

    row = {
        'name': name,
        'state': run.state,
        'compression_type': compression,
        'compression_k': compression_k,
        'final_train_loss': summary.get('train/loss'),
        'final_train_ppl': summary.get('train/perplexity'),
        'final_val_loss': summary.get('val/loss'),
        'final_val_ppl': summary.get('val/perplexity'),
        'training_steps': summary.get('_step', 0),
        'runtime_seconds': summary.get('_runtime'),
    }

    # Add runtime in hours
    if row['runtime_seconds']:
        row['runtime_hours'] = row['runtime_seconds'] / 3600

    data.append(row)

    print(f"\n{name}:")
    print(f"  State: {run.state}")
    print(f"  Compression: {compression} (k={compression_k})")
    print(f"  Train Loss: {row['final_train_loss']:.4f}" if row['final_train_loss'] else "  Train Loss: N/A")
    print(f"  Val Loss: {row['final_val_loss']:.4f}" if row['final_val_loss'] else "  Val Loss: N/A")
    print(f"  Steps: {row['training_steps']}")
    print(f"  Runtime: {row['runtime_hours']:.1f}h" if row.get('runtime_hours') else "  Runtime: N/A")

df = pd.DataFrame(data)

# Sort by compression for nice output
compression_order = {'none': 0, 'int8': 1, 'topk': 2}
df['sort_key'] = df['compression_type'].map(compression_order).fillna(99)
df['sort_key2'] = df['compression_k'].fillna(99)
df = df.sort_values(['sort_key', 'sort_key2']).drop(['sort_key', 'sort_key2'], axis=1)

print("\n" + "=" * 70)
print("SUMMARY TABLE FOR PAPER")
print("=" * 70)

print("\nCompression comparison (all 300 steps):")
print("-" * 60)
print(f"{'Compression':<20} {'Train Loss':>12} {'Val Loss':>12} {'Δ vs None':>12}")
print("-" * 60)

baseline_loss = df[df['compression_type'] == 'none']['final_train_loss'].values[0]
for _, row in df.iterrows():
    comp_name = row['compression_type']
    if comp_name == 'topk':
        comp_name = f"Top-K {int(row['compression_k']*100)}%"
    elif comp_name == 'int8':
        comp_name = "INT8"
    elif comp_name == 'none':
        comp_name = "None (bf16)"

    delta = row['final_train_loss'] - baseline_loss
    delta_pct = (delta / baseline_loss) * 100

    val_str = f"{row['final_val_loss']:.4f}" if row['final_val_loss'] else "N/A"
    print(f"{comp_name:<20} {row['final_train_loss']:>12.4f} {val_str:>12} {delta_pct:>+11.1f}%")

# Save to CSV for figure generation
output_path = Path(__file__).parent.parent / "analysis" / "data" / "compression_rerun.csv"
df.to_csv(output_path, index=False)
print(f"\nSaved to {output_path}")
