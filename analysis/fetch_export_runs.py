#!/usr/bin/env python3
"""Fetch all runs with 'export' tag from WandB and save to CSV for figure generation.

Updated 2025-12-04: Now includes distributed training metadata (edge mode, latency,
compression) and uses train/loss as fallback when best_val_loss is not available.
"""

import json
import pandas as pd
import wandb
from pathlib import Path

# Configuration
WANDB_PROJECT = "anonymous/bridge-lora"
TAG_FILTER = "export"
OUTPUT_DIR = Path(__file__).parent / "data"


def main():
    print("=" * 70)
    print("Fetching WandB Runs with 'export' Tag")
    print("=" * 70)
    print(f"Project: {WANDB_PROJECT}")
    print(f"Tag filter: {TAG_FILTER}")
    print()

    api = wandb.Api(timeout=60)

    # Fetch runs with export tag
    runs = api.runs(WANDB_PROJECT, filters={"tags": TAG_FILTER})
    runs_list = list(runs)
    print(f"Found {len(runs_list)} runs with tag '{TAG_FILTER}'")

    # Extract data
    data = []
    for run in runs_list:
        summary = run.summary._json_dict
        config = run.config
        tags = run.tags or []

        # Extract connector type from config or tags
        connector_type = config.get("connector_type", "unknown")
        if connector_type == "unknown":
            # Try to infer from tags
            if "lora" in tags:
                connector_type = "lora"
            elif "ffn" in tags:
                connector_type = "ffn"
            elif "transformer" in tags:
                connector_type = "transformer"

        # Extract model from config or name
        model = config.get("model", "unknown")
        if model == "unknown":
            if "llama" in run.name.lower():
                model = "llama"
            elif "qwen3" in run.name.lower():
                model = "qwen3"

        # Extract dataset
        dataset = config.get("dataset", "aya-sft")

        # Extract distributed training metadata
        is_distributed = False
        edge_mode = None
        added_latency_ms = 0
        compression_type = None

        if "collaborative" in config:
            collab = config.get("collaborative", {})
            dist = collab.get("distributed", {})
            is_distributed = dist.get("enabled", False)
            edge_mode = dist.get("edge_mode", "server")
            added_latency_ms = dist.get("added_latency_ms", 0)
            comp = config.get("compression", {})
            if comp:
                compression_type = comp.get("type", "none")

        # Also infer from tags if not in config
        if not is_distributed:
            if "distributed" in tags:
                is_distributed = True
            if "edge_mode" in tags:
                edge_mode = "edge"
            elif "server_mode" in tags:
                edge_mode = "server"
            if "compression" in tags:
                compression_type = "topk"

        # Get training steps
        training_steps = summary.get("_step", 0)

        # Effective loss: prefer best_val_loss, fall back to train/loss
        best_val_loss = summary.get("best_val_loss")
        train_loss = summary.get("train/loss")
        effective_loss = best_val_loss if best_val_loss is not None else train_loss

        row = {
            "name": run.name,
            "id": run.id,
            "state": run.state,
            "tags": str(tags),
            "connector_type": connector_type,
            "skip_distance": config.get("skip_distance"),
            "model": model,
            "dataset": dataset,
            # Loss metrics
            "best_val_loss": best_val_loss,
            "final_train_loss": train_loss,
            "effective_loss": effective_loss,
            "best_val_ppl": summary.get("best_val_ppl"),
            "final_train_ppl": summary.get("train/perplexity"),
            # Reference eval metrics
            "wikitext2_pre": summary.get("reference_eval/wikitext/loss_start"),
            "wikitext2_post": summary.get("reference_eval/wikitext/loss"),
            "wikitext_ppl_pre": summary.get("reference_eval/wikitext/perplexity_start"),
            "wikitext_ppl_post": summary.get("reference_eval/wikitext/perplexity"),
            "c4_loss_pre": summary.get("reference_eval/c4/loss_start"),
            "c4_loss_post": summary.get("reference_eval/c4/loss"),
            # Runtime and steps
            "runtime_seconds": summary.get("_runtime"),
            "training_steps": training_steps,
            # Distributed training metadata
            "is_distributed": is_distributed,
            "edge_mode": edge_mode,
            "added_latency_ms": added_latency_ms,
            "compression_type": compression_type,
            # Config for reference
            "config": json.dumps({
                k: v for k, v in config.items()
                if k in ["model", "epochs", "dataset", "batch_size", "world_size",
                         "learning_rate", "skip_distance", "connector_type",
                         "training_mode", "lora_rank", "lora_alpha"]
            }),
        }
        data.append(row)

        # Print with effective loss
        loss_str = f"{effective_loss:.4f}" if effective_loss else "N/A"
        dist_str = f" [DIST: {edge_mode}]" if is_distributed else ""
        print(f"  {run.name}: loss={loss_str}{dist_str}")

    # Create DataFrame and save
    df = pd.DataFrame(data)

    # Add derived columns - use effective_loss for success check
    df["is_successful"] = df["effective_loss"].apply(
        lambda x: x < 5 if pd.notna(x) else False
    )
    df["runtime_minutes"] = df["runtime_seconds"].apply(
        lambda x: x / 60 if pd.notna(x) else None
    )

    # Sort by name
    df = df.sort_values("name")

    # Save
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = OUTPUT_DIR / "export_runs.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved {len(df)} runs to {csv_path}")

    # Print summary
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Total runs: {len(df)}")
    print(f"Successful (loss < 5): {df['is_successful'].sum()}")

    print("\nBy model:")
    print(df.groupby("model")["name"].count())

    print("\nBy connector type:")
    print(df.groupby("connector_type")["name"].count())

    # Distributed training summary
    dist_df = df[df["is_distributed"] == True]
    if len(dist_df) > 0:
        print(f"\n--- DISTRIBUTED TRAINING RUNS: {len(dist_df)} ---")
        print("\nBy edge mode:")
        print(dist_df.groupby("edge_mode")["name"].count())

        if dist_df["compression_type"].notna().any():
            print("\nBy compression type:")
            print(dist_df.groupby("compression_type")["name"].count())

        print("\nDistributed runs detail:")
        for _, row in dist_df.sort_values("effective_loss").iterrows():
            loss_str = f"{row['effective_loss']:.4f}" if pd.notna(row['effective_loss']) else "N/A"
            latency_str = f"lat={row['added_latency_ms']}ms" if row['added_latency_ms'] > 0 else ""
            comp_str = f"comp={row['compression_type']}" if row['compression_type'] else ""
            extra = ", ".join(filter(None, [latency_str, comp_str]))
            steps_str = f"steps={row['training_steps']}"
            runtime_str = f"runtime={row['runtime_minutes']:.1f}min" if pd.notna(row['runtime_minutes']) else ""
            print(f"  {row['name']}: loss={loss_str}, {row['edge_mode']}, {steps_str}, {runtime_str} {extra}")

    print("\nBest runs per category (using effective_loss):")
    for model in ["llama", "qwen3"]:
        model_df = df[(df["model"] == model) & (df["is_successful"]) & (df["is_distributed"] == False)]
        if len(model_df) > 0:
            best = model_df.loc[model_df["effective_loss"].idxmin()]
            print(f"  {model} (single-machine): {best['name']} (loss={best['effective_loss']:.4f})")


if __name__ == "__main__":
    main()
