#!/usr/bin/env python3
"""Fetch experiment data from WandB for analysis."""

import json
import os
from pathlib import Path

import pandas as pd
import wandb

# Configuration
WANDB_PROJECT = "bridge-lora-collaborative"
TAG_FILTER = "export"
OUTPUT_DIR = Path(__file__).parent / "data"


def fetch_runs_with_tag(project: str, tag: str) -> list:
    """Fetch all runs with a specific tag from WandB."""
    api = wandb.Api()

    # Get runs with the specified tag
    runs = api.runs(
        project,
        filters={"tags": tag}
    )

    print(f"Found {len(runs)} runs with tag '{tag}'")
    return list(runs)


def extract_run_data(run) -> dict:
    """Extract relevant data from a WandB run."""
    # Get run metadata
    run_data = {
        "id": run.id,
        "name": run.name,
        "state": run.state,
        "tags": run.tags,
        "created_at": run.created_at,
        "runtime_seconds": run.summary.get("_runtime", None),
    }

    # Get config (WandB flattens nested configs)
    config = dict(run.config)
    run_data["config"] = config

    # Extract key config values (flat structure in WandB)
    run_data["connector_type"] = config.get("connector_type", "unknown")
    run_data["skip_distance"] = config.get("skip_distance", None)
    run_data["batch_size"] = config.get("batch_size", None)
    run_data["learning_rate"] = config.get("learning_rate", None)
    run_data["epochs"] = config.get("epochs", None)
    run_data["world_size"] = config.get("world_size", None)
    run_data["model"] = config.get("model", None)
    run_data["dataset"] = config.get("dataset", None)

    # Determine strategy from run name
    if "fanin_last" in run.name:
        run_data["strategy"] = "fanin_last"
    else:
        run_data["strategy"] = "uniform"

    # Get summary metrics (final values)
    summary = dict(run.summary)
    run_data["summary"] = summary

    # Extract key summary metrics
    run_data["best_val_loss"] = summary.get("best_val_loss", None)
    run_data["final_train_loss"] = summary.get("train/epoch_loss", None)
    run_data["final_val_loss"] = summary.get("val/epoch_loss", None)

    # Reference eval metrics (pre and post training)
    run_data["wikitext2_pre"] = summary.get("ref/pre/wikitext2_val_loss", None)
    run_data["wikitext2_post"] = summary.get("ref/post/wikitext2_val_loss", None)

    # Collaborative metrics
    run_data["collab_compute_time_ms"] = summary.get("collab/total_compute_time_ms", None)
    run_data["collab_network_time_ms"] = summary.get("collab/total_network_time_ms", None)
    run_data["collab_bytes_transferred_gb"] = summary.get("collab/total_bytes_transferred_gb", None)
    run_data["collab_network_overhead"] = summary.get("collab/network_overhead_ratio", None)
    run_data["collab_latency_p50"] = summary.get("collab/latency_p50_ms", None)
    run_data["collab_latency_p95"] = summary.get("collab/latency_p95_ms", None)
    run_data["collab_latency_p99"] = summary.get("collab/latency_p99_ms", None)
    run_data["collab_avg_compute_per_step"] = summary.get("collab/avg_compute_time_per_step_ms", None)
    run_data["collab_avg_network_per_step"] = summary.get("collab/avg_network_time_per_step_ms", None)

    # System metrics
    run_data["gpu_mem_allocated_gb"] = summary.get("system/gpu_mem_allocated_gb", None)
    run_data["gpu_mem_reserved_gb"] = summary.get("system/gpu_mem_reserved_gb", None)

    # Training metrics
    run_data["final_perplexity"] = summary.get("train/perplexity", None)
    run_data["steps_per_sec"] = summary.get("train/steps_per_sec", None)

    # Get history (time series data)
    try:
        history = run.history(pandas=True)
        run_data["history"] = history.to_dict(orient="records")
        run_data["num_steps"] = len(history)
    except Exception as e:
        print(f"  Warning: Could not fetch history for {run.name}: {e}")
        run_data["history"] = []
        run_data["num_steps"] = 0

    return run_data


def save_data(runs_data: list, output_dir: Path):
    """Save fetched data to files."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save full data as JSON
    json_path = output_dir / "runs_full.json"
    with open(json_path, "w") as f:
        json.dump(runs_data, f, indent=2, default=str)
    print(f"Saved full data to {json_path}")

    # Create summary DataFrame
    summary_rows = []
    for run in runs_data:
        row = {
            "name": run["name"],
            "state": run["state"],
            "connector_type": run["connector_type"],
            "skip_distance": run["skip_distance"],
            "strategy": run["strategy"],
            "batch_size": run["batch_size"],
            "learning_rate": run["learning_rate"],
            "epochs": run["epochs"],
            "best_val_loss": run["best_val_loss"],
            "final_train_loss": run["final_train_loss"],
            "final_val_loss": run["final_val_loss"],
            "wikitext2_pre": run["wikitext2_pre"],
            "wikitext2_post": run["wikitext2_post"],
            "final_perplexity": run["final_perplexity"],
            "collab_compute_time_ms": run["collab_compute_time_ms"],
            "collab_network_time_ms": run["collab_network_time_ms"],
            "collab_bytes_transferred_gb": run["collab_bytes_transferred_gb"],
            "collab_network_overhead": run["collab_network_overhead"],
            "collab_latency_p50": run["collab_latency_p50"],
            "collab_latency_p95": run["collab_latency_p95"],
            "collab_avg_compute_per_step": run["collab_avg_compute_per_step"],
            "collab_avg_network_per_step": run["collab_avg_network_per_step"],
            "gpu_mem_allocated_gb": run["gpu_mem_allocated_gb"],
            "gpu_mem_reserved_gb": run["gpu_mem_reserved_gb"],
            "steps_per_sec": run["steps_per_sec"],
            "num_steps": run["num_steps"],
            "runtime_seconds": run["runtime_seconds"],
        }
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    csv_path = output_dir / "runs_summary.csv"
    summary_df.to_csv(csv_path, index=False)
    print(f"Saved summary to {csv_path}")

    # Save individual run histories
    histories_dir = output_dir / "histories"
    histories_dir.mkdir(exist_ok=True)

    for run in runs_data:
        if run["history"]:
            history_df = pd.DataFrame(run["history"])
            history_path = histories_dir / f"{run['name']}.csv"
            history_df.to_csv(history_path, index=False)

    print(f"Saved {len(runs_data)} history files to {histories_dir}")

    return summary_df


def main():
    print("=" * 60)
    print("Fetching WandB Data")
    print("=" * 60)
    print(f"Project: {WANDB_PROJECT}")
    print(f"Tag filter: {TAG_FILTER}")
    print()

    # Fetch runs
    runs = fetch_runs_with_tag(WANDB_PROJECT, TAG_FILTER)

    if not runs:
        print("No runs found!")
        return

    # Extract data from each run
    print("\nExtracting run data...")
    runs_data = []
    for i, run in enumerate(runs):
        print(f"  [{i+1}/{len(runs)}] {run.name} ({run.state})")
        run_data = extract_run_data(run)
        runs_data.append(run_data)

    # Save data
    print("\nSaving data...")
    summary_df = save_data(runs_data, OUTPUT_DIR)

    # Print summary
    print("\n" + "=" * 60)
    print("Summary")
    print("=" * 60)
    print(f"Total runs: {len(runs_data)}")
    print(f"Completed: {sum(1 for r in runs_data if r['state'] == 'finished')}")
    print(f"Failed: {sum(1 for r in runs_data if r['state'] == 'failed')}")
    print(f"Running: {sum(1 for r in runs_data if r['state'] == 'running')}")

    print("\nRuns by connector type:")
    print(summary_df.groupby("connector_type")["name"].count())

    print("\nRuns by skip distance:")
    print(summary_df.groupby("skip_distance")["name"].count())

    print("\n" + "=" * 60)
    print("Data saved to:", OUTPUT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    main()
