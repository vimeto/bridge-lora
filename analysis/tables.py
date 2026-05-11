#!/usr/bin/env python3
"""Table generation module for experiment analysis."""

import sys
from pathlib import Path
from typing import Dict, List, Optional

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
import numpy as np

from analysis.config import (
    TABLES_DIR, CONNECTOR_LABELS, MODEL_LABELS,
)


def save_table(df: pd.DataFrame, name: str, output_dir: Path = TABLES_DIR) -> None:
    """Save table in CSV and LaTeX formats."""
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save CSV
    csv_path = output_dir / f"{name}.csv"
    df.to_csv(csv_path, index=False)
    print(f"  Saved: {name}.csv")

    # Save LaTeX
    tex_path = output_dir / f"{name}.tex"
    latex = df.to_latex(index=False, escape=False, float_format="%.3f")
    with open(tex_path, "w") as f:
        f.write(latex)
    print(f"  Saved: {name}.tex")


def format_number(val, decimals=3):
    """Format number for display, handling NaN."""
    if pd.isna(val):
        return "-"
    return f"{val:.{decimals}f}"


# =============================================================================
# Summary Tables
# =============================================================================

def table_overall_summary(df: pd.DataFrame) -> pd.DataFrame:
    """
    Table 1: Overall summary of all experiments.

    Shows key metrics for all successful runs.
    """
    successful = df[df["is_successful"]].copy()

    # Select and rename columns
    table = successful[[
        "name", "model", "connector_type", "skip_distance",
        "best_val_loss", "wikitext2_post", "runtime_hours",
    ]].copy()

    table.columns = [
        "Experiment", "Model", "Connector", "Skip Dist",
        "Val Loss", "WikiText-2", "Time (h)"
    ]

    # Format values
    table["Model"] = table["Model"].map(MODEL_LABELS)
    table["Connector"] = table["Connector"].map(
        lambda x: CONNECTOR_LABELS.get(x, x)
    )
    table["Skip Dist"] = table["Skip Dist"].apply(
        lambda x: str(int(x)) if pd.notna(x) else "-"
    )

    # Sort by validation loss
    table = table.sort_values("Val Loss").reset_index(drop=True)

    return table


def table_baselines_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """
    Table 2: Baselines comparison.

    Compares full fine-tuning, standard LoRA, and skip-position LoRA.
    """
    baselines = df[df["research_question"] == "baselines"].copy()

    table = baselines[[
        "name", "model", "skip_distance",
        "best_val_loss", "wikitext2_post", "runtime_hours",
    ]].copy()

    # Define better names
    name_map = {
        "baseline_full_finetune": "Full Fine-tuning",
        "baseline_lora_all_layers": "LoRA (All Layers)",
        "baseline_lora_skip_positions_gap2": "LoRA (Skip Pos, gap=2)",
        "baseline_lora_skip_positions_gap4": "LoRA (Skip Pos, gap=4)",
        "baseline_lora_skip_positions_gap15": "LoRA (Skip Pos, gap=15)",
        "llama_lora_all_layers": "Llama: LoRA (All Layers)",
        "qwen3_lora_all_rank16": "Qwen3: LoRA Rank-16 (All)",
    }

    table["Method"] = table["name"].map(name_map)
    table["Model"] = table["model"].map(MODEL_LABELS)

    table = table[[
        "Method", "Model", "best_val_loss", "wikitext2_post", "runtime_hours"
    ]]
    table.columns = ["Method", "Model", "Val Loss", "WikiText-2", "Time (h)"]

    table = table.sort_values("Val Loss").reset_index(drop=True)

    return table


def table_connector_comparison(df: pd.DataFrame) -> pd.DataFrame:
    """
    Table 3: Connector type comparison.

    Compares LoRA, FFN, and Transformer connectors across models.
    """
    connectors = df[df["connector_type"].isin(["lora", "ffn", "transformer"])].copy()
    connectors = connectors[connectors["is_successful"]]

    # Group by model and connector
    grouped = connectors.groupby(["model", "connector_type"]).agg({
        "best_val_loss": ["min", "mean"],
        "wikitext2_post": ["min", "mean"],
    }).round(3)

    grouped.columns = ["Val Loss (Best)", "Val Loss (Mean)",
                      "WikiText-2 (Best)", "WikiText-2 (Mean)"]
    grouped = grouped.reset_index()

    grouped["Model"] = grouped["model"].map(MODEL_LABELS)
    grouped["Connector"] = grouped["connector_type"].map(CONNECTOR_LABELS)

    table = grouped[[
        "Model", "Connector",
        "Val Loss (Best)", "Val Loss (Mean)",
        "WikiText-2 (Best)", "WikiText-2 (Mean)"
    ]]

    return table


def table_skip_distance_analysis(df: pd.DataFrame) -> pd.DataFrame:
    """
    Table 4: Impact of skip distance.

    Shows how different skip distances affect performance.
    """
    # Filter for runs with skip distance
    skip_runs = df[df["skip_distance"].notna() & df["is_successful"]].copy()
    skip_runs = skip_runs[skip_runs["connector_type"].isin(["lora", "ffn", "transformer"])]

    # Pivot table
    pivot = skip_runs.pivot_table(
        index=["model", "connector_type"],
        columns="skip_distance",
        values="best_val_loss",
        aggfunc="first"
    ).round(3)

    pivot = pivot.reset_index()
    pivot["Model"] = pivot["model"].map(MODEL_LABELS)
    pivot["Connector"] = pivot["connector_type"].map(CONNECTOR_LABELS)

    # Rename columns
    new_cols = ["model", "connector_type", "Model", "Connector"]
    for col in pivot.columns:
        if col not in new_cols:
            new_cols.append(f"Gap {int(col)}")

    pivot.columns = new_cols
    pivot = pivot.drop(columns=["model", "connector_type"])

    return pivot


# =============================================================================
# Ablation Tables
# =============================================================================

def table_lora_rank_ablation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Table 5: LoRA rank ablation results.
    """
    lora_runs = df[df["connector_type"] == "lora"].copy()

    # Extract rank
    def extract_rank(name):
        if "rank2" in name:
            return 2
        elif "rank4" in name:
            return 4
        elif "rank8" in name:
            return 8
        elif "rank16" in name:
            return 16
        elif "rank32" in name:
            return 32
        return 4  # Default

    lora_runs["rank"] = lora_runs["name"].apply(extract_rank)
    lora_runs = lora_runs[lora_runs["is_successful"]]

    # Pivot
    pivot = lora_runs.pivot_table(
        index="model",
        columns="rank",
        values=["best_val_loss", "wikitext2_post"],
        aggfunc="first"
    ).round(3)

    # Flatten columns
    pivot.columns = [f"{metric} (r={rank})" for metric, rank in pivot.columns]
    pivot = pivot.reset_index()
    pivot["Model"] = pivot["model"].map(MODEL_LABELS)
    pivot = pivot.drop(columns=["model"])

    # Reorder columns
    cols = ["Model"]
    for r in [2, 4, 8, 16, 32]:
        if f"best_val_loss (r={r})" in pivot.columns:
            cols.append(f"best_val_loss (r={r})")
    for r in [2, 4, 8, 16, 32]:
        if f"wikitext2_post (r={r})" in pivot.columns:
            cols.append(f"wikitext2_post (r={r})")

    pivot = pivot[[c for c in cols if c in pivot.columns]]

    return pivot


def table_transformer_heads_ablation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Table 6: Transformer head count ablation results.
    """
    trans_runs = df[df["connector_type"] == "transformer"].copy()

    def extract_heads(name):
        if "4h" in name:
            return 4
        elif "8h" in name:
            return 8
        elif "16h" in name:
            return 16
        return 8

    trans_runs["heads"] = trans_runs["name"].apply(extract_heads)
    trans_runs = trans_runs[trans_runs["is_successful"]]

    pivot = trans_runs.pivot_table(
        index="model",
        columns="heads",
        values=["best_val_loss", "wikitext2_post"],
        aggfunc="first"
    ).round(3)

    pivot.columns = [f"{metric} ({heads}h)" for metric, heads in pivot.columns]
    pivot = pivot.reset_index()
    pivot["Model"] = pivot["model"].map(MODEL_LABELS)
    pivot = pivot.drop(columns=["model"])

    return pivot


# =============================================================================
# Phase-Specific Tables
# =============================================================================

def table_phase2_embedding_privacy(df: pd.DataFrame) -> pd.DataFrame:
    """
    Table: Phase 2 embedding privacy experiment results.
    """
    phase2 = df[df["phase"] == "phase2"].copy()

    table = phase2[[
        "name", "connector_type", "best_val_loss", "wikitext2_post", "is_successful"
    ]].copy()

    # Clean up names
    name_map = {
        "exp1_transformer_skip_lora_lmhead": "Trans Skip + LoRA LM-Head",
        "exp2_lora_skip_lora_lmhead": "LoRA Skip + LoRA LM-Head",
        "exp3_lora_embed_transformer_skip": "LoRA Embed + Trans Skip",
        "exp4_lora_embed_lora_skip": "LoRA Embed + LoRA Skip",
        "exp5_tied_lora_transformer_skip_rank32": "Tied LoRA (r32) + Trans",
        "exp6_tied_lora_transformer_skip_rank64": "Tied LoRA (r64) + Trans",
        "exp7_tied_lora_only_rank32": "Tied LoRA Only (r32)",
        "exp8_tied_lora_only_rank64": "Tied LoRA Only (r64)",
    }

    table["Configuration"] = table["name"].map(name_map)
    table["Connector"] = table["connector_type"].map(CONNECTOR_LABELS)
    table["Status"] = table["is_successful"].map({True: "Success", False: "Failed"})

    table = table[[
        "Configuration", "Connector", "best_val_loss", "wikitext2_post", "Status"
    ]]
    table.columns = ["Configuration", "Connector", "Val Loss", "WikiText-2", "Status"]

    return table


def table_best_per_category(df: pd.DataFrame) -> pd.DataFrame:
    """
    Table: Best results per category.
    """
    successful = df[df["is_successful"]]

    categories = []

    # Best overall
    best_overall = successful.loc[successful["best_val_loss"].idxmin()]
    categories.append({
        "Category": "Best Overall",
        "Experiment": best_overall["name"],
        "Model": MODEL_LABELS.get(best_overall["model"], best_overall["model"]),
        "Connector": CONNECTOR_LABELS.get(best_overall["connector_type"], best_overall["connector_type"]),
        "Val Loss": best_overall["best_val_loss"],
        "WikiText-2": best_overall["wikitext2_post"],
    })

    # Best per connector
    for conn in ["lora", "ffn", "transformer"]:
        subset = successful[successful["connector_type"] == conn]
        if not subset.empty:
            best = subset.loc[subset["best_val_loss"].idxmin()]
            categories.append({
                "Category": f"Best {CONNECTOR_LABELS[conn]}",
                "Experiment": best["name"],
                "Model": MODEL_LABELS.get(best["model"], best["model"]),
                "Connector": CONNECTOR_LABELS.get(best["connector_type"], best["connector_type"]),
                "Val Loss": best["best_val_loss"],
                "WikiText-2": best["wikitext2_post"],
            })

    # Best per model
    for model in ["qwen3", "llama"]:
        subset = successful[successful["model"] == model]
        if not subset.empty:
            best = subset.loc[subset["best_val_loss"].idxmin()]
            categories.append({
                "Category": f"Best {MODEL_LABELS[model]}",
                "Experiment": best["name"],
                "Model": MODEL_LABELS.get(best["model"], best["model"]),
                "Connector": CONNECTOR_LABELS.get(best["connector_type"], best["connector_type"]),
                "Val Loss": best["best_val_loss"],
                "WikiText-2": best["wikitext2_post"],
            })

    # Best baseline
    baselines = successful[successful["connector_type"] == "unknown"]
    if not baselines.empty:
        best = baselines.loc[baselines["best_val_loss"].idxmin()]
        categories.append({
            "Category": "Best Baseline",
            "Experiment": best["name"],
            "Model": MODEL_LABELS.get(best["model"], best["model"]),
            "Connector": "Baseline",
            "Val Loss": best["best_val_loss"],
            "WikiText-2": best["wikitext2_post"],
        })

    table = pd.DataFrame(categories)
    return table


# =============================================================================
# Summary Statistics
# =============================================================================

def table_summary_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Table: Summary statistics for the experiments.
    """
    stats = []

    # Total runs
    stats.append({"Metric": "Total Runs", "Value": len(df)})
    stats.append({"Metric": "Successful Runs", "Value": df["is_successful"].sum()})
    stats.append({"Metric": "Failed Runs", "Value": (~df["is_successful"]).sum()})

    # By phase
    for phase in ["phase2", "phase3", "phase4", "phase5"]:
        count = (df["phase"] == phase).sum()
        stats.append({"Metric": f"Runs in {phase}", "Value": count})

    # By model
    for model in ["qwen3", "llama"]:
        count = (df["model"] == model).sum()
        stats.append({"Metric": f"Runs on {MODEL_LABELS[model]}", "Value": count})

    # By connector
    for conn in ["lora", "ffn", "transformer", "unknown"]:
        count = (df["connector_type"] == conn).sum()
        stats.append({"Metric": f"Runs with {CONNECTOR_LABELS.get(conn, conn)}", "Value": count})

    # Best metrics
    successful = df[df["is_successful"]]
    if not successful.empty:
        stats.append({"Metric": "Best Val Loss", "Value": f"{successful['best_val_loss'].min():.4f}"})
        stats.append({"Metric": "Best WikiText-2", "Value": f"{successful['wikitext2_post'].min():.4f}"})

    table = pd.DataFrame(stats)
    return table


# =============================================================================
# Main Entry Point
# =============================================================================

def generate_all_tables(df: pd.DataFrame, output_dir: Path = TABLES_DIR) -> None:
    """Generate all analysis tables."""
    print("=" * 60)
    print("Generating Analysis Tables")
    print("=" * 60)

    output_dir.mkdir(parents=True, exist_ok=True)

    tables = [
        ("table01_overall_summary", table_overall_summary),
        ("table02_baselines_comparison", table_baselines_comparison),
        ("table03_connector_comparison", table_connector_comparison),
        ("table04_skip_distance_analysis", table_skip_distance_analysis),
        ("table05_lora_rank_ablation", table_lora_rank_ablation),
        ("table06_transformer_heads_ablation", table_transformer_heads_ablation),
        ("table07_phase2_embedding_privacy", table_phase2_embedding_privacy),
        ("table08_best_per_category", table_best_per_category),
        ("table09_summary_statistics", table_summary_statistics),
    ]

    for name, func in tables:
        print(f"\nGenerating {name}...")
        try:
            table = func(df)
            save_table(table, name, output_dir)
            print(f"  Shape: {table.shape}")
        except Exception as e:
            print(f"  ERROR: {e}")

    print("\n" + "=" * 60)
    print(f"Tables saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    from analysis.data_loader import load_experiment_data

    df, runs = load_experiment_data()
    generate_all_tables(df)
