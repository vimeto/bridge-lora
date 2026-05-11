#!/usr/bin/env python3
"""Figure generation module for experiment analysis."""

import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd
import seaborn as sns

from analysis.config import (
    FIGURES_DIR, STYLE_CONFIG,
    CONNECTOR_COLORS, MODEL_COLORS, PHASE_COLORS,
    CONNECTOR_LABELS, MODEL_LABELS,
)


def setup_style():
    """Setup matplotlib style for publication-quality figures."""
    plt.style.use("seaborn-v0_8-whitegrid")
    plt.rcParams.update(STYLE_CONFIG)


def save_figure(fig: plt.Figure, name: str, output_dir: Path = FIGURES_DIR):
    """Save figure in both PNG and PDF formats."""
    output_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_dir / f"{name}.png", dpi=150, bbox_inches="tight")
    fig.savefig(output_dir / f"{name}.pdf", bbox_inches="tight")
    print(f"  Saved: {name}.png, {name}.pdf")


# =============================================================================
# Phase 2: Embedding Privacy Experiments
# =============================================================================

def figure_phase2_embedding_privacy(df: pd.DataFrame) -> plt.Figure:
    """
    Figure: Phase 2 Embedding Privacy Experiments

    Compares different approaches to keeping embeddings private:
    - exp1: Transformer skip + LoRA LM head
    - exp2: LoRA skip + LoRA LM head
    - exp3: LoRA embed + Transformer skip
    - exp4: LoRA embed + LoRA skip
    """
    setup_style()

    phase2 = df[(df["phase"] == "phase2") & (df["is_successful"])]

    if phase2.empty:
        print("  Warning: No successful Phase 2 runs found")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(0.5, 0.5, "No successful Phase 2 runs", ha="center", va="center")
        return fig

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Validation Loss comparison
    ax1 = axes[0]
    phase2_sorted = phase2.sort_values("best_val_loss")
    colors = [CONNECTOR_COLORS.get(c, "#7f7f7f") for c in phase2_sorted["connector_type"]]

    bars = ax1.barh(range(len(phase2_sorted)), phase2_sorted["best_val_loss"], color=colors)
    ax1.set_yticks(range(len(phase2_sorted)))
    ax1.set_yticklabels([n.replace("_", "\n") for n in phase2_sorted["name"]], fontsize=9)
    ax1.set_xlabel("Validation Loss")
    ax1.set_title("(a) Validation Loss\n(Lower is Better)")
    ax1.invert_yaxis()

    # Add value labels
    for i, (bar, val) in enumerate(zip(bars, phase2_sorted["best_val_loss"])):
        ax1.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=9)

    # Right: WikiText-2 Perplexity
    ax2 = axes[1]
    phase2_wiki = phase2_sorted.dropna(subset=["wikitext2_post"])

    if not phase2_wiki.empty:
        colors2 = [CONNECTOR_COLORS.get(c, "#7f7f7f") for c in phase2_wiki["connector_type"]]
        bars2 = ax2.barh(range(len(phase2_wiki)), phase2_wiki["wikitext2_post"], color=colors2)
        ax2.set_yticks(range(len(phase2_wiki)))
        ax2.set_yticklabels([n.replace("_", "\n") for n in phase2_wiki["name"]], fontsize=9)
        ax2.set_xlabel("WikiText-2 Loss (Post-Training)")
        ax2.set_title("(b) WikiText-2 Evaluation\n(Lower is Better)")
        ax2.invert_yaxis()

        for i, (bar, val) in enumerate(zip(bars2, phase2_wiki["wikitext2_post"])):
            ax2.text(val + 0.02, bar.get_y() + bar.get_height()/2,
                    f"{val:.2f}", va="center", fontsize=9)

    # Add legend
    legend_elements = [
        mpatches.Patch(color=CONNECTOR_COLORS["lora"], label="LoRA"),
        mpatches.Patch(color=CONNECTOR_COLORS["transformer"], label="Transformer"),
    ]
    fig.legend(handles=legend_elements, loc="upper right", bbox_to_anchor=(0.98, 0.98))

    fig.suptitle("Phase 2: Embedding Privacy Experiments\n"
                 "(Can we skip layers without training embeddings?)", fontsize=13, y=1.02)
    plt.tight_layout()
    return fig


# =============================================================================
# Phase 3: Baselines Comparison
# =============================================================================

def figure_phase3_baselines(df: pd.DataFrame) -> plt.Figure:
    """
    Figure: Phase 3 Baseline Comparisons

    Compares:
    - Full fine-tuning (all parameters trainable)
    - LoRA on all layers
    - LoRA only at skip positions (different gaps)
    """
    setup_style()

    phase3 = df[df["phase"] == "phase3"]

    if phase3.empty:
        print("  Warning: No Phase 3 runs found")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(0.5, 0.5, "No Phase 3 runs", ha="center", va="center")
        return fig

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Define order for baselines
    order = [
        "baseline_full_finetune",
        "baseline_lora_all_layers",
        "baseline_lora_skip_positions_gap2",
        "baseline_lora_skip_positions_gap4",
        "baseline_lora_skip_positions_gap15",
    ]

    phase3 = phase3.set_index("name").reindex(order).reset_index()
    phase3 = phase3.dropna(subset=["best_val_loss"])

    # Labels
    labels = [
        "Full Fine-tune",
        "LoRA All Layers",
        "LoRA Skip (gap=2)",
        "LoRA Skip (gap=4)",
        "LoRA Skip (gap=15)",
    ][:len(phase3)]

    # Left: Validation Loss
    ax1 = axes[0]
    colors = ["#d62728", "#ff7f0e", "#1f77b4", "#2ca02c", "#9467bd"][:len(phase3)]
    bars = ax1.bar(range(len(phase3)), phase3["best_val_loss"], color=colors)
    ax1.set_xticks(range(len(phase3)))
    ax1.set_xticklabels(labels, rotation=45, ha="right", fontsize=9)
    ax1.set_ylabel("Validation Loss")
    ax1.set_title("(a) Validation Loss Comparison")

    for bar, val in zip(bars, phase3["best_val_loss"]):
        ax1.text(bar.get_x() + bar.get_width()/2, val + 0.05,
                f"{val:.2f}", ha="center", fontsize=9)

    # Right: WikiText-2
    ax2 = axes[1]
    phase3_wiki = phase3.dropna(subset=["wikitext2_post"])
    if not phase3_wiki.empty:
        bars2 = ax2.bar(range(len(phase3_wiki)), phase3_wiki["wikitext2_post"],
                       color=colors[:len(phase3_wiki)])
        ax2.set_xticks(range(len(phase3_wiki)))
        ax2.set_xticklabels(labels[:len(phase3_wiki)], rotation=45, ha="right", fontsize=9)
        ax2.set_ylabel("WikiText-2 Loss")
        ax2.set_title("(b) WikiText-2 Evaluation")

        for bar, val in zip(bars2, phase3_wiki["wikitext2_post"]):
            ax2.text(bar.get_x() + bar.get_width()/2, val + 0.05,
                    f"{val:.2f}", ha="center", fontsize=9)

    fig.suptitle("Phase 3: Baseline Methods Comparison\n"
                 "(How do skip connectors compare to standard approaches?)", fontsize=13, y=1.02)
    plt.tight_layout()
    return fig


# =============================================================================
# Phase 4: Model Generalization (Llama vs Qwen3)
# =============================================================================

def figure_phase4_connector_comparison(df: pd.DataFrame) -> plt.Figure:
    """
    Figure: Phase 4 Connector Type Comparison on Llama

    Compares LoRA, FFN, and Transformer connectors on Llama-3.2-3B.
    """
    setup_style()

    # Get Phase 4 Llama runs with gap 2 and 15
    llama_runs = df[(df["model"] == "llama") &
                    (df["connector_type"].isin(["lora", "ffn", "transformer"])) &
                    (df["skip_distance"].isin([2, 15]))]

    if llama_runs.empty:
        print("  Warning: No Llama connector runs found")
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.text(0.5, 0.5, "No Llama connector runs", ha="center", va="center")
        return fig

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Grouped bar chart by connector and skip distance
    ax1 = axes[0]

    pivot = llama_runs.pivot_table(
        index="skip_distance",
        columns="connector_type",
        values="best_val_loss",
        aggfunc="first"
    )

    x = np.arange(len(pivot.index))
    width = 0.25

    for i, (ctype, color) in enumerate(CONNECTOR_COLORS.items()):
        if ctype in pivot.columns:
            bars = ax1.bar(x + i*width, pivot[ctype], width,
                          label=CONNECTOR_LABELS[ctype], color=color)
            for bar, val in zip(bars, pivot[ctype]):
                if pd.notna(val):
                    ax1.text(bar.get_x() + bar.get_width()/2, val + 0.02,
                            f"{val:.2f}", ha="center", fontsize=8)

    ax1.set_xlabel("Skip Distance")
    ax1.set_ylabel("Validation Loss")
    ax1.set_title("(a) Llama-3.2-3B: Connector Comparison")
    ax1.set_xticks(x + width)
    ax1.set_xticklabels([f"Gap {int(sd)}" for sd in pivot.index])
    ax1.legend()

    # Right: WikiText-2 comparison
    ax2 = axes[1]

    pivot_wiki = llama_runs.pivot_table(
        index="skip_distance",
        columns="connector_type",
        values="wikitext2_post",
        aggfunc="first"
    )

    for i, (ctype, color) in enumerate(CONNECTOR_COLORS.items()):
        if ctype in pivot_wiki.columns:
            bars = ax2.bar(x + i*width, pivot_wiki[ctype], width,
                          label=CONNECTOR_LABELS[ctype], color=color)
            for bar, val in zip(bars, pivot_wiki[ctype]):
                if pd.notna(val):
                    ax2.text(bar.get_x() + bar.get_width()/2, val + 0.02,
                            f"{val:.2f}", ha="center", fontsize=8)

    ax2.set_xlabel("Skip Distance")
    ax2.set_ylabel("WikiText-2 Loss")
    ax2.set_title("(b) Llama-3.2-3B: WikiText-2 Evaluation")
    ax2.set_xticks(x + width)
    ax2.set_xticklabels([f"Gap {int(sd)}" for sd in pivot_wiki.index])
    ax2.legend()

    fig.suptitle("Phase 4: Skip Connector Comparison on Llama-3.2-3B\n"
                 "(Do findings from Qwen3 generalize?)", fontsize=13, y=1.02)
    plt.tight_layout()
    return fig


def figure_model_comparison(df: pd.DataFrame) -> plt.Figure:
    """
    Figure: Model comparison (Qwen3 vs Llama) for similar configurations.
    """
    setup_style()

    # Compare successful runs across models
    successful = df[df["is_successful"] & df["connector_type"].isin(["lora", "ffn", "transformer"])]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Box plot by model and connector
    ax1 = axes[0]

    plot_data = []
    for _, row in successful.iterrows():
        plot_data.append({
            "Model": MODEL_LABELS.get(row["model"], row["model"]),
            "Connector": CONNECTOR_LABELS.get(row["connector_type"], row["connector_type"]),
            "Val Loss": row["best_val_loss"],
        })

    plot_df = pd.DataFrame(plot_data)

    if not plot_df.empty:
        sns.boxplot(data=plot_df, x="Connector", y="Val Loss", hue="Model",
                   palette=[MODEL_COLORS["qwen3"], MODEL_COLORS["llama"]], ax=ax1)
        ax1.set_title("(a) Validation Loss by Model and Connector")
        ax1.set_ylabel("Validation Loss")

    # Right: Scatter plot of val loss vs WikiText-2
    ax2 = axes[1]

    for model, color in MODEL_COLORS.items():
        model_data = successful[successful["model"] == model]
        for connector in ["lora", "ffn", "transformer"]:
            conn_data = model_data[model_data["connector_type"] == connector]
            marker = {"lora": "o", "ffn": "s", "transformer": "^"}.get(connector, "o")
            ax2.scatter(conn_data["best_val_loss"], conn_data["wikitext2_post"],
                       c=color, marker=marker, s=80, alpha=0.7,
                       label=f"{MODEL_LABELS.get(model, model)} - {CONNECTOR_LABELS.get(connector, connector)}")

    ax2.set_xlabel("Validation Loss (SFT)")
    ax2.set_ylabel("WikiText-2 Loss")
    ax2.set_title("(b) SFT Loss vs WikiText-2 Evaluation")
    ax2.legend(fontsize=8, loc="best")

    fig.suptitle("Cross-Model Comparison: Qwen3-4B vs Llama-3.2-3B", fontsize=13, y=1.02)
    plt.tight_layout()
    return fig


# =============================================================================
# Phase 5: Ablation Studies
# =============================================================================

def figure_lora_rank_ablation(df: pd.DataFrame) -> plt.Figure:
    """
    Figure: LoRA Rank Ablation

    Shows how different LoRA ranks affect performance.
    """
    setup_style()

    # Get LoRA runs with rank info from config
    lora_runs = df[df["connector_type"] == "lora"].copy()

    # Extract rank from run name or config
    def extract_rank(row):
        name = row["name"]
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
        # Default rank from earlier experiments
        return 4

    lora_runs["rank"] = lora_runs.apply(extract_rank, axis=1)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: By model
    ax1 = axes[0]

    for model, color in MODEL_COLORS.items():
        model_data = lora_runs[(lora_runs["model"] == model) & (lora_runs["is_successful"])]
        if not model_data.empty:
            model_data = model_data.sort_values("rank")
            ax1.plot(model_data["rank"], model_data["best_val_loss"],
                    "o-", color=color, label=MODEL_LABELS.get(model, model),
                    markersize=8, linewidth=2)

            for _, row in model_data.iterrows():
                ax1.annotate(f"{row['best_val_loss']:.2f}",
                           (row["rank"], row["best_val_loss"]),
                           textcoords="offset points", xytext=(5, 5), fontsize=8)

    ax1.set_xlabel("LoRA Rank")
    ax1.set_ylabel("Validation Loss")
    ax1.set_title("(a) Validation Loss vs LoRA Rank")
    ax1.set_xscale("log", base=2)
    ax1.set_xticks([2, 4, 8, 16, 32])
    ax1.set_xticklabels([2, 4, 8, 16, 32])
    ax1.legend()

    # Right: WikiText-2
    ax2 = axes[1]

    for model, color in MODEL_COLORS.items():
        model_data = lora_runs[(lora_runs["model"] == model) &
                              (lora_runs["is_successful"]) &
                              (lora_runs["wikitext2_post"].notna())]
        if not model_data.empty:
            model_data = model_data.sort_values("rank")
            ax2.plot(model_data["rank"], model_data["wikitext2_post"],
                    "o-", color=color, label=MODEL_LABELS.get(model, model),
                    markersize=8, linewidth=2)

    ax2.set_xlabel("LoRA Rank")
    ax2.set_ylabel("WikiText-2 Loss")
    ax2.set_title("(b) WikiText-2 vs LoRA Rank")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks([2, 4, 8, 16, 32])
    ax2.set_xticklabels([2, 4, 8, 16, 32])
    ax2.legend()

    fig.suptitle("Ablation: LoRA Rank Impact on Skip Connectors", fontsize=13, y=1.02)
    plt.tight_layout()
    return fig


def figure_transformer_heads_ablation(df: pd.DataFrame) -> plt.Figure:
    """
    Figure: Transformer Head Count Ablation
    """
    setup_style()

    trans_runs = df[df["connector_type"] == "transformer"].copy()

    # Extract head count from name
    def extract_heads(row):
        name = row["name"]
        if "4h" in name:
            return 4
        elif "8h" in name:
            return 8
        elif "16h" in name:
            return 16
        return 8  # Default

    trans_runs["heads"] = trans_runs.apply(extract_heads, axis=1)
    trans_runs = trans_runs[trans_runs["is_successful"]]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    ax1 = axes[0]
    for model, color in MODEL_COLORS.items():
        model_data = trans_runs[trans_runs["model"] == model].sort_values("heads")
        if not model_data.empty:
            ax1.plot(model_data["heads"], model_data["best_val_loss"],
                    "o-", color=color, label=MODEL_LABELS.get(model, model),
                    markersize=8, linewidth=2)

    ax1.set_xlabel("Number of Attention Heads")
    ax1.set_ylabel("Validation Loss")
    ax1.set_title("(a) Validation Loss vs Head Count")
    ax1.legend()

    ax2 = axes[1]
    for model, color in MODEL_COLORS.items():
        model_data = trans_runs[(trans_runs["model"] == model) &
                               (trans_runs["wikitext2_post"].notna())].sort_values("heads")
        if not model_data.empty:
            ax2.plot(model_data["heads"], model_data["wikitext2_post"],
                    "o-", color=color, label=MODEL_LABELS.get(model, model),
                    markersize=8, linewidth=2)

    ax2.set_xlabel("Number of Attention Heads")
    ax2.set_ylabel("WikiText-2 Loss")
    ax2.set_title("(b) WikiText-2 vs Head Count")
    ax2.legend()

    fig.suptitle("Ablation: Transformer Connector Head Count", fontsize=13, y=1.02)
    plt.tight_layout()
    return fig


# =============================================================================
# Summary Figures
# =============================================================================

def figure_overall_comparison(df: pd.DataFrame) -> plt.Figure:
    """
    Figure: Overall comparison of all successful runs.
    """
    setup_style()

    successful = df[df["is_successful"]].sort_values("best_val_loss")

    fig, ax = plt.subplots(figsize=(14, 8))

    # Color by connector type
    colors = [CONNECTOR_COLORS.get(c, "#7f7f7f") for c in successful["connector_type"]]

    # Add model indicator with hatching
    bars = ax.barh(range(len(successful)), successful["best_val_loss"], color=colors)

    # Add hatching for Llama models
    for i, (bar, model) in enumerate(zip(bars, successful["model"])):
        if model == "llama":
            bar.set_hatch("//")

    ax.set_yticks(range(len(successful)))
    ax.set_yticklabels(successful["name"], fontsize=8)
    ax.set_xlabel("Validation Loss")
    ax.set_title("All Successful Experiments (Sorted by Validation Loss)")
    ax.invert_yaxis()

    # Legend
    legend_elements = [
        mpatches.Patch(color=CONNECTOR_COLORS["lora"], label="LoRA"),
        mpatches.Patch(color=CONNECTOR_COLORS["ffn"], label="GLU-FFN"),
        mpatches.Patch(color=CONNECTOR_COLORS["transformer"], label="Transformer"),
        mpatches.Patch(color=CONNECTOR_COLORS["unknown"], label="Baseline"),
        mpatches.Patch(facecolor="white", edgecolor="black", hatch="//", label="Llama-3.2-3B"),
        mpatches.Patch(facecolor="white", edgecolor="black", label="Qwen3-4B"),
    ]
    ax.legend(handles=legend_elements, loc="lower right")

    plt.tight_layout()
    return fig


def figure_best_runs_summary(df: pd.DataFrame) -> plt.Figure:
    """
    Figure: Summary of best runs per category.
    """
    setup_style()

    successful = df[df["is_successful"]]

    # Find best run per category
    categories = {
        "Best Overall": successful.loc[successful["best_val_loss"].idxmin()],
        "Best LoRA": successful[successful["connector_type"] == "lora"].nsmallest(1, "best_val_loss").iloc[0] if len(successful[successful["connector_type"] == "lora"]) > 0 else None,
        "Best FFN": successful[successful["connector_type"] == "ffn"].nsmallest(1, "best_val_loss").iloc[0] if len(successful[successful["connector_type"] == "ffn"]) > 0 else None,
        "Best Transformer": successful[successful["connector_type"] == "transformer"].nsmallest(1, "best_val_loss").iloc[0] if len(successful[successful["connector_type"] == "transformer"]) > 0 else None,
        "Best Qwen3": successful[successful["model"] == "qwen3"].nsmallest(1, "best_val_loss").iloc[0] if len(successful[successful["model"] == "qwen3"]) > 0 else None,
        "Best Llama": successful[successful["model"] == "llama"].nsmallest(1, "best_val_loss").iloc[0] if len(successful[successful["model"] == "llama"]) > 0 else None,
    }

    # Remove None entries
    categories = {k: v for k, v in categories.items() if v is not None}

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: Val Loss
    ax1 = axes[0]
    names = list(categories.keys())
    val_losses = [categories[k]["best_val_loss"] for k in names]
    run_names = [categories[k]["name"] for k in names]

    colors = []
    for k in names:
        row = categories[k]
        colors.append(CONNECTOR_COLORS.get(row["connector_type"], "#7f7f7f"))

    bars = ax1.barh(range(len(names)), val_losses, color=colors)
    ax1.set_yticks(range(len(names)))
    ax1.set_yticklabels([f"{n}\n({rn})" for n, rn in zip(names, run_names)], fontsize=9)
    ax1.set_xlabel("Validation Loss")
    ax1.set_title("(a) Best Validation Loss per Category")
    ax1.invert_yaxis()

    for bar, val in zip(bars, val_losses):
        ax1.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                f"{val:.3f}", va="center", fontsize=9)

    # Right: WikiText-2
    ax2 = axes[1]
    wiki_losses = [categories[k].get("wikitext2_post", np.nan) for k in names]

    bars2 = ax2.barh(range(len(names)), wiki_losses, color=colors)
    ax2.set_yticks(range(len(names)))
    ax2.set_yticklabels([f"{n}\n({rn})" for n, rn in zip(names, run_names)], fontsize=9)
    ax2.set_xlabel("WikiText-2 Loss")
    ax2.set_title("(b) WikiText-2 Evaluation")
    ax2.invert_yaxis()

    for bar, val in zip(bars2, wiki_losses):
        if pd.notna(val):
            ax2.text(val + 0.01, bar.get_y() + bar.get_height()/2,
                    f"{val:.2f}", va="center", fontsize=9)

    fig.suptitle("Summary: Best Performing Configurations", fontsize=13, y=1.02)
    plt.tight_layout()
    return fig


# =============================================================================
# Main Entry Point
# =============================================================================

def generate_all_figures(df: pd.DataFrame, output_dir: Path = FIGURES_DIR) -> None:
    """Generate all analysis figures."""
    print("=" * 60)
    print("Generating Analysis Figures")
    print("=" * 60)

    output_dir.mkdir(parents=True, exist_ok=True)

    figures = [
        ("fig01_phase2_embedding_privacy", figure_phase2_embedding_privacy),
        ("fig02_phase3_baselines", figure_phase3_baselines),
        ("fig03_phase4_connector_comparison", figure_phase4_connector_comparison),
        ("fig04_model_comparison", figure_model_comparison),
        ("fig05_lora_rank_ablation", figure_lora_rank_ablation),
        ("fig06_transformer_heads_ablation", figure_transformer_heads_ablation),
        ("fig07_overall_comparison", figure_overall_comparison),
        ("fig08_best_runs_summary", figure_best_runs_summary),
    ]

    for name, func in figures:
        print(f"\nGenerating {name}...")
        try:
            fig = func(df)
            save_figure(fig, name, output_dir)
            plt.close(fig)
        except Exception as e:
            print(f"  ERROR: {e}")

    print("\n" + "=" * 60)
    print(f"Figures saved to: {output_dir}")
    print("=" * 60)


if __name__ == "__main__":
    from analysis.data_loader import load_experiment_data

    df, runs = load_experiment_data()
    generate_all_figures(df)
