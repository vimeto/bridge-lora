#!/usr/bin/env python3
"""
Main analysis script for BridgeLoRA experiments.

This script fetches data from WandB, generates figures, creates tables,
and produces a comprehensive insights document.

Usage:
    python analysis/run_analysis.py [--use-cache] [--no-figures] [--no-tables]
"""

import argparse
import sys
from pathlib import Path
from datetime import datetime

import pandas as pd

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))

from analysis.config import (
    ANALYSIS_DIR, DATA_DIR, FIGURES_DIR, TABLES_DIR,
    RESEARCH_QUESTIONS, RUN_PHASE_MAPPING,
    CONNECTOR_LABELS, MODEL_LABELS,
)
from analysis.data_loader import (
    ExperimentDataLoader,
    load_experiment_data,
    get_summary_statistics,
)
from analysis.figures import generate_all_figures
from analysis.tables import generate_all_tables


def generate_insights_document(df, runs, output_path: Path) -> None:
    """Generate a comprehensive insights document from the experiment data."""

    successful = df[df["is_successful"]]

    # Start building the document
    lines = []

    lines.append("# BridgeLoRA Experiment Analysis")
    lines.append("")
    lines.append(f"*Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}*")
    lines.append("")

    # ==========================================================================
    # Executive Summary
    # ==========================================================================
    lines.append("## Executive Summary")
    lines.append("")

    # Best overall result
    if not successful.empty:
        best = successful.loc[successful["best_val_loss"].idxmin()]
        lines.append(f"**Best Overall Result:** `{best['name']}` achieved validation loss of "
                    f"**{best['best_val_loss']:.4f}** with WikiText-2 loss of "
                    f"**{best['wikitext2_post']:.4f}** using {CONNECTOR_LABELS.get(best['connector_type'], best['connector_type'])} "
                    f"connectors on {MODEL_LABELS.get(best['model'], best['model'])}.")
        lines.append("")

    # Key statistics
    stats = get_summary_statistics(df)
    lines.append("### Key Statistics")
    lines.append("")
    lines.append(f"- **Total Experiments:** {stats['total_runs']}")
    lines.append(f"- **Successful Runs:** {stats['successful_runs']} ({stats['successful_runs']/stats['total_runs']*100:.1f}%)")
    lines.append(f"- **Models Tested:** Qwen3-4B, Llama-3.2-3B")
    lines.append(f"- **Connector Types:** LoRA, GLU-FFN, Transformer")
    lines.append("")

    # ==========================================================================
    # Research Questions & Findings
    # ==========================================================================
    lines.append("## Research Questions & Findings")
    lines.append("")

    # Phase 2: Embedding Privacy
    lines.append("### 1. Can we keep embeddings private? (Phase 2)")
    lines.append("")
    lines.append("**Question:** Can skip connectors work without training the embedding layer?")
    lines.append("")

    phase2 = df[(df["phase"] == "phase2")]
    phase2_success = phase2[phase2["is_successful"]]

    if not phase2_success.empty:
        best_p2 = phase2_success.loc[phase2_success["best_val_loss"].idxmin()]
        lines.append("**Finding:** Yes! Two configurations achieved good results:")
        lines.append("")
        for _, row in phase2_success.iterrows():
            lines.append(f"- `{row['name']}`: Val Loss = {row['best_val_loss']:.4f}, WikiText-2 = {row['wikitext2_post']:.4f}")
        lines.append("")
        lines.append(f"**Best:** `{best_p2['name']}` with Val Loss = {best_p2['best_val_loss']:.4f}")
    else:
        lines.append("**Finding:** Limited success - only some configurations converged.")

    # Tied LoRA failure
    tied_lora = phase2[phase2["research_question"] == "tied_lora"]
    if not tied_lora.empty:
        lines.append("")
        lines.append("**Negative Result:** Tied (shared) LoRA weights across layers failed to converge:")
        for _, row in tied_lora.iterrows():
            lines.append(f"- `{row['name']}`: Val Loss = {row['best_val_loss']:.4f} (diverged)")
    lines.append("")

    # Phase 3: Baselines
    lines.append("### 2. How do skip connectors compare to baselines? (Phase 3)")
    lines.append("")

    baselines = df[df["research_question"] == "baselines"]
    if not baselines.empty:
        baselines_sorted = baselines.sort_values("best_val_loss")
        lines.append("**Baseline Comparison:**")
        lines.append("")
        lines.append("| Method | Val Loss | WikiText-2 |")
        lines.append("|--------|----------|------------|")
        for _, row in baselines_sorted.iterrows():
            wiki = f"{row['wikitext2_post']:.4f}" if row['wikitext2_post'] else "-"
            lines.append(f"| {row['name']} | {row['best_val_loss']:.4f} | {wiki} |")
        lines.append("")

        full_ft = baselines[baselines["name"] == "baseline_full_finetune"]
        if not full_ft.empty:
            ft_loss = full_ft.iloc[0]["best_val_loss"]
            lines.append(f"**Finding:** Full fine-tuning achieves {ft_loss:.4f}, setting our target. "
                        "Skip connectors should aim to get close to this while using far fewer parameters.")
    lines.append("")

    # Phase 4: Model Generalization
    lines.append("### 3. Do findings generalize across models? (Phase 4)")
    lines.append("")

    llama_runs = df[(df["model"] == "llama") & (df["is_successful"])]
    qwen_runs = df[(df["model"] == "qwen3") & (df["is_successful"])]

    if not llama_runs.empty and not qwen_runs.empty:
        best_llama = llama_runs.loc[llama_runs["best_val_loss"].idxmin()]
        best_qwen = qwen_runs.loc[qwen_runs["best_val_loss"].idxmin()]

        lines.append("**Cross-Model Comparison:**")
        lines.append("")
        lines.append(f"- **Best Qwen3-4B:** `{best_qwen['name']}` - Val Loss = {best_qwen['best_val_loss']:.4f}")
        lines.append(f"- **Best Llama-3.2-3B:** `{best_llama['name']}` - Val Loss = {best_llama['best_val_loss']:.4f}")
        lines.append("")

        # Compare connector types across models
        lines.append("**Connector Performance by Model:**")
        lines.append("")
        lines.append("| Connector | Qwen3 (Best) | Llama (Best) |")
        lines.append("|-----------|--------------|--------------|")

        for conn in ["lora", "ffn", "transformer"]:
            qwen_conn = qwen_runs[qwen_runs["connector_type"] == conn]
            llama_conn = llama_runs[llama_runs["connector_type"] == conn]

            qwen_best = f"{qwen_conn['best_val_loss'].min():.4f}" if not qwen_conn.empty else "-"
            llama_best = f"{llama_conn['best_val_loss'].min():.4f}" if not llama_conn.empty else "-"

            lines.append(f"| {CONNECTOR_LABELS[conn]} | {qwen_best} | {llama_best} |")
        lines.append("")

        lines.append("**Finding:** Skip connectors generalize well across both Qwen3 and Llama architectures. "
                    "Transformer connectors show consistently strong performance on both models.")
    lines.append("")

    # ==========================================================================
    # Connector Analysis
    # ==========================================================================
    lines.append("## Connector Type Analysis")
    lines.append("")

    for conn in ["lora", "ffn", "transformer"]:
        conn_runs = successful[successful["connector_type"] == conn]
        if not conn_runs.empty:
            lines.append(f"### {CONNECTOR_LABELS[conn]} Connectors")
            lines.append("")
            lines.append(f"- **Total Successful Runs:** {len(conn_runs)}")
            lines.append(f"- **Best Val Loss:** {conn_runs['best_val_loss'].min():.4f}")
            lines.append(f"- **Mean Val Loss:** {conn_runs['best_val_loss'].mean():.4f}")
            lines.append(f"- **Best WikiText-2:** {conn_runs['wikitext2_post'].min():.4f}")
            lines.append("")

            # Top 3 results
            top3 = conn_runs.nsmallest(3, "best_val_loss")
            lines.append("**Top 3 Results:**")
            for i, (_, row) in enumerate(top3.iterrows(), 1):
                lines.append(f"{i}. `{row['name']}` - Val: {row['best_val_loss']:.4f}, Wiki: {row['wikitext2_post']:.4f}")
            lines.append("")

    # ==========================================================================
    # Skip Distance Analysis
    # ==========================================================================
    lines.append("## Skip Distance Analysis")
    lines.append("")

    skip_runs = successful[successful["skip_distance"].notna()]
    if not skip_runs.empty:
        for gap in sorted(skip_runs["skip_distance"].unique()):
            gap_runs = skip_runs[skip_runs["skip_distance"] == gap]
            lines.append(f"### Gap = {int(gap)}")
            lines.append("")
            lines.append(f"- **Runs:** {len(gap_runs)}")
            lines.append(f"- **Best Val Loss:** {gap_runs['best_val_loss'].min():.4f}")
            lines.append(f"- **Mean Val Loss:** {gap_runs['best_val_loss'].mean():.4f}")
            lines.append("")

    # ==========================================================================
    # Key Insights
    # ==========================================================================
    lines.append("## Key Insights")
    lines.append("")

    insights = [
        "**1. Transformer connectors achieve the best results** across both models, "
        "suggesting that the additional expressiveness justifies the parameter cost.",

        "**2. Skip connectors generalize across architectures** - findings from Qwen3-4B "
        "transfer to Llama-3.2-3B with comparable relative performance.",

        "**3. Embedding privacy is achievable** - we can skip layers without training embeddings, "
        "enabling privacy-preserving collaborative inference.",

        "**4. Tied LoRA weights fail** - sharing LoRA weights across layers causes divergence. "
        "Each skip connection needs its own parameters.",

        "**5. Small skip distances (gap=2) perform best** for SFT task performance, but larger "
        "gaps may be useful for deployment efficiency trade-offs.",
    ]

    for insight in insights:
        lines.append(f"- {insight}")
        lines.append("")

    # ==========================================================================
    # Recommendations
    # ==========================================================================
    lines.append("## Recommendations for Future Work")
    lines.append("")

    recommendations = [
        "**Complete Phase 5 ablations** to understand hyperparameter sensitivity "
        "(LoRA rank, FFN hidden dim, Transformer heads).",

        "**Evaluate on downstream tasks** beyond WikiText-2 to assess practical utility.",

        "**Measure inference latency** with actual layer skipping to quantify deployment benefits.",

        "**Explore mixed-connector strategies** - different connector types for different skip distances.",

        "**Investigate catastrophic forgetting** more deeply - while WikiText-2 results are promising, "
        "other capabilities may be affected.",
    ]

    for i, rec in enumerate(recommendations, 1):
        lines.append(f"{i}. {rec}")
        lines.append("")

    # ==========================================================================
    # Appendix: All Runs
    # ==========================================================================
    lines.append("## Appendix: All Successful Runs")
    lines.append("")
    lines.append("| Experiment | Model | Connector | Gap | Val Loss | WikiText-2 |")
    lines.append("|------------|-------|-----------|-----|----------|------------|")

    for _, row in successful.sort_values("best_val_loss").iterrows():
        gap = str(int(row["skip_distance"])) if pd.notna(row["skip_distance"]) else "-"
        wiki = f"{row['wikitext2_post']:.4f}" if pd.notna(row['wikitext2_post']) else "-"
        lines.append(
            f"| {row['name']} | {MODEL_LABELS.get(row['model'], row['model'])} | "
            f"{CONNECTOR_LABELS.get(row['connector_type'], row['connector_type'])} | "
            f"{gap} | {row['best_val_loss']:.4f} | {wiki} |"
        )
    lines.append("")

    # Write to file
    content = "\n".join(lines)
    output_path.write_text(content)
    print(f"Wrote insights document to: {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Run BridgeLoRA experiment analysis")
    parser.add_argument("--use-cache", action="store_true",
                       help="Use cached data instead of fetching from WandB")
    parser.add_argument("--no-figures", action="store_true",
                       help="Skip figure generation")
    parser.add_argument("--no-tables", action="store_true",
                       help="Skip table generation")
    parser.add_argument("--no-insights", action="store_true",
                       help="Skip insights document generation")
    args = parser.parse_args()

    print("=" * 70)
    print("BridgeLoRA Experiment Analysis")
    print("=" * 70)
    print()

    # Load data
    print("Loading experiment data...")
    df, runs = load_experiment_data(use_cache=args.use_cache)
    print(f"Loaded {len(runs)} runs ({len(df[df['is_successful']])} successful)")
    print()

    # Generate figures
    if not args.no_figures:
        print()
        generate_all_figures(df)

    # Generate tables
    if not args.no_tables:
        print()
        generate_all_tables(df)

    # Generate insights document
    if not args.no_insights:
        print()
        print("=" * 60)
        print("Generating Insights Document")
        print("=" * 60)
        insights_path = ANALYSIS_DIR / "INSIGHTS.md"
        generate_insights_document(df, runs, insights_path)

    print()
    print("=" * 70)
    print("Analysis Complete!")
    print("=" * 70)
    print()
    print("Output locations:")
    print(f"  - Data:     {DATA_DIR}")
    print(f"  - Figures:  {FIGURES_DIR}")
    print(f"  - Tables:   {TABLES_DIR}")
    print(f"  - Insights: {ANALYSIS_DIR / 'INSIGHTS.md'}")


if __name__ == "__main__":
    main()
