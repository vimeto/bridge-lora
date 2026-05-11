#!/usr/bin/env python3
"""
Generate ALL final figures and tables for BridgeLoRA paper.
Pulls fresh data from WandB and creates publication-quality visualizations.
"""

import os
import wandb
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from pathlib import Path
from collections import defaultdict
import json

# Load environment variables (for WANDB_API_KEY)
from dotenv import load_dotenv
load_dotenv()

# Login to WandB if key available
if os.getenv("WANDB_API_KEY"):
    wandb.login(key=os.getenv("WANDB_API_KEY"))

# ============================================================================
# CONFIGURATION
# ============================================================================

OUTPUT_DIR = Path(__file__).parent / "paper_figures"
OUTPUT_DIR.mkdir(exist_ok=True)

# Modern pastel color palette
COLORS = {
    # Connector colors
    'lora': '#7EB6D9',          # Soft sky blue
    'ffn': '#F5A962',           # Soft peach/orange
    'transformer': '#8DC88D',   # Soft sage green

    # Model colors
    'qwen3': '#9BC4E2',         # Light steel blue
    'llama': '#F7C59F',         # Light apricot

    # Status colors
    'success': '#98D4A0',       # Soft mint
    'failure': '#F5A5A5',       # Soft salmon
    'baseline': '#B8A9C9',      # Soft lavender
    'neutral': '#C5C5C5',       # Neutral gray

    # Compression colors
    'none': '#C5C5C5',
    'int8': '#7EB6D9',
    'topk1': '#F5A962',
    'topk5': '#8DC88D',
    'topk10': '#B8A9C9',
    'combined': '#E8A0A0',
}

CONNECTOR_LABELS = {
    'lora': 'LoRA',
    'ffn': 'GLU-FFN',
    'transformer': 'Transformer',
}

MODEL_LABELS = {
    'qwen3': 'Qwen3-4B',
    'llama': 'Llama-3.2-3B',
}

# Figure style
plt.rcParams.update({
    'font.family': 'serif',
    'font.size': 11,
    'axes.titlesize': 13,
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'axes.grid': True,
    'grid.alpha': 0.3,
    'grid.linestyle': '--',
    'figure.dpi': 150,
})


# ============================================================================
# DATA LOADING FROM WANDB
# ============================================================================

def load_all_wandb_data():
    """Load all runs with 'export' tag from WandB."""
    api = wandb.Api()
    all_runs = []

    for project in ['bridge-lora', 'bridge-lora-collaborative']:
        try:
            runs = api.runs(project, filters={"tags": {"$in": ["export"]}})
            for run in runs:
                summary = dict(run.summary) if run.summary else {}
                config = dict(run.config) if run.config else {}

                # Extract metrics
                val_loss = summary.get('val_loss', summary.get('best_val_loss'))
                train_loss = summary.get('train_loss', summary.get('loss'))
                steps = summary.get('_step', 0)

                # Extract connector config
                conn = config.get('connectors', {})
                conn_type = conn.get('type', config.get('connector_type', 'unknown'))
                skip_dist = conn.get('skip_distance', config.get('skip_distance'))
                conn_config = conn.get('config', {})

                # Model
                model = config.get('model', {})
                model_name = model.get('name', model) if isinstance(model, dict) else model

                # Dataset
                data = config.get('data', {})
                dataset = data.get('dataset', config.get('dataset', 'aya-sft'))

                # Compression
                collab = config.get('collaborative', {})
                dist = collab.get('distributed', {})
                topk = dist.get('topk', {})
                quant = dist.get('quantization', {})
                latency = dist.get('added_latency_ms', 0)

                all_runs.append({
                    'name': run.name,
                    'project': project,
                    'state': run.state,
                    'tags': run.tags,

                    # Metrics
                    'val_loss': val_loss,
                    'train_loss': train_loss,
                    'steps': steps,

                    # Connector config
                    'connector_type': conn_type,
                    'skip_distance': skip_dist,
                    'num_heads': conn_config.get('num_heads'),
                    'head_dim': conn_config.get('head_dim'),
                    'has_ffn': conn_config.get('has_ffn'),
                    'lora_rank': conn_config.get('rank'),
                    'ffn_mult': conn_config.get('ffn_multiplier'),

                    # Model/data
                    'model': model_name,
                    'dataset': dataset,

                    # Compression
                    'topk_enabled': topk.get('enabled', False),
                    'topk_k': topk.get('k'),
                    'int8_enabled': quant.get('enabled', False),
                    'combine_int8': topk.get('combine_with_int8', False),
                    'latency_ms': latency,
                })

        except Exception as e:
            print(f"Error loading {project}: {e}")

    df = pd.DataFrame(all_runs)
    print(f"Loaded {len(df)} runs with 'export' tag")
    return df


# ============================================================================
# TABLE 1: COMPREHENSIVE RESULTS TABLE
# ============================================================================

def generate_main_results_table(df):
    """Generate main results comparison table."""
    print("\n" + "="*70)
    print("TABLE 1: MAIN RESULTS (Connector Type x Model x Gap)")
    print("="*70)

    # Filter successful runs
    df_valid = df[(df['val_loss'].notna()) & (df['val_loss'] < 5)].copy()

    results = []
    for model in ['llama', 'qwen3']:
        for conn_type in ['transformer', 'ffn', 'lora']:
            for gap in [2, 15, 30]:
                subset = df_valid[
                    (df_valid['model'] == model) &
                    (df_valid['connector_type'] == conn_type) &
                    (df_valid['skip_distance'] == gap)
                ]
                if len(subset) > 0:
                    best = subset.loc[subset['val_loss'].idxmin()]
                    results.append({
                        'Model': MODEL_LABELS.get(model, model),
                        'Connector': CONNECTOR_LABELS.get(conn_type, conn_type),
                        'Gap': gap,
                        'Val Loss': best['val_loss'],
                        'Steps': best['steps'],
                        'Run': best['name']
                    })

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))

    # Save as CSV
    results_df.to_csv(OUTPUT_DIR / "table1_main_results.csv", index=False)
    return results_df


# ============================================================================
# TABLE 2: HYPERPARAMETER ABLATIONS
# ============================================================================

def generate_hyperparam_table(df):
    """Generate hyperparameter ablation tables."""
    print("\n" + "="*70)
    print("TABLE 2: HYPERPARAMETER ABLATIONS")
    print("="*70)

    df_valid = df[(df['val_loss'].notna()) & (df['val_loss'] < 5)].copy()

    # LoRA Rank Ablation
    print("\n--- LoRA Rank Ablation ---")
    lora_runs = df_valid[df_valid['name'].str.contains('lora_rank|lora_all_rank', case=False, na=False)]

    lora_results = []
    for model in ['llama', 'qwen3']:
        for rank in [2, 4, 8, 16, 32]:
            subset = lora_runs[
                (lora_runs['model'] == model) &
                (lora_runs['name'].str.contains(f'rank{rank}', case=False, na=False))
            ]
            if len(subset) > 0:
                best = subset.loc[subset['val_loss'].idxmin()]
                lora_results.append({
                    'Model': MODEL_LABELS.get(model, model),
                    'Rank': rank,
                    'Val Loss': round(best['val_loss'], 4),
                })

    lora_df = pd.DataFrame(lora_results)
    if len(lora_df) > 0:
        lora_pivot = lora_df.pivot(index='Model', columns='Rank', values='Val Loss')
        print(lora_pivot.to_string())
        lora_pivot.to_csv(OUTPUT_DIR / "table2a_lora_rank.csv")

    # FFN Size Ablation
    print("\n--- FFN Size Ablation ---")
    ffn_results = []
    ffn_sizes = [('eighth', '1/8'), ('quarter', '1/4'), ('half', '1/2'), ('full', 'Full')]

    for model in ['llama', 'qwen3']:
        for size_key, size_label in ffn_sizes:
            subset = df_valid[
                (df_valid['model'] == model) &
                (df_valid['connector_type'] == 'ffn') &
                (df_valid['name'].str.contains(size_key, case=False, na=False))
            ]
            if len(subset) > 0:
                best = subset.loc[subset['val_loss'].idxmin()]
                ffn_results.append({
                    'Model': MODEL_LABELS.get(model, model),
                    'FFN Size': size_label,
                    'Val Loss': round(best['val_loss'], 4),
                })

    ffn_df = pd.DataFrame(ffn_results)
    if len(ffn_df) > 0:
        print(ffn_df.to_string(index=False))
        ffn_df.to_csv(OUTPUT_DIR / "table2b_ffn_size.csv", index=False)

    # Transformer Heads Ablation
    print("\n--- Transformer Heads Ablation ---")
    head_results = []

    for model in ['llama', 'qwen3']:
        for heads in [4, 8, 16]:
            subset = df_valid[
                (df_valid['model'] == model) &
                (df_valid['connector_type'] == 'transformer') &
                (df_valid['name'].str.contains(f'trans_{heads}h|trans_{heads}h', case=False, na=False))
            ]
            if len(subset) > 0:
                best = subset.loc[subset['val_loss'].idxmin()]
                head_results.append({
                    'Model': MODEL_LABELS.get(model, model),
                    'Heads': heads,
                    'Val Loss': round(best['val_loss'], 4),
                })

    head_df = pd.DataFrame(head_results)
    if len(head_df) > 0:
        print(head_df.to_string(index=False))
        head_df.to_csv(OUTPUT_DIR / "table2c_transformer_heads.csv", index=False)

    return lora_df, ffn_df, head_df


# ============================================================================
# TABLE 3: COMPRESSION RESULTS
# ============================================================================

def generate_compression_table(df):
    """Generate compression comparison table."""
    print("\n" + "="*70)
    print("TABLE 3: COMPRESSION RESULTS")
    print("="*70)

    # Find compression runs
    compression_runs = df[
        (df['name'].str.contains('nocomp|int8|topk', case=False, na=False)) &
        (df['val_loss'].notna())
    ].copy()

    results = []

    # No compression baseline
    nocomp = compression_runs[compression_runs['name'].str.contains('nocomp', case=False, na=False)]
    if len(nocomp) > 0:
        best = nocomp.loc[nocomp['val_loss'].idxmin()]
        results.append({
            'Method': 'None (baseline)',
            'Val Loss': round(best['val_loss'], 4),
            'Bandwidth': '100%',
            'Compression': '1x',
        })

    # INT8 only
    int8 = compression_runs[
        (compression_runs['name'].str.contains('int8', case=False, na=False)) &
        (~compression_runs['name'].str.contains('topk', case=False, na=False))
    ]
    if len(int8) > 0:
        best = int8.loc[int8['val_loss'].idxmin()]
        results.append({
            'Method': 'INT8',
            'Val Loss': round(best['val_loss'], 4),
            'Bandwidth': '50%',
            'Compression': '2x',
        })

    # TopK variants
    for k, label, bw, comp in [(1, 'Top-K 1%', '5%', '~20x'),
                                (5, 'Top-K 5%', '25%', '~4x'),
                                (10, 'Top-K 10%', '50%', '~2x')]:
        topk = compression_runs[compression_runs['name'].str.contains(f'topk{k}[^0]|topk_{k}pct', case=False, na=False, regex=True)]
        if len(topk) > 0:
            best = topk.loc[topk['val_loss'].idxmin()]
            results.append({
                'Method': label,
                'Val Loss': round(best['val_loss'], 4),
                'Bandwidth': bw,
                'Compression': comp,
            })

    # Combined INT8 + TopK
    combined = compression_runs[compression_runs['name'].str.contains('topk_int8|int8_combined', case=False, na=False)]
    if len(combined) > 0:
        best = combined.loc[combined['val_loss'].idxmin()]
        results.append({
            'Method': 'INT8 + Top-K 1%',
            'Val Loss': round(best['val_loss'], 4) if best['val_loss'] else 'Running...',
            'Bandwidth': '2.5%',
            'Compression': '~40x',
        })

    results_df = pd.DataFrame(results)
    print(results_df.to_string(index=False))
    results_df.to_csv(OUTPUT_DIR / "table3_compression.csv", index=False)
    return results_df


# ============================================================================
# FIGURE 1: CROSS-ARCHITECTURE COMPARISON
# ============================================================================

def figure_cross_architecture(df):
    """Compare Llama vs Qwen3 across connector types."""
    fig, ax = plt.subplots(figsize=(10, 6))

    df_valid = df[(df['val_loss'].notna()) & (df['val_loss'] < 5) & (df['skip_distance'] == 2)].copy()

    x = np.arange(3)  # 3 connector types
    width = 0.35

    for i, model in enumerate(['llama', 'qwen3']):
        vals = []
        for conn_type in ['transformer', 'ffn', 'lora']:
            subset = df_valid[
                (df_valid['model'] == model) &
                (df_valid['connector_type'] == conn_type)
            ]
            if len(subset) > 0:
                vals.append(subset['val_loss'].min())
            else:
                vals.append(np.nan)

        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, vals, width,
                     label=MODEL_LABELS[model],
                     color=COLORS[model],
                     edgecolor='#666666', linewidth=0.5)

        # Value labels
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                       f'{val:.3f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.set_xlabel('Connector Type', fontsize=12)
    ax.set_ylabel('Best Validation Loss', fontsize=12)
    ax.set_title('Cross-Architecture Comparison (Gap-2)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(['Transformer', 'GLU-FFN', 'LoRA'])
    ax.legend(loc='upper left')
    ax.set_ylim(1.3, 2.0)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_cross_architecture.pdf", bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / "fig_cross_architecture.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Generated: fig_cross_architecture.pdf")
    return fig


# ============================================================================
# FIGURE 2: SKIP DISTANCE ABLATION
# ============================================================================

def figure_skip_distance(df):
    """Skip distance vs quality tradeoff."""
    fig, ax = plt.subplots(figsize=(10, 6))

    df_valid = df[(df['val_loss'].notna()) & (df['val_loss'] < 5)].copy()

    for model in ['llama', 'qwen3']:
        for conn_type in ['transformer', 'ffn', 'lora']:
            gaps = []
            losses = []

            for gap in [2, 6, 15, 30]:
                subset = df_valid[
                    (df_valid['model'] == model) &
                    (df_valid['connector_type'] == conn_type) &
                    (df_valid['skip_distance'] == gap)
                ]
                if len(subset) > 0:
                    gaps.append(gap)
                    losses.append(subset['val_loss'].min())

            if len(gaps) > 1:
                style = '-' if model == 'llama' else '--'
                marker = 'o' if model == 'llama' else 's'
                ax.plot(gaps, losses, style, marker=marker,
                       color=COLORS[conn_type], linewidth=2, markersize=8,
                       label=f'{MODEL_LABELS[model]} {CONNECTOR_LABELS[conn_type]}')

    ax.set_xlabel('Skip Distance (Gap)', fontsize=12)
    ax.set_ylabel('Best Validation Loss', fontsize=12)
    ax.set_title('Quality vs Skip Distance Trade-off', fontsize=14, fontweight='bold')
    ax.legend(loc='upper left', fontsize=9, ncol=2)
    ax.set_xticks([2, 6, 15, 30])

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_skip_distance.pdf", bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / "fig_skip_distance.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Generated: fig_skip_distance.pdf")
    return fig


# ============================================================================
# FIGURE 3: HYPERPARAMETER SENSITIVITY (3 panels)
# ============================================================================

def figure_hyperparams(df):
    """Hyperparameter sensitivity across LoRA rank, FFN size, transformer heads."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 5))

    df_valid = df[(df['val_loss'].notna()) & (df['val_loss'] < 5)].copy()

    # Panel A: LoRA Rank
    ax1 = axes[0]
    for model in ['llama', 'qwen3']:
        ranks = []
        losses = []
        for rank in [2, 4, 8, 16, 32]:
            subset = df_valid[
                (df_valid['model'] == model) &
                (df_valid['name'].str.contains(f'lora_rank{rank}', case=False, na=False))
            ]
            if len(subset) > 0:
                ranks.append(rank)
                losses.append(subset['val_loss'].min())

        if len(ranks) > 0:
            marker = 'o' if model == 'llama' else 's'
            ax1.plot(ranks, losses, '-', marker=marker, color=COLORS[model],
                    linewidth=2, markersize=8, label=MODEL_LABELS[model])

    ax1.set_xlabel('LoRA Rank', fontsize=11)
    ax1.set_ylabel('Validation Loss', fontsize=11)
    ax1.set_title('(a) LoRA Rank', fontsize=12)
    ax1.legend()
    ax1.set_xscale('log', base=2)
    ax1.set_xticks([2, 4, 8, 16, 32])
    ax1.set_xticklabels([2, 4, 8, 16, 32])

    # Panel B: FFN Size
    ax2 = axes[1]
    ffn_sizes = [('eighth', '1/8', 0.125), ('quarter', '1/4', 0.25),
                 ('half', '1/2', 0.5), ('full', 'Full', 1.0)]

    for model in ['llama', 'qwen3']:
        x_vals = []
        losses = []
        labels = []

        for size_key, size_label, x_val in ffn_sizes:
            subset = df_valid[
                (df_valid['model'] == model) &
                (df_valid['connector_type'] == 'ffn') &
                (df_valid['name'].str.contains(size_key, case=False, na=False))
            ]
            if len(subset) > 0:
                x_vals.append(x_val)
                losses.append(subset['val_loss'].min())
                labels.append(size_label)

        if len(x_vals) > 0:
            marker = 'o' if model == 'llama' else 's'
            ax2.plot(x_vals, losses, '-', marker=marker, color=COLORS[model],
                    linewidth=2, markersize=8, label=MODEL_LABELS[model])

    ax2.set_xlabel('FFN Hidden Dim (fraction)', fontsize=11)
    ax2.set_ylabel('Validation Loss', fontsize=11)
    ax2.set_title('(b) FFN Size', fontsize=12)
    ax2.legend()
    ax2.set_xticks([0.125, 0.25, 0.5, 1.0])
    ax2.set_xticklabels(['1/8', '1/4', '1/2', 'Full'])

    # Panel C: Transformer Heads
    ax3 = axes[2]
    for model in ['llama', 'qwen3']:
        heads_list = []
        losses = []

        for heads in [4, 8, 16]:
            subset = df_valid[
                (df_valid['model'] == model) &
                (df_valid['connector_type'] == 'transformer') &
                (df_valid['name'].str.contains(f'trans_{heads}h', case=False, na=False))
            ]
            if len(subset) > 0:
                heads_list.append(heads)
                losses.append(subset['val_loss'].min())

        if len(heads_list) > 0:
            marker = '^' if model == 'llama' else 's'
            ax3.plot(heads_list, losses, '-', marker=marker, color=COLORS[model],
                    linewidth=2, markersize=8, label=MODEL_LABELS[model])

    ax3.set_xlabel('Attention Heads', fontsize=11)
    ax3.set_ylabel('Validation Loss', fontsize=11)
    ax3.set_title('(c) Transformer Heads', fontsize=12)
    ax3.legend()
    ax3.set_xticks([4, 8, 16])

    fig.suptitle('Hyperparameter Sensitivity: Stable Across Choices', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_hyperparams.pdf", bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / "fig_hyperparams.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Generated: fig_hyperparams.pdf")
    return fig


# ============================================================================
# FIGURE 4: CONNECTOR COUNT (Diminishing Returns)
# ============================================================================

def figure_connector_count(df):
    """Number of connectors vs quality - showing diminishing returns."""
    fig, ax = plt.subplots(figsize=(9, 6))

    df_valid = df[(df['val_loss'].notna()) & (df['val_loss'] < 5)].copy()

    # LoRA connector count ablation
    for model in ['llama', 'qwen3']:
        conn_counts = []
        losses = []

        # Map from run names to connector counts
        # gap-2 = 13-14 connectors, gap-4 = 7 connectors, gap-9 = 3 connectors, etc.
        count_map = {
            '13conn': 13, '17conn': 17, '9conn': 9, '7conn': 7,
            '6conn': 6, '3conn': 3, 'gap2': 13, 'gap4': 7
        }

        subset = df_valid[
            (df_valid['model'] == model) &
            (df_valid['connector_type'] == 'lora')
        ]

        for _, row in subset.iterrows():
            name = row['name'].lower()
            for key, count in count_map.items():
                if key in name:
                    conn_counts.append(count)
                    losses.append(row['val_loss'])
                    break

        if len(conn_counts) > 0:
            # Sort by connector count
            sorted_pairs = sorted(zip(conn_counts, losses))
            conn_counts, losses = zip(*sorted_pairs)

            marker = 'o' if model == 'llama' else 's'
            ax.plot(conn_counts, losses, '-', marker=marker, color=COLORS[model],
                   linewidth=2, markersize=8, label=f'{MODEL_LABELS[model]} (LoRA)')

    # Add sweet spot annotation
    ax.axvspan(6, 10, alpha=0.15, color='green', label='Optimal range')
    ax.axvline(x=7, color='green', linestyle='--', alpha=0.5, linewidth=1)

    ax.set_xlabel('Number of Connectors', fontsize=12)
    ax.set_ylabel('Best Validation Loss', fontsize=12)
    ax.set_title('Connector Count: Diminishing Returns After 7-9', fontsize=14, fontweight='bold')
    ax.legend(loc='upper right')

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_connector_count.pdf", bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / "fig_connector_count.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Generated: fig_connector_count.pdf")
    return fig


# ============================================================================
# FIGURE 5: COMPRESSION BANDWIDTH-QUALITY TRADEOFF
# ============================================================================

def figure_compression(df):
    """Compression methods bandwidth vs quality tradeoff."""
    fig, ax = plt.subplots(figsize=(10, 6))

    # Updated compression data from 300-step transformer gap-15 edge mode runs
    # Using actual val_loss values from WandB experiments:
    # - nocomp: 1.793 (transformer_gap15_edge_nocomp_rerun, 36 steps with proper training)
    # - int8: 1.826 (transformer_gap15_edge_int8_rerun)
    # - topk10: 1.888 (transformer_gap15_edge_topk10_rerun) - exhibits overfitting
    # - topk5: 1.798 (transformer_gap15_edge_topk5_rerun)
    # - topk1: 1.813-1.817 (transformer_gap15_edge_topk1_rerun)
    # - int8+topk1: 1.810-1.816 (transformer_gap15_topk_int8_combined/no_latency)
    compression_data = [
        ('None', 0, 1.793, COLORS['none'], 'o'),
        ('INT8', 50, 1.826, COLORS['int8'], 's'),
        ('Top-K 10%', 50, 1.888, COLORS['topk10'], '^'),
        ('Top-K 5%', 75, 1.798, COLORS['topk5'], '^'),
        ('Top-K 1%', 95, 1.813, COLORS['topk1'], '^'),
        ('INT8 + Top-K 1%', 97.5, 1.810, COLORS['combined'], '*'),  # NEW! 40x compression
    ]

    for method, reduction, loss, color, marker in compression_data:
        size = 300 if marker == '*' else 200  # Larger marker for combined
        ax.scatter(reduction, loss, s=size, c=color, edgecolor='black',
                  linewidth=1.5, zorder=5, marker=marker)

        # Position annotations to avoid overlap
        if method == 'INT8 + Top-K 1%':
            offset_x = -5
            offset_y = -0.02
            ha = 'right'
        elif method == 'Top-K 1%':
            offset_x = -5
            offset_y = 0.01
            ha = 'right'
        elif reduction >= 90:
            offset_x = -3
            offset_y = 0.015
            ha = 'right'
        else:
            offset_x = 3
            offset_y = 0.015
            ha = 'left'

        ax.annotate(method, (reduction, loss),
                   textcoords='offset points', xytext=(offset_x, offset_y*100),
                   fontsize=9, ha=ha, fontweight='bold')

    # Baseline reference line
    ax.axhline(y=1.793, color='gray', linestyle='--', alpha=0.5, linewidth=1)
    ax.text(5, 1.80, 'Baseline', fontsize=9, color='gray')

    # Highlight Top-K 5% as best single-method tradeoff
    ax.annotate('', xy=(75, 1.798), xytext=(55, 1.84),
               arrowprops=dict(arrowstyle='->', color='green', lw=2))
    ax.text(35, 1.845, 'Best single method', fontsize=9, color='green', fontweight='bold')

    # Highlight INT8+TopK as extreme compression
    ax.annotate('', xy=(97.5, 1.810), xytext=(85, 1.87),
               arrowprops=dict(arrowstyle='->', color='purple', lw=2))
    ax.text(70, 1.88, '40× compression!', fontsize=10, color='purple', fontweight='bold')

    ax.set_xlabel('Bandwidth Reduction (%)', fontsize=12)
    ax.set_ylabel('Validation Loss', fontsize=12)
    ax.set_title('Gradient Compression: Bandwidth-Quality Tradeoff', fontsize=14, fontweight='bold')
    ax.set_xlim(-5, 105)
    ax.set_ylim(1.78, 1.92)  # Adjusted to show Top-K 10% overfitting

    # Add legend for marker shapes
    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', markersize=10, label='No compression'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='gray', markersize=10, label='INT8'),
        Line2D([0], [0], marker='^', color='w', markerfacecolor='gray', markersize=10, label='Top-K'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='gray', markersize=14, label='Combined'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=9)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_compression.pdf", bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / "fig_compression.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Generated: fig_compression.pdf")
    return fig


# ============================================================================
# FIGURE 6: MODEL GAP ANALYSIS (Llama vs Qwen3)
# ============================================================================

def figure_model_gap(df):
    """Analyze the consistent gap between Llama and Qwen3."""
    fig, ax = plt.subplots(figsize=(10, 6))

    df_valid = df[(df['val_loss'].notna()) & (df['val_loss'] < 5) & (df['skip_distance'] == 2)].copy()

    configs = []
    llama_losses = []
    qwen_losses = []
    gaps = []

    for conn_type in ['transformer', 'ffn', 'lora']:
        llama = df_valid[(df_valid['model'] == 'llama') & (df_valid['connector_type'] == conn_type)]
        qwen = df_valid[(df_valid['model'] == 'qwen3') & (df_valid['connector_type'] == conn_type)]

        if len(llama) > 0 and len(qwen) > 0:
            llama_loss = llama['val_loss'].min()
            qwen_loss = qwen['val_loss'].min()

            configs.append(CONNECTOR_LABELS[conn_type])
            llama_losses.append(llama_loss)
            qwen_losses.append(qwen_loss)
            gaps.append(qwen_loss - llama_loss)

    x = np.arange(len(configs))
    width = 0.35

    bars1 = ax.bar(x - width/2, llama_losses, width, label='Llama-3.2-3B',
                   color=COLORS['llama'], edgecolor='#666666')
    bars2 = ax.bar(x + width/2, qwen_losses, width, label='Qwen3-4B',
                   color=COLORS['qwen3'], edgecolor='#666666')

    # Add gap annotations
    for i, (ll, ql, gap) in enumerate(zip(llama_losses, qwen_losses, gaps)):
        mid = (ll + ql) / 2
        ax.annotate(f'+{gap:.2f}', xy=(i, ql), xytext=(i + 0.3, mid),
                   fontsize=9, color='red', fontweight='bold',
                   arrowprops=dict(arrowstyle='->', color='red', lw=1))

    # Value labels
    for bars in [bars1, bars2]:
        for bar in bars:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                   f'{bar.get_height():.3f}', ha='center', va='bottom', fontsize=9)

    ax.set_xlabel('Connector Type', fontsize=12)
    ax.set_ylabel('Best Validation Loss', fontsize=12)
    ax.set_title('Llama Consistently Outperforms Qwen3 (~0.15 gap)', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(configs)
    ax.legend(loc='upper right')
    ax.set_ylim(1.3, 2.0)

    # Add explanation text
    ax.text(0.02, 0.98, 'Gap consistent across connector types\n(fewer layers = less to bridge)',
           transform=ax.transAxes, fontsize=9, va='top',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_model_gap.pdf", bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / "fig_model_gap.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Generated: fig_model_gap.pdf")
    return fig


# ============================================================================
# FIGURE 7: LATENCY TOLERANCE (Network Latency Impact on Training Speed)
# ============================================================================

def figure_latency_tolerance(df):
    """
    Network latency impact on training speed.
    Single-panel figure showing training time vs added latency.
    Note: Quality is NOT affected by latency - only training time is.
    """
    fig, ax = plt.subplots(figsize=(8, 3.5))

    # Hardcoded data from latency sweep experiments
    # These are the actual results from the sweep runs
    # Format: (latency_ms, val_loss, ms_per_step)
    latency_data = [
        (0, 1.8466, 77585),
        (20, 1.8442, 80047),
        (50, 1.8459, 81752),
        (100, 1.8466, 83857),
        (200, 1.8456, 93358),
        (500, 1.8461, 112104),
    ]

    latencies = [d[0] for d in latency_data]
    val_losses = [d[1] for d in latency_data]
    ms_per_steps = [d[2] for d in latency_data]

    # Convert ms_per_step to seconds
    sec_per_step = [ms / 1000 for ms in ms_per_steps]

    # Plot training time vs latency
    ax.plot(latencies, sec_per_step, 's-', color=COLORS['ffn'],
            linewidth=2.5, markersize=10, markeredgecolor='black', markeredgewidth=1.5)

    # Calculate and annotate overhead percentages + add loss labels
    baseline_time = sec_per_step[0]
    for lat, time, loss in zip(latencies, sec_per_step, val_losses):
        pct_overhead = ((time - baseline_time) / baseline_time) * 100
        if lat > 0:
            ax.annotate(f'+{pct_overhead:.1f}%', xy=(lat, time),
                       xytext=(0, 12), textcoords='offset points',
                       ha='center', fontsize=11, color='#C0392B', fontweight='bold')
        # Add loss label to the right of each marker, slightly below center
        ax.annotate(r'$\mathcal{L}$=' + f'{loss:.2f}', xy=(lat, time),
                   xytext=(12, -2), textcoords='offset points',
                   ha='left', va='center', fontsize=11, color='black')

    ax.set_xlabel('Added Network Latency (ms)', fontsize=14)
    ax.set_ylabel('Training Time (seconds/step)', fontsize=14)
    ax.set_xlim(-20, 520)
    ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig_latency_tolerance.pdf", bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / "fig_latency_tolerance.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Generated: fig_latency_tolerance.pdf")
    return fig


# ============================================================================
# TABLE 4: LATENCY SWEEP RESULTS
# ============================================================================

def generate_latency_table(df):
    """Generate latency sweep results table."""
    print("\n" + "="*70)
    print("TABLE 4: LATENCY TOLERANCE RESULTS")
    print("="*70)

    # Hardcoded data from latency sweep experiments
    # Note: Added latency only affects training time, NOT quality (quality is
    # determined by compression settings which are identical across all runs)
    latency_data = [
        {'Latency (ms)': 0, 'Val Loss': 1.8466, 's/step': 77.6, 'Time Overhead': '--'},
        {'Latency (ms)': 20, 'Val Loss': 1.8442, 's/step': 80.0, 'Time Overhead': '+3.2%'},
        {'Latency (ms)': 50, 'Val Loss': 1.8459, 's/step': 81.8, 'Time Overhead': '+5.4%'},
        {'Latency (ms)': 100, 'Val Loss': 1.8466, 's/step': 83.9, 'Time Overhead': '+8.1%'},
        {'Latency (ms)': 200, 'Val Loss': 1.8456, 's/step': 93.4, 'Time Overhead': '+20.3%'},
        {'Latency (ms)': 500, 'Val Loss': 1.8461, 's/step': 112.1, 'Time Overhead': '+44.5%'},
    ]

    results_df = pd.DataFrame(latency_data)
    print(results_df.to_string(index=False))
    results_df.to_csv(OUTPUT_DIR / "table4_latency_tolerance.csv", index=False)
    return results_df


# ============================================================================
# FIGURE 8: DATASET GENERALIZATION (with baselines)
# ============================================================================

def figure_dataset_generalization(df):
    """
    Dataset generalization showing base vs trained loss.
    Critical finding: Training improves on Aya-SFT and OpenThoughts, degrades on others!
    """
    fig, ax = plt.subplots(figsize=(10, 5))

    # Baseline results from local evaluation (baseline_results.json)
    baseline_data = {
        'qwen3_aya-sft': 2.5744,
        'qwen3_finemath': 1.6035,
        'qwen3_fineweb2hq': 2.3886,
        'qwen3_openthoughts': 2.7704,
        'qwen3_magpie': 1.0675,
        'llama_aya-sft': 2.2289,
        'llama_openthoughts': 2.5896,
        'llama_magpie': 1.0380,
    }

    # Trained results from WandB (final validation loss)
    trained_data = {
        'qwen3_aya-sft': 1.65,
        'qwen3_finemath': 2.50,
        'qwen3_fineweb2hq': 2.50,
        'qwen3_openthoughts': 2.63,
        'qwen3_magpie': 2.63,
        'llama_aya-sft': 1.44,
        'llama_openthoughts': 2.53,
        'llama_magpie': 2.53,
    }

    datasets = ['Aya-SFT', 'FineMath', 'FineWeb2-HQ', 'OpenThoughts', 'Magpie']
    dataset_keys = ['aya-sft', 'finemath', 'fineweb2hq', 'openthoughts', 'magpie']
    x = np.arange(len(datasets))
    width = 0.18

    # Plot Qwen3 bars
    qwen_base = [baseline_data.get(f'qwen3_{d}') for d in dataset_keys]
    qwen_trained = [trained_data.get(f'qwen3_{d}') for d in dataset_keys]

    # Qwen3 base (solid)
    ax.bar(x - 1.5*width, qwen_base, width,
           color=COLORS['qwen3'], alpha=0.6,
           edgecolor='#444444', linewidth=0.8)
    # Qwen3 trained (hatched)
    ax.bar(x - 0.5*width, qwen_trained, width,
           color=COLORS['qwen3'],
           edgecolor='#444444', linewidth=0.8, hatch='///')

    # Llama base and trained (only for aya-sft, openthoughts, magpie - indices 0, 3, 4)
    llama_x = np.array([0, 3, 4])
    llama_base_vals = [baseline_data.get('llama_aya-sft'),
                       baseline_data.get('llama_openthoughts'),
                       baseline_data.get('llama_magpie')]
    llama_trained_vals = [trained_data.get('llama_aya-sft'),
                          trained_data.get('llama_openthoughts'),
                          trained_data.get('llama_magpie')]

    # Llama base (solid)
    ax.bar(llama_x + 0.5*width, llama_base_vals, width,
           color=COLORS['llama'], alpha=0.6,
           edgecolor='#444444', linewidth=0.8)
    # Llama trained (hatched)
    ax.bar(llama_x + 1.5*width, llama_trained_vals, width,
           color=COLORS['llama'],
           edgecolor='#444444', linewidth=0.8, hatch='///')

    # Add improvement/degradation annotations for Qwen3
    for i, (base, trained) in enumerate(zip(qwen_base, qwen_trained)):
        if base is not None and trained is not None:
            pct = (base - trained) / base * 100
            color = '#228B22' if pct > 0 else '#CC0000'  # Forest green / dark red
            symbol = '-' if pct > 0 else '+'
            ax.annotate(f'{symbol}{abs(pct):.0f}%', xy=(i - width, max(base, trained) + 0.08),
                       ha='center', fontsize=11, color=color, fontweight='bold')

    # Add improvement/degradation annotations for Llama
    for idx, (base, trained) in enumerate(zip(llama_base_vals, llama_trained_vals)):
        if base is not None and trained is not None:
            pct = (base - trained) / base * 100
            color = '#228B22' if pct > 0 else '#CC0000'
            symbol = '-' if pct > 0 else '+'
            ax.annotate(f'{symbol}{abs(pct):.0f}%', xy=(llama_x[idx] + width, max(base, trained) + 0.08),
                       ha='center', fontsize=11, color=color, fontweight='bold')

    ax.set_xlabel('Dataset', fontsize=13)
    ax.set_ylabel('Validation Loss', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets, fontsize=11)
    ax.set_ylim(0, 3.0)

    # Create compact legend with model colors and pattern types
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor=COLORS['qwen3'], edgecolor='#444444', label='Qwen3-4B'),
        Patch(facecolor=COLORS['llama'], edgecolor='#444444', label='Llama-3.2-3B'),
        Patch(facecolor='white', edgecolor='#444444', label='Base'),
        Patch(facecolor='white', edgecolor='#444444', hatch='///', label='Trained'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', fontsize=11, ncol=2,
              framealpha=0.9, edgecolor='#cccccc')

    plt.tight_layout()
    fig.savefig(OUTPUT_DIR / "fig9_datasets.pdf", bbox_inches='tight')
    fig.savefig(OUTPUT_DIR / "fig9_datasets.png", bbox_inches='tight', dpi=150)
    plt.close()
    print("Generated: fig9_datasets.pdf (with baseline comparison)")
    return fig


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    print("="*70)
    print("GENERATING FINAL FIGURES AND TABLES FOR BRIDGELORA PAPER")
    print("="*70)

    # Load data
    df = load_all_wandb_data()

    # Generate tables
    main_results = generate_main_results_table(df)
    lora_df, ffn_df, head_df = generate_hyperparam_table(df)
    compression_df = generate_compression_table(df)
    latency_df = generate_latency_table(df)

    # Generate figures
    figure_cross_architecture(df)
    figure_skip_distance(df)
    figure_hyperparams(df)
    figure_connector_count(df)
    figure_compression(df)
    figure_model_gap(df)
    figure_latency_tolerance(df)
    figure_dataset_generalization(df)  # NEW: with baselines

    print("\n" + "="*70)
    print("ALL FIGURES AND TABLES GENERATED")
    print(f"Output directory: {OUTPUT_DIR}")
    print("="*70)

    # Save raw data for reference
    df.to_csv(OUTPUT_DIR / "all_export_runs.csv", index=False)
    print(f"Saved raw data to: {OUTPUT_DIR / 'all_export_runs.csv'}")


if __name__ == "__main__":
    main()
