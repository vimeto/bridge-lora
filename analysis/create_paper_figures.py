#!/usr/bin/env python3
"""
Create publication-quality figures for Skip Adapters research paper.

Uses a modern pastel color palette optimized for LaTeX documents.
Generates both PNG (for preview) and PDF (for paper) formats.
"""

from pathlib import Path
from typing import Dict, Tuple

import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

# ============================================================================
# CONFIGURATION
# ============================================================================

DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "paper_figures"

# Use export_runs.csv if available (from WandB with 'export' tag)
EXPORT_DATA_FILE = DATA_DIR / "export_runs.csv"
LEGACY_DATA_FILE = DATA_DIR / "runs_summary.csv"

# Modern pastel color palette - carefully selected for LaTeX documents
PASTEL = {
    # Connector colors (soft, distinct)
    'lora': '#7EB6D9',          # Soft sky blue
    'ffn': '#F5A962',           # Soft peach/orange
    'transformer': '#8DC88D',   # Soft sage green

    # Baseline/comparison colors
    'baseline': '#B8A9C9',      # Soft lavender
    'full_ft': '#E8A0A0',       # Soft coral

    # Model colors
    'qwen3': '#9BC4E2',         # Light steel blue
    'llama': '#F7C59F',         # Light apricot

    # Status colors
    'success': '#98D4A0',       # Soft mint
    'failure': '#F5A5A5',       # Soft salmon
    'highlight': '#FFE066',     # Soft yellow
    'neutral': '#C5C5C5',       # Neutral gray
}

CONNECTOR_LABELS = {
    'lora': 'LoRA',
    'ffn': 'GLU-FFN',
    'transformer': 'Transformer',
    'unknown': 'Baseline',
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
})


# ============================================================================
# DATA LOADING
# ============================================================================

def load_data() -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load and preprocess experiment data from export_runs.csv (WandB)."""
    import json

    # Prefer export_runs.csv (most recent, with v2 rerun data)
    if EXPORT_DATA_FILE.exists():
        df = pd.read_csv(EXPORT_DATA_FILE)
        print(f"  Using export_runs.csv ({len(df)} experiments)")
    # Fall back to dataset_runs.json
    elif (DATA_DIR / "dataset_runs.json").exists():
        with open(DATA_DIR / "dataset_runs.json") as f:
            data = json.load(f)
        df = pd.DataFrame(data)
        print(f"  Using dataset_runs.json ({len(df)} experiments)")
    else:
        df = pd.read_csv(LEGACY_DATA_FILE)
        print(f"  Using runs_summary.csv ({len(df)} experiments)")

    # Standardize connector_type column name
    if 'connector' in df.columns and 'connector_type' not in df.columns:
        df['connector_type'] = df['connector']

    # Add derived columns
    df['connector_label'] = df['connector_type'].map(CONNECTOR_LABELS)
    df['model_label'] = df['model'].map(MODEL_LABELS)

    # Mark successful runs (loss < 5 is reasonable)
    if 'is_successful' not in df.columns:
        df['is_successful'] = df['best_val_loss'].apply(
            lambda x: x < 5 if pd.notna(x) else False
        )

    # Add runtime_minutes if missing
    if 'runtime_minutes' not in df.columns:
        df['runtime_minutes'] = np.nan

    # Filter successful runs
    df_success = df[df['is_successful'] == True].copy()

    return df, df_success


def load_training_histories() -> Dict[str, pd.DataFrame]:
    """Load training history files."""
    histories_dir = DATA_DIR / "histories"
    histories = {}

    if histories_dir.exists():
        for f in histories_dir.glob("*.csv"):
            try:
                histories[f.stem] = pd.read_csv(f)
            except Exception:
                pass

    return histories


# ============================================================================
# FIGURE 1: ARCHITECTURE DIAGRAM
# ============================================================================

def figure1_architecture():
    """System architecture diagram showing edge-server split."""
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 4)
    ax.axis('off')

    # Edge device (left)
    edge1 = mpatches.FancyBboxPatch(
        (0.3, 0.5), 2.2, 3,
        boxstyle="round,pad=0.1,rounding_size=0.2",
        facecolor=PASTEL['success'], edgecolor='#666666',
        linewidth=2, alpha=0.7
    )
    ax.add_patch(edge1)
    ax.text(1.4, 3.7, 'Edge Device', ha='center', fontsize=12, fontweight='bold')
    ax.text(1.4, 2.6, 'Embedding\n(frozen)', ha='center', fontsize=9, style='italic')
    ax.text(1.4, 1.5, 'Skip\nConnector', ha='center', fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor=PASTEL['lora'], alpha=0.8))

    # Server (center)
    server = mpatches.FancyBboxPatch(
        (3.5, 0.5), 3, 3,
        boxstyle="round,pad=0.1,rounding_size=0.2",
        facecolor=PASTEL['neutral'], edgecolor='#666666',
        linewidth=2, alpha=0.7
    )
    ax.add_patch(server)
    ax.text(5, 3.7, 'Server (Frozen Backbone)', ha='center', fontsize=12, fontweight='bold')

    # Backbone layers
    for i, y in enumerate([2.8, 2.2, 1.6, 1.0]):
        layer_color = '#FFFFFF' if i % 2 == 0 else '#F0F0F0'
        layer = mpatches.FancyBboxPatch(
            (3.7, y - 0.2), 2.6, 0.4,
            boxstyle="round,pad=0.02,rounding_size=0.1",
            facecolor=layer_color, edgecolor='#888888', linewidth=1
        )
        ax.add_patch(layer)
        ax.text(5, y, f'Layers {i*7}→{(i+1)*7}', ha='center', fontsize=8, va='center')

    # Edge device (right)
    edge2 = mpatches.FancyBboxPatch(
        (7.5, 0.5), 2.2, 3,
        boxstyle="round,pad=0.1,rounding_size=0.2",
        facecolor=PASTEL['success'], edgecolor='#666666',
        linewidth=2, alpha=0.7
    )
    ax.add_patch(edge2)
    ax.text(8.6, 3.7, 'Edge Device', ha='center', fontsize=12, fontweight='bold')
    ax.text(8.6, 2.6, 'Skip\nConnector', ha='center', fontsize=10, fontweight='bold',
            bbox=dict(boxstyle='round', facecolor=PASTEL['ffn'], alpha=0.8))
    ax.text(8.6, 1.5, 'LM Head\n(LoRA)', ha='center', fontsize=9, style='italic')

    # Arrows
    arrow_style = dict(arrowstyle='->', color='#444444', lw=2)
    ax.annotate('', xy=(3.4, 2.5), xytext=(2.6, 2.5), arrowprops=arrow_style)
    ax.annotate('', xy=(7.4, 2.5), xytext=(6.6, 2.5), arrowprops=arrow_style)
    ax.text(3.0, 2.85, 'activations', ha='center', fontsize=8, style='italic')
    ax.text(7.0, 2.85, 'activations', ha='center', fontsize=8, style='italic')

    # Privacy boundary
    ax.axvline(x=3.3, color=PASTEL['failure'], linestyle='--', linewidth=2, alpha=0.5)
    ax.axvline(x=6.7, color=PASTEL['failure'], linestyle='--', linewidth=2, alpha=0.5)
    ax.text(5, 0.2, '← Privacy Boundary →', ha='center', fontsize=9, color='#AA5555')

    plt.tight_layout()
    return fig


# ============================================================================
# FIGURE 2: SKIP DISTANCE ANALYSIS (using Llama data)
# ============================================================================
# NOTE: This figure requires clear explanation in the paper text!
# Panel (a) shows that skip distance and connector count are mathematically linked:
#   - Gap 2 = 13 connectors, Gap 15 = 2 connectors (for 28-layer Llama)
# Panel (b) shows LoRA connector count sweep - we have more data points for LoRA
# The text must explain that larger gaps = fewer connectors = more efficiency but worse quality
# ============================================================================

def figure2_skip_distance(df_success: pd.DataFrame):
    """Quality vs skip distance trade-off + connector count analysis."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    # Filter Llama experiments with different gaps (aya-sft dataset only to avoid outliers)
    llama_data = df_success[
        (df_success['model'] == 'llama') &
        (df_success['connector_type'].isin(['lora', 'ffn', 'transformer'])) &
        (df_success['skip_distance'].isin([2, 15])) &
        (df_success['dataset'] == 'aya-sft')
    ].copy()

    # LEFT: Grouped bar chart - Quality by Skip Distance
    ax1 = axes[0]

    gaps = [2, 15]
    connector_order = ['lora', 'ffn', 'transformer']
    colors = [PASTEL[c] for c in connector_order]

    x = np.arange(len(gaps))
    width = 0.22

    for i, (ctype, color) in enumerate(zip(connector_order, colors)):
        vals = []
        for gap in gaps:
            subset = llama_data[(llama_data['connector_type'] == ctype) &
                               (llama_data['skip_distance'] == gap)]
            if len(subset) > 0:
                vals.append(subset['best_val_loss'].min())
            else:
                vals.append(np.nan)

        bars = ax1.bar(x + i*width, vals, width,
                      label=CONNECTOR_LABELS[ctype], color=color,
                      edgecolor='#666666', linewidth=0.5)

        # Value labels
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax1.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                        f'{val:.2f}', ha='center', va='bottom', fontsize=11)

    ax1.set_xlabel('Skip Distance', fontsize=14)
    ax1.set_ylabel('Validation Loss', fontsize=14)
    ax1.set_title('(a)', fontsize=14)
    ax1.set_xticks(x + width)
    ax1.set_xticklabels(['Gap 2\n(13 connectors)', 'Gap 15\n(2 connectors)'], fontsize=12)
    ax1.legend(title='Connector', loc='upper left', fontsize=11, title_fontsize=11)
    ax1.set_ylim(1.3, 2.1)

    # RIGHT: Connector Count Analysis (merged from figure6)
    ax2 = axes[1]

    def get_connectors(row, num_layers):
        import re
        name = row['name']
        match = re.search(r'(\d+)conn', name)
        if match:
            return int(match.group(1))
        elif pd.notna(row['skip_distance']):
            return int(np.ceil((num_layers - row['skip_distance']) / row['skip_distance']))
        return None

    # Use Llama data for connector count (28 layers)
    model_lora = df_success[
        (df_success['model'] == 'llama') &
        (df_success['connector_type'] == 'lora') &
        (df_success['dataset'] == 'aya-sft')
    ].copy()

    model_lora['num_connectors'] = model_lora.apply(
        lambda row: get_connectors(row, 28), axis=1
    )
    model_lora = model_lora.dropna(subset=['num_connectors'])
    model_lora = model_lora.sort_values('num_connectors')

    # Group by connector count and get best result
    grouped = model_lora.groupby('num_connectors')['best_val_loss'].min().reset_index()

    if len(grouped) > 0:
        bars = ax2.bar(range(len(grouped)), grouped['best_val_loss'],
                      color=PASTEL['lora'], edgecolor='#666666',
                      linewidth=0.5, width=0.6)

        # Value labels
        for bar, val in zip(bars, grouped['best_val_loss']):
            ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                    f'{val:.2f}', ha='center', va='bottom', fontsize=11)

        ax2.set_xticks(range(len(grouped)))
        ax2.set_xticklabels([f'{int(n)}' for n in grouped['num_connectors']], fontsize=12)

    ax2.set_xlabel('Number of LoRA Connectors', fontsize=14)
    ax2.set_ylabel('Validation Loss', fontsize=14)
    ax2.set_title('(b)', fontsize=14)
    ax2.set_ylim(1.6, 1.9)

    plt.tight_layout()
    return fig


# ============================================================================
# FIGURE 3: BASELINE COMPARISON (Enhanced with Llama baselines)
# ============================================================================

def figure3_baselines(df_success: pd.DataFrame, df_all: pd.DataFrame):
    """Skip connectors vs baselines - using Llama for fair comparison."""
    fig, ax = plt.subplots(figsize=(10, 4))

    results = []

    # Best skip connectors (Llama gap=2)
    llama_gap2 = df_success[(df_success['model'] == 'llama') & (df_success['skip_distance'] == 2)]

    for ctype in ['transformer', 'ffn', 'lora']:
        subset = llama_gap2[llama_gap2['connector_type'] == ctype]
        if len(subset) > 0:
            results.append({
                'Method': f'Skip {CONNECTOR_LABELS[ctype]}',
                'Val Loss': subset['best_val_loss'].min(),
                'Color': PASTEL[ctype],
                'Category': 'skip'
            })

    # Standard LoRA all layers (Llama) - multiple ranks available
    llama_lora_all = df_success[
        (df_success['model'] == 'llama') &
        (df_success['name'].str.contains('lora_all', na=False))
    ]
    if len(llama_lora_all) > 0:
        results.append({
            'Method': 'Standard LoRA\n(all 28 layers)',
            'Val Loss': llama_lora_all['best_val_loss'].min(),
            'Color': PASTEL['baseline'],
            'Category': 'baseline'
        })

    # Full fine-tuning (Qwen3 - only one available)
    full_ft = df_success[df_success['name'].str.contains('full_finetune', na=False)]
    if len(full_ft) > 0:
        results.append({
            'Method': 'Full Fine-tuning\n(Qwen3)',
            'Val Loss': full_ft['best_val_loss'].min(),
            'Color': PASTEL['full_ft'],
            'Category': 'baseline'
        })

    # LoRA at skip positions only (negative result - shows skip mechanism is key)
    lora_skip_pos = df_all[df_all['name'].str.contains('lora_skip_positions_gap2', na=False)]
    if len(lora_skip_pos) > 0:
        results.append({
            'Method': 'LoRA at skip positions\n(NO residual)',
            'Val Loss': lora_skip_pos['best_val_loss'].min(),
            'Color': PASTEL['failure'],
            'Category': 'negative'
        })

    # Sort and plot
    result_df = pd.DataFrame(results)
    result_df = result_df.sort_values('Val Loss')

    bars = ax.barh(range(len(result_df)), result_df['Val Loss'],
                   color=result_df['Color'], edgecolor='#666666',
                   linewidth=0.5, height=0.58)

    # Value labels
    for bar, val in zip(bars, result_df['Val Loss']):
        ax.text(val + 0.03, bar.get_y() + bar.get_height()/2,
               f'{val:.2f}', ha='left', va='center', fontsize=13)

    ax.set_yticks(range(len(result_df)))
    ax.set_yticklabels(result_df['Method'], fontsize=13)
    ax.set_xlabel('Validation Loss (lower is better)', fontsize=14)
    ax.set_xlim(1.3, 2.8)

    # Reference line at full fine-tuning level
    if len(full_ft) > 0:
        ax.axvline(x=full_ft['best_val_loss'].min(), color=PASTEL['full_ft'],
                  linestyle='--', linewidth=2, alpha=0.4)

    plt.tight_layout()
    return fig


# ============================================================================
# FIGURE 4: CROSS-ARCHITECTURE VALIDATION
# ============================================================================

def figure4_cross_architecture(df_success: pd.DataFrame):
    """Results generalize across Qwen3 and Llama - single grouped bar chart."""
    fig, ax = plt.subplots(figsize=(8, 3.5))

    connector_order = ['transformer', 'ffn', 'lora']
    models = ['llama', 'qwen3']

    x = np.arange(len(connector_order))
    width = 0.35

    for i, model in enumerate(models):
        model_data = df_success[
            (df_success['model'] == model) &
            (df_success['skip_distance'] == 2) &
            (df_success['connector_type'].isin(['lora', 'ffn', 'transformer']))
        ]

        vals = []
        for ctype in connector_order:
            subset = model_data[model_data['connector_type'] == ctype]
            if len(subset) > 0:
                vals.append(subset['best_val_loss'].min())
            else:
                vals.append(np.nan)

        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, vals, width,
                     label=MODEL_LABELS[model], color=PASTEL[model],
                     edgecolor='#666666', linewidth=0.5)

        # Value labels
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                       f'{val:.2f}', ha='center', va='bottom', fontsize=12)

    ax.set_xticks(x)
    ax.set_xticklabels([CONNECTOR_LABELS[c] for c in connector_order], fontsize=13)
    ax.set_xlabel('Connector Type', fontsize=14)
    ax.set_ylabel('Validation Loss', fontsize=14)
    ax.set_ylim(1.3, 2.0)
    ax.legend(loc='upper right', fontsize=12)

    plt.tight_layout()
    return fig


# ============================================================================
# FIGURE 5: HYPERPARAMETER SENSITIVITY (3 panels: LoRA rank, FFN size, Trans heads)
# ============================================================================

def figure5_hyperparams(df_success: pd.DataFrame):
    """Results stable across hyperparameter choices."""
    # Use shared y-axis for all panels
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5), sharey=True)

    # PANEL A: LoRA Rank
    ax1 = axes[0]

    def extract_rank(name):
        if 'rank2_' in name or name.endswith('rank2'): return 2
        elif 'rank4' in name: return 4
        elif 'rank8' in name: return 8
        elif 'rank16' in name: return 16
        elif 'rank32' in name: return 32
        return None

    lora_data = df_success[
        (df_success['connector_type'] == 'lora') &
        (df_success['skip_distance'] == 2)
    ].copy()
    lora_data['rank'] = lora_data['name'].apply(extract_rank)
    lora_data = lora_data.dropna(subset=['rank'])

    for model in ['llama', 'qwen3']:
        model_data = lora_data[lora_data['model'] == model]
        # Group by rank and take minimum to avoid duplicate points
        model_data = model_data.groupby('rank')['best_val_loss'].min().reset_index()
        model_data = model_data.sort_values('rank')
        if len(model_data) > 0:
            ax1.plot(model_data['rank'], model_data['best_val_loss'],
                    marker='o', markersize=12, linewidth=2.5,
                    color=PASTEL[model], label=MODEL_LABELS[model])

    ax1.set_xlabel('LoRA Rank', fontsize=14)
    ax1.set_ylabel('Validation Loss', fontsize=14)
    ax1.set_title('(a) LoRA Rank', fontsize=14)
    ax1.set_xscale('log', base=2)
    ax1.set_xticks([2, 4, 8, 16, 32])
    ax1.set_xticklabels(['2', '4', '8', '16', '32'], fontsize=12)
    ax1.tick_params(axis='y', labelsize=12)

    # PANEL B: FFN Size
    ax2 = axes[1]

    def extract_ffn_size(name):
        if 'eighth' in name: return 0.125
        elif 'quarter' in name: return 0.25
        elif 'half' in name: return 0.5
        elif 'full' in name: return 1.0
        return None

    ffn_data = df_success[
        (df_success['connector_type'] == 'ffn') &
        (df_success['skip_distance'] == 2)
    ].copy()
    ffn_data['ffn_size'] = ffn_data['name'].apply(extract_ffn_size)
    ffn_data = ffn_data.dropna(subset=['ffn_size'])

    for model in ['llama', 'qwen3']:
        model_data = ffn_data[ffn_data['model'] == model]
        # Group by ffn_size and take minimum to avoid duplicate points
        model_data = model_data.groupby('ffn_size')['best_val_loss'].min().reset_index()
        model_data = model_data.sort_values('ffn_size')
        if len(model_data) > 0:
            ax2.plot(model_data['ffn_size'], model_data['best_val_loss'],
                    marker='s', markersize=12, linewidth=2.5,
                    color=PASTEL[model], label=MODEL_LABELS[model])

    ax2.set_xlabel('FFN Hidden Dim (fraction)', fontsize=14)
    ax2.set_title('(b) FFN Size', fontsize=14)
    ax2.set_xticks([0.125, 0.25, 0.5, 1.0])
    ax2.set_xticklabels(['1/8', '1/4', '1/2', 'Full'], fontsize=12)

    # PANEL C: Transformer Heads
    ax3 = axes[2]

    def extract_heads(name):
        import re
        match = re.search(r'(\d+)h_gap', name)
        if match:
            return int(match.group(1))
        elif '_4h_' in name: return 4
        elif '_8h_' in name: return 8
        elif '_16h_' in name: return 16
        return None

    trans_data = df_success[
        (df_success['connector_type'] == 'transformer') &
        (df_success['skip_distance'] == 2)
    ].copy()
    trans_data['heads'] = trans_data['name'].apply(extract_heads)
    trans_data = trans_data.dropna(subset=['heads'])

    for model in ['llama', 'qwen3']:
        model_data = trans_data[trans_data['model'] == model]
        # Group by heads and take minimum to avoid duplicate points
        model_data = model_data.groupby('heads')['best_val_loss'].min().reset_index()
        model_data = model_data.sort_values('heads')
        if len(model_data) > 0:
            ax3.plot(model_data['heads'], model_data['best_val_loss'],
                    marker='^', markersize=12, linewidth=2.5,
                    color=PASTEL[model], label=MODEL_LABELS[model])

    ax3.set_xlabel('Attention Heads', fontsize=14)
    ax3.set_title('(c) Transformer Heads', fontsize=14)
    ax3.set_xticks([4, 8, 16])
    ax3.set_xticklabels(['4', '8', '16'], fontsize=12)

    # Shared y-axis limits
    ax1.set_ylim(1.4, 2.0)

    # Single shared legend at the top - positioned above subplot titles
    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', ncol=2, fontsize=13,
               bbox_to_anchor=(0.5, 1.08), frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


# ============================================================================
# FIGURE 6: CONNECTOR COUNT (Both models side by side)
# ============================================================================

def figure6_connector_count(df_success: pd.DataFrame):
    """Trade-off: number of connectors vs quality."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    def get_connectors(row, num_layers):
        name = row['name']
        import re
        match = re.search(r'(\d+)conn', name)
        if match:
            return int(match.group(1))
        elif pd.notna(row['skip_distance']):
            return int(np.ceil((num_layers - row['skip_distance']) / row['skip_distance']))
        return None

    for idx, (model, num_layers, ax) in enumerate(zip(['llama', 'qwen3'], [28, 36], axes)):
        model_lora = df_success[
            (df_success['model'] == model) &
            (df_success['connector_type'] == 'lora')
        ].copy()

        model_lora['num_connectors'] = model_lora.apply(
            lambda row: get_connectors(row, num_layers), axis=1
        )
        model_lora = model_lora.dropna(subset=['num_connectors'])
        model_lora = model_lora.sort_values('num_connectors')

        # Group by connector count and get best result
        grouped = model_lora.groupby('num_connectors')['best_val_loss'].min().reset_index()

        if len(grouped) > 0:
            bars = ax.bar(range(len(grouped)), grouped['best_val_loss'],
                         color=PASTEL[model], edgecolor='#666666',
                         linewidth=0.5, width=0.6)

            # Value labels
            for bar, val in zip(bars, grouped['best_val_loss']):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.015,
                       f'{val:.2f}', ha='center', va='bottom', fontsize=9, fontweight='bold')

            ax.set_xticks(range(len(grouped)))
            ax.set_xticklabels([f'{int(n)}' for n in grouped['num_connectors']])

        ax.set_xlabel('Number of LoRA Connectors', fontsize=12)
        ax.set_ylabel('Validation Loss', fontsize=12)
        ax.set_title(f'({chr(97+idx)}) {MODEL_LABELS[model]}', fontsize=12)
        ax.set_ylim(1.7, 2.0)

    fig.suptitle('Connector Count vs Quality: Graceful Degradation',
                fontsize=13, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig


# ============================================================================
# FIGURE 7: NEGATIVE RESULTS (Enhanced with all privacy experiments)
# ============================================================================

def figure7_negative_results(df_all: pd.DataFrame):
    """Why skip connections matter: ablation study with privacy experiments."""
    fig, ax = plt.subplots(figsize=(11, 4))

    results = []

    # --- WORKING METHODS ---

    # Skip Transformer (works)
    skip_trans = df_all[
        (df_all['model'] == 'llama') &
        (df_all['connector_type'] == 'transformer') &
        (df_all['skip_distance'] == 2) &
        (df_all['is_successful'] == True)
    ]
    if len(skip_trans) > 0:
        results.append({
            'Method': 'Skip Trans.\n(residual)',
            'Val Loss': skip_trans['best_val_loss'].min(),
            'Color': PASTEL['success'],
            'Works': True
        })

    # Skip LoRA (works)
    skip_lora = df_all[
        (df_all['model'] == 'llama') &
        (df_all['connector_type'] == 'lora') &
        (df_all['skip_distance'] == 2) &
        (df_all['is_successful'] == True)
    ]
    if len(skip_lora) > 0:
        results.append({
            'Method': 'Skip LoRA\n(residual)',
            'Val Loss': skip_lora['best_val_loss'].min(),
            'Color': PASTEL['success'],
            'Works': True
        })

    # LoRA + LM Head on edge (works) - exp2
    lora_lmhead = df_all[df_all['name'] == 'exp2_lora_skip_lora_lmhead']
    if len(lora_lmhead) > 0:
        results.append({
            'Method': 'Skip LoRA\n+ LM Head',
            'Val Loss': lora_lmhead['best_val_loss'].min(),
            'Color': PASTEL['success'],
            'Works': True
        })

    # Transformer + LM Head on edge (works) - exp1
    trans_lmhead = df_all[df_all['name'] == 'exp1_transformer_skip_lora_lmhead']
    if len(trans_lmhead) > 0:
        results.append({
            'Method': 'Skip Trans.\n+ LM Head',
            'Val Loss': trans_lmhead['best_val_loss'].min(),
            'Color': PASTEL['success'],
            'Works': True
        })

    # --- FAILING METHODS ---

    # LoRA at skip positions only (fails)
    lora_skip_only = df_all[df_all['name'] == 'baseline_lora_skip_positions_gap2']
    if len(lora_skip_only) > 0:
        results.append({
            'Method': 'LoRA at skip\npos. only',
            'Val Loss': min(lora_skip_only['best_val_loss'].min(), 3.0),
            'Color': PASTEL['failure'],
            'Works': False,
            'ActualVal': lora_skip_only['best_val_loss'].min()
        })

    # LoRA + Embedding on edge (fails) - exp4
    lora_embed = df_all[df_all['name'] == 'exp4_lora_embed_lora_skip']
    if len(lora_embed) > 0:
        results.append({
            'Method': 'LoRA Embed\n+ Skip',
            'Val Loss': min(lora_embed['best_val_loss'].min(), 3.0),
            'Color': PASTEL['failure'],
            'Works': False,
            'ActualVal': lora_embed['best_val_loss'].min()
        })

    # Tied LoRA (fails badly)
    tied_lora = df_all[df_all['name'].str.contains('tied_lora', na=False)]
    if len(tied_lora) > 0:
        actual_val = tied_lora['best_val_loss'].min()
        results.append({
            'Method': 'Tied LoRA\n(shared)',
            'Val Loss': 3.4,  # Extend to near grid limit
            'Color': PASTEL['failure'],
            'Works': False,
            'ActualVal': actual_val
        })

    result_df = pd.DataFrame(results)

    # Set y-limit first so we can use it for cut bars
    ylim_max = 3.5

    # Extend any capped bars to near the limit
    result_df['Val Loss'] = result_df.apply(
        lambda row: ylim_max - 0.1 if pd.notna(row.get('ActualVal')) and row.get('ActualVal', 0) > 3.0 else row['Val Loss'],
        axis=1
    )

    bars = ax.bar(range(len(result_df)), result_df['Val Loss'],
                 color=result_df['Color'], edgecolor='#666666',
                 linewidth=0.5, width=0.65)

    # Value labels
    for i, bar in enumerate(bars):
        val = result_df.iloc[i]['Val Loss']
        actual = result_df.iloc[i].get('ActualVal', val)

        if pd.notna(actual) and actual > 5:
            label = f'>{actual:.0f}'
        elif pd.notna(actual) and actual > 3.0:
            label = f'{actual:.1f}'
        else:
            label = f'{val:.2f}'

        # Place label inside bar if it's a cut bar
        if pd.notna(actual) and actual > 3.0:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.15,
                   label, ha='center', va='top', fontsize=12, color='white')
        else:
            ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.05,
                   label, ha='center', va='bottom', fontsize=12)

    ax.set_xticks(range(len(result_df)))
    ax.set_xticklabels(result_df['Method'], fontsize=11)
    ax.set_ylabel('Validation Loss', fontsize=14)
    ax.set_ylim(0, ylim_max)

    # Reference line for "acceptable" threshold
    ax.axhline(y=2.0, color='#888888', linestyle='--', linewidth=1, alpha=0.5)

    # Legend
    legend_elements = [
        mpatches.Patch(color=PASTEL['success'], label='Converges'),
        mpatches.Patch(color=PASTEL['failure'], label='Diverges'),
    ]
    ax.legend(handles=legend_elements, loc='upper left', fontsize=12)

    plt.tight_layout()
    return fig


# ============================================================================
# FIGURE 8: TRAINING DYNAMICS
# ============================================================================

def figure8_training_curves(df_success: pd.DataFrame, histories: Dict):
    """Training loss curves from Qwen3 experiments."""
    # Use shared y-axis for all panels
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)

    # Map from connector type to history file patterns
    # The history files are from Qwen3 experiments with names like 'lora_gap2_collab'
    history_patterns = {
        'lora': ['lora_gap2_collab', 'lora_gap15_collab', 'lora_gap30_collab'],
        'ffn': ['glu_quarter_gap2_collab', 'glu_quarter_gap15_collab', 'glu_quarter_gap30_collab'],
        'transformer': ['transformer_full_gap2_collab', 'transformer_full_gap15_collab', 'transformer_full_gap30_collab'],
    }

    gap_from_name = {
        'lora_gap2_collab': 2, 'lora_gap15_collab': 15, 'lora_gap30_collab': 30,
        'glu_quarter_gap2_collab': 2, 'glu_quarter_gap15_collab': 15, 'glu_quarter_gap30_collab': 30,
        'transformer_full_gap2_collab': 2, 'transformer_full_gap15_collab': 15, 'transformer_full_gap30_collab': 30,
    }

    line_styles = {2: '-', 15: '--', 30: ':'}

    # Track handles/labels for shared legend
    all_handles = []
    all_labels = []

    for idx, (ax, ctype) in enumerate(zip(axes, ['lora', 'ffn', 'transformer'])):
        patterns = history_patterns.get(ctype, [])
        plotted = False

        for pattern in patterns:
            if pattern in histories:
                history = histories[pattern]
                if 'train/loss' in history.columns:
                    loss = history['train/loss'].dropna().values
                    if len(loss) > 0:
                        gap = gap_from_name.get(pattern, 2)
                        style = line_styles.get(gap, '-')

                        # Smooth the curve
                        if len(loss) > 20:
                            window = max(len(loss) // 20, 1)
                            loss = pd.Series(loss).rolling(window, min_periods=1).mean().values

                        line, = ax.plot(loss, linestyle=style, linewidth=2.5,
                               color=PASTEL[ctype], alpha=0.8,
                               label=f'Gap {gap}')
                        plotted = True

                        # Collect handles from first panel only (they're the same across panels)
                        if idx == 0:
                            all_handles.append(line)
                            all_labels.append(f'Gap {gap}')

        ax.set_xlabel('Training Step', fontsize=14)
        if idx == 0:
            ax.set_ylabel('Training Loss', fontsize=14)
        ax.set_title(CONNECTOR_LABELS[ctype], fontsize=14)
        ax.tick_params(axis='both', labelsize=12)
        ax.set_ylim(0.5, 3.0)

    # Single shared legend at the top - positioned above subplot titles
    fig.legend(all_handles, all_labels, loc='upper center', ncol=3, fontsize=13,
               bbox_to_anchor=(0.5, 1.08), frameon=False)

    plt.tight_layout(rect=[0, 0, 1, 0.95])
    return fig


# ============================================================================
# FIGURE 9: DATASET GENERALIZATION
# ============================================================================

def figure9_dataset_generalization(df_all: pd.DataFrame):
    """Results generalize across diverse datasets beyond Aya-SFT."""
    fig, ax = plt.subplots(figsize=(8, 4))

    # Filter dataset runs
    dataset_names = {
        'aya-sft': 'Aya-SFT',
        'finemath': 'FineMath',
        'fineweb2hq': 'FineWeb2-HQ',
        'openthoughts': 'OpenThoughts',
        'magpie': 'Magpie',
    }

    # Get data for each dataset
    results = []
    for dataset_key, dataset_label in dataset_names.items():
        for model in ['qwen3', 'llama']:
            subset = df_all[
                (df_all['dataset'] == dataset_key) &
                (df_all['model'] == model) &
                (df_all['connector_type'] == 'transformer') &
                (df_all['skip_distance'] == 2)
            ]
            if len(subset) > 0:
                row = subset.iloc[0]
                results.append({
                    'dataset': dataset_label,
                    'dataset_key': dataset_key,
                    'model': model,
                    'model_label': MODEL_LABELS.get(model, model),
                    'best_val_loss': row['best_val_loss'],
                })

    result_df = pd.DataFrame(results)

    # Single panel: Validation Loss by Dataset (grouped by model)
    models = ['llama', 'qwen3']
    datasets_ordered = ['Aya-SFT', 'FineMath', 'FineWeb2-HQ', 'OpenThoughts', 'Magpie']
    x = np.arange(len(datasets_ordered))
    width = 0.35

    for i, model in enumerate(models):
        model_data = result_df[result_df['model'] == model]
        vals = []
        for ds in datasets_ordered:
            subset = model_data[model_data['dataset'] == ds]
            if len(subset) > 0:
                vals.append(subset['best_val_loss'].iloc[0])
            else:
                vals.append(np.nan)

        offset = (i - 0.5) * width
        bars = ax.bar(x + offset, vals, width,
                      label=MODEL_LABELS[model], color=PASTEL[model],
                      edgecolor='#666666', linewidth=0.5)

        # Value labels
        for bar, val in zip(bars, vals):
            if not np.isnan(val):
                ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.03,
                        f'{val:.2f}', ha='center', va='bottom', fontsize=10)

    ax.set_xlabel('Dataset', fontsize=13)
    ax.set_ylabel('Best Validation Loss', fontsize=13)
    ax.set_xticks(x)
    ax.set_xticklabels(datasets_ordered, rotation=25, ha='right', fontsize=11)
    ax.legend(loc='upper left', fontsize=11)
    ax.set_ylim(1.2, 3.0)

    plt.tight_layout()
    return fig


# ============================================================================
# FIGURE 10: DISTRIBUTED TRAINING ANALYSIS
# ============================================================================

def figure10_distributed_training(df_all: pd.DataFrame):
    """Distributed training: Server vs Edge mode, latency, and compression.

    This figure addresses runtime normalization by showing:
    - Loss vs training steps (not time) for fair comparison
    - Different training modalities (server/edge) with their characteristics
    - Effect of network latency and compression on convergence
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Filter distributed runs
    dist_runs = df_all[df_all['is_distributed'] == True].copy()

    if len(dist_runs) == 0:
        print("  WARNING: No distributed runs found")
        # Create empty placeholder
        for ax in axes.flat:
            ax.text(0.5, 0.5, 'No distributed training data available',
                   ha='center', va='center', fontsize=12, color='#666666')
            ax.set_axis_off()
        return fig

    # PANEL A: Server vs Edge Mode Comparison
    ax1 = axes[0, 0]

    server_runs = dist_runs[dist_runs['edge_mode'] == 'server']
    edge_runs = dist_runs[dist_runs['edge_mode'] == 'edge']

    # Box plot comparing loss distributions
    data_for_box = []
    labels = []

    if len(server_runs) > 0:
        server_losses = server_runs['effective_loss'].dropna()
        if len(server_losses) > 0:
            data_for_box.append(server_losses.values)
            labels.append(f'Server Mode\n(n={len(server_losses)})')

    if len(edge_runs) > 0:
        edge_losses = edge_runs['effective_loss'].dropna()
        if len(edge_losses) > 0:
            data_for_box.append(edge_losses.values)
            labels.append(f'Edge Mode\n(n={len(edge_losses)})')

    if data_for_box:
        bp = ax1.boxplot(data_for_box, labels=labels, patch_artist=True)
        colors = [PASTEL['transformer'], PASTEL['lora']]
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        # Add individual points
        for i, data in enumerate(data_for_box):
            x = np.random.normal(i+1, 0.04, size=len(data))
            ax1.scatter(x, data, alpha=0.5, s=30, color='#444444', zorder=3)

    ax1.set_ylabel('Training Loss', fontsize=12)
    ax1.set_title('(a) Server vs Edge Training Mode', fontsize=12)
    ax1.set_ylim(1.3, 2.5)

    # Add text explaining the difference
    ax1.text(0.02, 0.98, 'Server: Backbone runs on server, connectors on edge\n'
                         'Edge: Everything on edge, frozen backbone on server',
            transform=ax1.transAxes, fontsize=8, va='top', style='italic',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # PANEL B: Loss vs Training Steps (Runtime Normalization)
    ax2 = axes[0, 1]

    # For fair comparison, plot loss vs steps
    for mode, color, marker in [('server', PASTEL['transformer'], 'o'),
                                 ('edge', PASTEL['lora'], 's')]:
        mode_runs = dist_runs[dist_runs['edge_mode'] == mode]
        if len(mode_runs) > 0:
            # Sort by steps for line plot
            mode_runs_sorted = mode_runs.sort_values('training_steps')
            steps = mode_runs_sorted['training_steps'].values
            losses = mode_runs_sorted['effective_loss'].values

            ax2.scatter(steps, losses, color=color, marker=marker,
                       s=100, alpha=0.7, label=f'{mode.capitalize()} mode',
                       edgecolors='#444444', linewidth=0.5)

            # Add run name labels for key points
            for _, row in mode_runs_sorted.iterrows():
                if pd.notna(row['training_steps']) and pd.notna(row['effective_loss']):
                    # Shorten name
                    short_name = row['name'].replace('transformer_gap15_', '').replace('_distributed', '')[:15]
                    ax2.annotate(short_name,
                                (row['training_steps'], row['effective_loss']),
                                textcoords="offset points", xytext=(5, 5),
                                fontsize=7, alpha=0.7)

    ax2.set_xlabel('Training Steps', fontsize=12)
    ax2.set_ylabel('Training Loss', fontsize=12)
    ax2.set_title('(b) Loss vs Training Steps (Fair Comparison)', fontsize=12)
    ax2.set_xscale('log')
    ax2.legend(loc='upper right')
    ax2.set_ylim(1.3, 2.2)

    # PANEL C: Latency Impact on SPEED (not loss)
    # Key insight: latency affects throughput, not convergence quality
    ax3 = axes[1, 0]

    # Helper to extract latency from run name (since added_latency_ms may be 0)
    def extract_latency_from_name(name):
        if 'latency100ms' in name.lower():
            return 100
        elif 'latency20ms' in name.lower():
            return 20
        else:
            return 0  # Default to no latency

    # Add inferred latency column
    dist_runs = dist_runs.copy()
    dist_runs['inferred_latency'] = dist_runs['name'].apply(extract_latency_from_name)

    # Group by latency and show SPEED (steps per minute)
    latencies = [0, 20, 100]
    latency_labels = ['0ms', '20ms', '100ms']

    for mode, color in [('server', PASTEL['transformer']), ('edge', PASTEL['lora'])]:
        mode_runs = dist_runs[dist_runs['edge_mode'] == mode]
        speeds_by_latency = []
        valid_latencies = []

        for lat in latencies:
            lat_runs = mode_runs[mode_runs['inferred_latency'] == lat]
            if len(lat_runs) > 0:
                # Calculate steps per minute
                lat_runs = lat_runs.copy()
                lat_runs['steps_per_min'] = lat_runs['training_steps'] / lat_runs['runtime_minutes']
                avg_speed = lat_runs['steps_per_min'].mean()
                if pd.notna(avg_speed) and avg_speed > 0:
                    speeds_by_latency.append(avg_speed)
                    valid_latencies.append(lat)

        if speeds_by_latency:
            x_pos = [latencies.index(lat) for lat in valid_latencies]
            ax3.plot(x_pos, speeds_by_latency, marker='o', markersize=10,
                    linewidth=2, color=color, label=f'{mode.capitalize()} mode')

    ax3.set_xlabel('Simulated Network Latency', fontsize=12)
    ax3.set_ylabel('Training Speed (steps/min)', fontsize=12)
    ax3.set_title('(c) Impact of Network Latency on Throughput', fontsize=12)
    ax3.set_xticks(range(len(latency_labels)))
    ax3.set_xticklabels(latency_labels)
    ax3.legend()

    # Add note about what this shows
    ax3.text(0.02, 0.02, 'Higher is better\n(more steps/min)',
            transform=ax3.transAxes, fontsize=8, va='bottom',
            bbox=dict(boxstyle='round', facecolor=PASTEL['highlight'], alpha=0.5))

    # PANEL D: Compression Strategies (Top-K)
    ax4 = axes[1, 1]

    # Filter compression runs
    comp_runs = dist_runs[dist_runs['compression_type'].notna()]

    if len(comp_runs) > 0:
        # Extract topk percentage from names
        def extract_topk_pct(name):
            if 'topk_1pct' in name: return 1
            elif 'topk_5pct' in name: return 5
            elif 'topk_10pct' in name: return 10
            return None

        comp_runs = comp_runs.copy()
        comp_runs['topk_pct'] = comp_runs['name'].apply(extract_topk_pct)
        comp_runs = comp_runs.dropna(subset=['topk_pct'])

        if len(comp_runs) > 0:
            # Group by topk percentage
            grouped = comp_runs.groupby('topk_pct')['effective_loss'].min().reset_index()
            grouped = grouped.sort_values('topk_pct')

            bars = ax4.bar(range(len(grouped)), grouped['effective_loss'],
                          color=PASTEL['ffn'], edgecolor='#666666', linewidth=0.5,
                          width=0.6)

            # Value labels
            for bar, val in zip(bars, grouped['effective_loss']):
                ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.02,
                        f'{val:.2f}', ha='center', va='bottom', fontsize=10, fontweight='bold')

            ax4.set_xticks(range(len(grouped)))
            ax4.set_xticklabels([f"Top-{int(p)}%" for p in grouped['topk_pct']])

            # Add baseline (no compression)
            no_comp = dist_runs[
                (dist_runs['compression_type'].isna()) &
                (dist_runs['edge_mode'] == 'edge')
            ]
            if len(no_comp) > 0:
                baseline_loss = no_comp['effective_loss'].min()
                ax4.axhline(y=baseline_loss, color=PASTEL['neutral'],
                           linestyle='--', linewidth=2, alpha=0.7)
                ax4.text(len(grouped) - 0.5, baseline_loss + 0.02,
                        f'No compression: {baseline_loss:.2f}',
                        fontsize=9, ha='right', color='#666666')
    else:
        ax4.text(0.5, 0.5, 'No compression data available',
                ha='center', va='center', fontsize=12, color='#666666')

    ax4.set_xlabel('Top-K Compression Level', fontsize=12)
    ax4.set_ylabel('Training Loss', fontsize=12)
    ax4.set_title('(d) Gradient Compression (Top-K Sparsification)', fontsize=12)
    ax4.set_ylim(1.7, 2.1)

    fig.suptitle('Distributed Training Analysis: Server vs Edge Mode',
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig


# ============================================================================
# FIGURE 11: DISTRIBUTED TRAINING EFFICIENCY
# ============================================================================

def figure11_distributed_efficiency(df_all: pd.DataFrame):
    """Training efficiency: steps per minute, comparing server vs edge.

    Key insight: Server mode trains faster (more steps) but edge mode
    may be more practical for resource-constrained scenarios.
    """
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    # Filter distributed runs
    dist_runs = df_all[df_all['is_distributed'] == True].copy()

    if len(dist_runs) == 0:
        for ax in axes:
            ax.text(0.5, 0.5, 'No distributed training data',
                   ha='center', va='center', fontsize=12)
            ax.set_axis_off()
        return fig

    # Calculate steps per minute
    dist_runs['steps_per_min'] = dist_runs['training_steps'] / dist_runs['runtime_minutes']

    # PANEL A: Steps per Minute by Mode
    ax1 = axes[0]

    modes = ['server', 'edge']
    mode_data = []
    mode_labels = []

    for mode in modes:
        mode_runs = dist_runs[dist_runs['edge_mode'] == mode]
        spm = mode_runs['steps_per_min'].dropna()
        if len(spm) > 0:
            mode_data.append(spm.values)
            mode_labels.append(f'{mode.capitalize()}\n(n={len(spm)})')

    if mode_data:
        bp = ax1.boxplot(mode_data, labels=mode_labels, patch_artist=True)
        colors = [PASTEL['transformer'], PASTEL['lora']]
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color)
            patch.set_alpha(0.7)

        # Add individual points
        for i, data in enumerate(mode_data):
            x = np.random.normal(i+1, 0.04, size=len(data))
            ax1.scatter(x, data, alpha=0.6, s=40, color='#444444', zorder=3)

    ax1.set_ylabel('Training Steps per Minute', fontsize=12)
    ax1.set_title('(a) Training Throughput by Mode', fontsize=12)

    # PANEL B: Loss vs Runtime (with iso-efficiency curves)
    ax2 = axes[1]

    for mode, color, marker in [('server', PASTEL['transformer'], 'o'),
                                 ('edge', PASTEL['lora'], 's')]:
        mode_runs = dist_runs[dist_runs['edge_mode'] == mode]
        if len(mode_runs) > 0:
            runtime = mode_runs['runtime_minutes'].values
            loss = mode_runs['effective_loss'].values

            ax2.scatter(runtime, loss, color=color, marker=marker,
                       s=100, alpha=0.7, label=f'{mode.capitalize()} mode',
                       edgecolors='#444444', linewidth=0.5)

    ax2.set_xlabel('Runtime (minutes)', fontsize=12)
    ax2.set_ylabel('Training Loss', fontsize=12)
    ax2.set_title('(b) Loss vs Total Training Time', fontsize=12)
    ax2.legend()

    # Add annotation about trade-off
    ax2.text(0.02, 0.02, 'Lower-left is better\n(faster training, lower loss)',
            transform=ax2.transAxes, fontsize=9, va='bottom',
            bbox=dict(boxstyle='round', facecolor=PASTEL['highlight'], alpha=0.5))

    fig.suptitle('Distributed Training Efficiency',
                fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    return fig


# ============================================================================
# FIGURE 12: COMPRESSION BANDWIDTH-QUALITY TRADEOFF
# ============================================================================

# Actual bandwidth reduction based on serialization format
# INT8: 50% (1 byte per element vs 2 bytes bf16)
# Top-K: indices (int64=8 bytes) + values (bf16=2 bytes) = 10 bytes per kept element
COMPRESSION_BANDWIDTH = {
    ('none', 1.0): 0.0,
    ('int8', 1.0): 50.0,
    ('topk', 0.10): 50.0,
    ('topk', 0.05): 75.0,
    ('topk', 0.01): 95.0,
}

def figure12_compression():
    """Gradient compression bandwidth-quality tradeoff."""
    data_file = DATA_DIR / "compression_rerun_with_best.csv"
    if not data_file.exists():
        print(f"    [SKIP] compression data not found: {data_file}")
        return None

    df = pd.read_csv(data_file)
    fig, ax = plt.subplots(figsize=(8, 6))

    # Get baseline
    baseline = df[df['compression_type'] == 'none'].iloc[0]['best_val_loss']

    compression_order = [
        ('none', 1.0, 'No Compression (bf16)'),
        ('int8', 1.0, 'INT8'),
        ('topk', 0.10, 'Top-K 10%'),
        ('topk', 0.05, 'Top-K 5%'),
        ('topk', 0.01, 'Top-K 1%'),
    ]

    for comp_type, comp_k, label in compression_order:
        mask = (df['compression_type'] == comp_type) & (df['compression_k'] == comp_k)
        row = df[mask]
        if len(row) > 0:
            best_val = row['best_val_loss'].values[0]
            bw_red = COMPRESSION_BANDWIDTH[(comp_type, comp_k)]
            quality_delta = ((best_val - baseline) / baseline) * 100

            if comp_type == 'none':
                color, marker = PASTEL['success'], '^'
            elif comp_type == 'int8':
                color, marker = PASTEL['baseline'], 's'
            else:
                color, marker = PASTEL['lora'], 'o'

            ax.scatter(bw_red, quality_delta, s=300, color=color, marker=marker,
                      edgecolors='#333', linewidth=1.5, zorder=5, label=label)

            # Annotation
            ha = 'right' if bw_red > 90 else 'left'
            offset = (-8, 8) if bw_red > 90 else (8, -15 if comp_type == 'none' or '10%' in label else 8)
            ax.annotate(f"{label}\n(loss={best_val:.3f})", (bw_red, quality_delta),
                       textcoords="offset points", xytext=offset, fontsize=9, ha=ha,
                       bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8, edgecolor='#ccc'))

    # Highlight Top-K 5% as sweet spot
    topk5 = df[(df['compression_type'] == 'topk') & (df['compression_k'] == 0.05)]
    if len(topk5) > 0:
        bw = 75.0
        qd = ((topk5['best_val_loss'].values[0] - baseline) / baseline) * 100
        circle = plt.Circle((bw, qd), radius=4, fill=False, color='#5CA85C', linewidth=2, linestyle='--', zorder=4)
        ax.add_patch(circle)
        ax.annotate('Sweet\nSpot', xy=(bw, qd), xytext=(85, 0.5), fontsize=9, ha='center',
                   arrowprops=dict(arrowstyle='->', color='#666', lw=1.5),
                   bbox=dict(boxstyle='round', facecolor='#e8f4e8', alpha=0.9, edgecolor='#5CA85C'))

    ax.set_xlabel('Bandwidth Reduction (%)', fontsize=12)
    ax.set_ylabel('Quality Degradation vs Baseline (%)', fontsize=12)
    ax.set_title('Gradient Compression: Bandwidth-Quality Tradeoff', fontsize=12)
    ax.set_xlim(-5, 105)
    ax.set_ylim(-0.5, 4.0)
    ax.axhline(y=0, color='#666', linestyle='--', linewidth=1, alpha=0.5, zorder=1)

    plt.tight_layout()
    return fig


# ============================================================================
# SUMMARY TABLE
# ============================================================================

def create_summary_table(df_success: pd.DataFrame):
    """Create LaTeX summary table."""
    table_data = []

    for model in ['llama', 'qwen3']:
        model_data = df_success[df_success['model'] == model]
        for ctype in ['transformer', 'ffn', 'lora']:
            subset = model_data[model_data['connector_type'] == ctype]
            if len(subset) > 0:
                best = subset.loc[subset['best_val_loss'].idxmin()]
                table_data.append({
                    'Model': MODEL_LABELS[model],
                    'Connector': CONNECTOR_LABELS[ctype],
                    'Gap': int(best['skip_distance']) if pd.notna(best['skip_distance']) else '-',
                    'Val Loss': f"{best['best_val_loss']:.3f}",
                    'Time (min)': f"{best['runtime_minutes']:.1f}",
                })

    return pd.DataFrame(table_data)


# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("Creating Publication Figures for Skip Adapters Paper")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    print("\nLoading data...")
    df_all, df_success = load_data()
    histories = load_training_histories()
    print(f"  Total: {len(df_all)}, Successful: {len(df_success)}, Histories: {len(histories)}")

    # Generate figures
    figures = {}

    print("\nGenerating figures...")

    print("  1. Architecture diagram")
    figures['fig1_architecture'] = figure1_architecture()

    print("  2. Skip distance analysis")
    figures['fig2_skip_distance'] = figure2_skip_distance(df_success)

    print("  3. Baseline comparison")
    figures['fig3_baselines'] = figure3_baselines(df_success, df_all)

    print("  4. Cross-architecture validation")
    figures['fig4_cross_arch'] = figure4_cross_architecture(df_success)

    print("  5. Hyperparameter sensitivity")
    figures['fig5_hyperparams'] = figure5_hyperparams(df_success)

    print("  6. Connector count analysis")
    figures['fig6_connectors'] = figure6_connector_count(df_success)

    print("  7. Negative results")
    figures['fig7_negative'] = figure7_negative_results(df_all)

    print("  8. Training curves")
    figures['fig8_training'] = figure8_training_curves(df_success, histories)

    print("  9. Dataset generalization")
    figures['fig9_datasets'] = figure9_dataset_generalization(df_all)

    print("  10. Distributed training analysis")
    figures['fig10_distributed'] = figure10_distributed_training(df_all)

    print("  11. Distributed training efficiency")
    figures['fig11_dist_efficiency'] = figure11_distributed_efficiency(df_all)

    print("  12. Compression tradeoff")
    fig12 = figure12_compression()
    if fig12 is not None:
        figures['fig12_compression'] = fig12

    # Save
    print("\nSaving figures...")
    for name, fig in figures.items():
        png_path = OUTPUT_DIR / f"{name}.png"
        pdf_path = OUTPUT_DIR / f"{name}.pdf"
        fig.savefig(png_path, dpi=300, bbox_inches='tight', facecolor='white')
        fig.savefig(pdf_path, bbox_inches='tight', facecolor='white')
        print(f"  {name}")
        plt.close(fig)

    # Summary table
    print("\nCreating summary table...")
    table = create_summary_table(df_success)
    table.to_csv(OUTPUT_DIR / "summary_table.csv", index=False)
    table.to_latex(OUTPUT_DIR / "summary_table.tex", index=False)
    print("  summary_table.csv/tex")

    print("\n" + "=" * 70)
    print(f"All saved to: {OUTPUT_DIR}")
    print("=" * 70)
    print("\nSummary:")
    print(table.to_string(index=False))


if __name__ == "__main__":
    main()
