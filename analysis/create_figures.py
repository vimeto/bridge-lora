#!/usr/bin/env python3
"""Create analysis figures and tables from WandB experiment data."""

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Configuration
DATA_DIR = Path(__file__).parent / "data"
OUTPUT_DIR = Path(__file__).parent / "figures"

# Style settings
plt.style.use('seaborn-v0_8-whitegrid')
COLORS = {
    'lora': '#1f77b4',
    'ffn': '#ff7f0e',
    'transformer': '#2ca02c',
}
CONNECTOR_LABELS = {
    'lora': 'LoRA',
    'ffn': 'GLU-FFN',
    'transformer': 'Transformer',
}


def load_data():
    """Load experiment data."""
    df = pd.read_csv(DATA_DIR / "runs_summary.csv")

    # Add derived columns
    df['connector_label'] = df['connector_type'].map(CONNECTOR_LABELS)
    df['runtime_minutes'] = df['runtime_seconds'] / 60
    df['wikitext2_delta'] = df['wikitext2_post'] - df['wikitext2_pre']

    return df


def figure1_validation_loss_comparison(df):
    """
    Figure 1: Validation Loss by Connector Type and Skip Distance
    Main result showing which configurations work best.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Grouped bar chart by connector type and skip distance
    ax1 = axes[0]
    uniform = df[df['strategy'] == 'uniform'].copy()

    # Pivot for grouped bar chart
    pivot = uniform.pivot(index='skip_distance', columns='connector_type', values='best_val_loss')
    pivot = pivot[['lora', 'ffn', 'transformer']]  # Order columns

    x = np.arange(len(pivot.index))
    width = 0.25

    for i, (ctype, color) in enumerate(COLORS.items()):
        ax1.bar(x + i*width, pivot[ctype], width, label=CONNECTOR_LABELS[ctype], color=color)

    ax1.set_xlabel('Skip Distance', fontsize=12)
    ax1.set_ylabel('Validation Loss', fontsize=12)
    ax1.set_title('(a) Validation Loss by Skip Distance\n(Uniform Strategy)', fontsize=12)
    ax1.set_xticks(x + width)
    ax1.set_xticklabels([f'Gap {int(sd)}' for sd in pivot.index])
    ax1.legend(title='Connector Type')
    ax1.set_ylim(1.4, 2.3)

    # Right: Comparison of strategies (uniform vs fanin_last)
    ax2 = axes[1]

    # Get gap2 results for fair comparison
    gap2_data = []
    for _, row in df[df['skip_distance'] == 2].iterrows():
        gap2_data.append({
            'Connector': CONNECTOR_LABELS[row['connector_type']],
            'Strategy': 'Uniform' if row['strategy'] == 'uniform' else 'Fan-in Last',
            'Validation Loss': row['best_val_loss']
        })
    gap2_df = pd.DataFrame(gap2_data)

    sns.barplot(data=gap2_df, x='Connector', y='Validation Loss', hue='Strategy',
                palette=['#4c72b0', '#dd8452'], ax=ax2)
    ax2.set_title('(b) Uniform vs Fan-in Last Strategy\n(Skip Distance = 2)', fontsize=12)
    ax2.set_xlabel('Connector Type', fontsize=12)
    ax2.set_ylabel('Validation Loss', fontsize=12)
    ax2.set_ylim(1.4, 2.5)
    ax2.legend(title='Strategy')

    plt.tight_layout()
    return fig


def figure2_training_curves(df):
    """
    Figure 2: Training Loss Curves
    Shows convergence behavior for different configurations.
    """
    histories_dir = DATA_DIR / "histories"

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    # Plot for each connector type
    for ax, ctype in zip(axes, ['lora', 'ffn', 'transformer']):
        uniform = df[(df['connector_type'] == ctype) & (df['strategy'] == 'uniform')]

        for _, row in uniform.iterrows():
            history_file = histories_dir / f"{row['name']}.csv"
            if history_file.exists():
                history = pd.read_csv(history_file)
                if 'train/loss' in history.columns:
                    # Smooth the curve
                    loss = history['train/loss'].dropna()
                    if len(loss) > 0:
                        sd = int(row['skip_distance'])
                        ax.plot(loss.values, label=f'Gap {sd}', alpha=0.8, linewidth=2)

        ax.set_xlabel('Training Step', fontsize=11)
        ax.set_ylabel('Training Loss', fontsize=11)
        ax.set_title(f'{CONNECTOR_LABELS[ctype]}', fontsize=12)
        ax.legend()
        ax.set_ylim(1.0, 4.0)

    fig.suptitle('Training Loss Curves by Connector Type and Skip Distance', fontsize=13, y=1.02)
    plt.tight_layout()
    return fig


def figure3_catastrophic_forgetting(df):
    """
    Figure 3: WikiText2 Performance (Catastrophic Forgetting Analysis)
    Shows pre vs post training WikiText2 performance.
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Filter for rows with wikitext data
    wiki_df = df.dropna(subset=['wikitext2_pre', 'wikitext2_post']).copy()

    # Sort by post-training loss
    wiki_df = wiki_df.sort_values('wikitext2_post')

    # Create grouped bar chart
    x = np.arange(len(wiki_df))
    width = 0.35

    bars1 = ax.bar(x - width/2, wiki_df['wikitext2_pre'], width, label='Pre-Training', color='#7570b3', alpha=0.8)
    bars2 = ax.bar(x + width/2, wiki_df['wikitext2_post'], width, label='Post-Training', color='#1b9e77', alpha=0.8)

    # Add baseline reference line
    ax.axhline(y=wiki_df['wikitext2_pre'].iloc[0], color='red', linestyle='--',
               label='Baseline', alpha=0.5)

    # Customize
    ax.set_xlabel('Experiment', fontsize=12)
    ax.set_ylabel('WikiText-2 Validation Loss', fontsize=12)
    ax.set_title('WikiText-2 Performance Before/After Training\n(Lower is Better, Checking for Catastrophic Forgetting)', fontsize=12)
    ax.set_xticks(x)

    # Create short labels
    labels = []
    for name in wiki_df['name']:
        short = name.replace('_collab', '').replace('_quarter', '').replace('_full', '')
        short = short.replace('glu', 'GLU').replace('lora', 'LoRA').replace('transformer', 'Trans')
        labels.append(short)
    ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)

    ax.legend(loc='upper right')
    ax.set_ylim(2.8, 3.7)

    plt.tight_layout()
    return fig


def figure4_efficiency_tradeoff(df):
    """
    Figure 4: Quality vs Efficiency Trade-off
    Shows validation loss vs training time and memory usage.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: Validation Loss vs Runtime
    ax1 = axes[0]
    for ctype in ['lora', 'ffn', 'transformer']:
        subset = df[df['connector_type'] == ctype]
        ax1.scatter(subset['runtime_minutes'], subset['best_val_loss'],
                   c=COLORS[ctype], label=CONNECTOR_LABELS[ctype], s=100, alpha=0.8)

        # Add labels for each point
        for _, row in subset.iterrows():
            sd = int(row['skip_distance']) if pd.notna(row['skip_distance']) else 'fanin'
            strategy = 'F' if row['strategy'] == 'fanin_last' else ''
            ax1.annotate(f'{sd}{strategy}', (row['runtime_minutes'], row['best_val_loss']),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)

    ax1.set_xlabel('Training Time (minutes)', fontsize=12)
    ax1.set_ylabel('Validation Loss', fontsize=12)
    ax1.set_title('(a) Quality vs Training Time', fontsize=12)
    ax1.legend()

    # Right: Validation Loss vs GPU Memory
    ax2 = axes[1]
    for ctype in ['lora', 'ffn', 'transformer']:
        subset = df[df['connector_type'] == ctype]
        ax2.scatter(subset['gpu_mem_allocated_gb'], subset['best_val_loss'],
                   c=COLORS[ctype], label=CONNECTOR_LABELS[ctype], s=100, alpha=0.8)

        for _, row in subset.iterrows():
            sd = int(row['skip_distance']) if pd.notna(row['skip_distance']) else 'fanin'
            strategy = 'F' if row['strategy'] == 'fanin_last' else ''
            ax2.annotate(f'{sd}{strategy}', (row['gpu_mem_allocated_gb'], row['best_val_loss']),
                        textcoords="offset points", xytext=(5, 5), fontsize=8)

    ax2.set_xlabel('GPU Memory Allocated (GB)', fontsize=12)
    ax2.set_ylabel('Validation Loss', fontsize=12)
    ax2.set_title('(b) Quality vs GPU Memory', fontsize=12)
    ax2.legend()

    plt.tight_layout()
    return fig


def figure5_communication_overhead(df):
    """
    Figure 5: Collaborative Training Communication Analysis
    Shows data transfer and network overhead patterns.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Sort by data transfer
    df_sorted = df.sort_values('collab_bytes_transferred_gb')

    # Left: Data Transfer by configuration
    ax1 = axes[0]
    colors = [COLORS[ct] for ct in df_sorted['connector_type']]
    bars = ax1.barh(range(len(df_sorted)), df_sorted['collab_bytes_transferred_gb'], color=colors)

    # Create short labels
    labels = []
    for name in df_sorted['name']:
        short = name.replace('_collab', '').replace('_quarter', '').replace('_full', '')
        short = short.replace('glu', 'GLU').replace('lora', 'LoRA').replace('transformer', 'Trans')
        labels.append(short)

    ax1.set_yticks(range(len(df_sorted)))
    ax1.set_yticklabels(labels, fontsize=9)
    ax1.set_xlabel('Total Data Transferred (GB)', fontsize=12)
    ax1.set_title('(a) Data Transfer Volume', fontsize=12)

    # Add legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=COLORS[ct], label=CONNECTOR_LABELS[ct])
                      for ct in ['lora', 'ffn', 'transformer']]
    ax1.legend(handles=legend_elements, loc='lower right')

    # Right: Compute vs Network time per step
    ax2 = axes[1]
    for ctype in ['lora', 'ffn', 'transformer']:
        subset = df[df['connector_type'] == ctype]
        ax2.scatter(subset['collab_avg_compute_per_step'],
                   subset['collab_avg_network_per_step'] / 1000,  # Convert to seconds
                   c=COLORS[ctype], label=CONNECTOR_LABELS[ctype], s=100, alpha=0.8)

    ax2.set_xlabel('Avg Compute Time per Step (ms)', fontsize=12)
    ax2.set_ylabel('Avg Network Time per Step (s)', fontsize=12)
    ax2.set_title('(b) Compute vs Network Time', fontsize=12)
    ax2.legend()
    ax2.set_xscale('log')
    ax2.set_yscale('log')

    plt.tight_layout()
    return fig


def create_summary_table(df):
    """Create a summary table of key results."""
    # Select and rename columns for the table
    table_df = df[['name', 'connector_type', 'skip_distance', 'strategy',
                   'best_val_loss', 'wikitext2_post', 'runtime_minutes',
                   'gpu_mem_allocated_gb']].copy()

    table_df.columns = ['Experiment', 'Connector', 'Skip Dist', 'Strategy',
                        'Val Loss', 'WikiText2', 'Time (min)', 'GPU Mem (GB)']

    # Sort by validation loss
    table_df = table_df.sort_values('Val Loss')

    # Round numeric columns
    table_df['Val Loss'] = table_df['Val Loss'].round(4)
    table_df['WikiText2'] = table_df['WikiText2'].round(4)
    table_df['Time (min)'] = table_df['Time (min)'].round(1)
    table_df['GPU Mem (GB)'] = table_df['GPU Mem (GB)'].round(2)

    return table_df


def main():
    print("=" * 60)
    print("Creating Analysis Figures")
    print("=" * 60)

    # Create output directory
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Load data
    print("\nLoading data...")
    df = load_data()
    print(f"Loaded {len(df)} experiments")

    # Create figures
    print("\nGenerating figures...")

    # Figure 1: Main validation loss comparison
    print("  Figure 1: Validation Loss Comparison")
    fig1 = figure1_validation_loss_comparison(df)
    fig1.savefig(OUTPUT_DIR / "fig1_validation_loss.png", dpi=150, bbox_inches='tight')
    fig1.savefig(OUTPUT_DIR / "fig1_validation_loss.pdf", bbox_inches='tight')
    plt.close(fig1)

    # Figure 2: Training curves
    print("  Figure 2: Training Curves")
    fig2 = figure2_training_curves(df)
    fig2.savefig(OUTPUT_DIR / "fig2_training_curves.png", dpi=150, bbox_inches='tight')
    fig2.savefig(OUTPUT_DIR / "fig2_training_curves.pdf", bbox_inches='tight')
    plt.close(fig2)

    # Figure 3: Catastrophic forgetting
    print("  Figure 3: Catastrophic Forgetting Analysis")
    fig3 = figure3_catastrophic_forgetting(df)
    fig3.savefig(OUTPUT_DIR / "fig3_catastrophic_forgetting.png", dpi=150, bbox_inches='tight')
    fig3.savefig(OUTPUT_DIR / "fig3_catastrophic_forgetting.pdf", bbox_inches='tight')
    plt.close(fig3)

    # Figure 4: Efficiency trade-off
    print("  Figure 4: Efficiency Trade-off")
    fig4 = figure4_efficiency_tradeoff(df)
    fig4.savefig(OUTPUT_DIR / "fig4_efficiency_tradeoff.png", dpi=150, bbox_inches='tight')
    fig4.savefig(OUTPUT_DIR / "fig4_efficiency_tradeoff.pdf", bbox_inches='tight')
    plt.close(fig4)

    # Figure 5: Communication overhead
    print("  Figure 5: Communication Overhead")
    fig5 = figure5_communication_overhead(df)
    fig5.savefig(OUTPUT_DIR / "fig5_communication_overhead.png", dpi=150, bbox_inches='tight')
    fig5.savefig(OUTPUT_DIR / "fig5_communication_overhead.pdf", bbox_inches='tight')
    plt.close(fig5)

    # Create summary table
    print("\nCreating summary table...")
    table = create_summary_table(df)
    table.to_csv(OUTPUT_DIR / "summary_table.csv", index=False)
    table.to_latex(OUTPUT_DIR / "summary_table.tex", index=False)

    print("\n" + "=" * 60)
    print("Summary Table (sorted by validation loss)")
    print("=" * 60)
    print(table.to_string(index=False))

    print("\n" + "=" * 60)
    print(f"Figures saved to: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
