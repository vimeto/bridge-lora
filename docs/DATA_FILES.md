# Data Files Documentation

This document describes the purpose and content of all data files in the repository.

## Analysis Data Files

Located in `analysis/data/`:

### Experimental Results

**`runs_full.json`** (68KB)
- Complete experimental results from all WandB runs
- Contains full metadata, hyperparameters, and metrics for each training run
- Used as source data for generating figures and tables
- Fields include: model config, connector type, skip distance, loss values, training metrics

**`runs_summary.csv`** (11KB)
- Condensed summary of experimental results in tabular format
- One row per experiment with key metrics
- Easier to analyze in spreadsheets or pandas
- Columns: run_id, model, connector_type, skip_distance, best_val_loss, params

**`export_runs.csv`** (39KB)
- Filtered experimental runs tagged for export/publication
- Contains runs with complete metrics used in paper figures
- Includes distributed training metadata (edge mode, latency, compression)
- Uses train/loss as fallback when best_val_loss unavailable

**`dataset_runs.json`** (24KB)
- Experimental results grouped by dataset
- Used for dataset comparison analysis (Figure 9)
- Contains runs on: Aya-SFT (multilingual), WikiText-2, C4

### Compression Experiments

**`compression_rerun.csv`**
- Results from compression experiments
- Tests model performance with quantization/compression
- Used for compression analysis figure

**`compression_rerun_with_best.csv`**
- Enhanced compression results including best baseline comparisons
- Shows degradation from compression vs. uncompressed performance

### Training Histories

**`histories/`** directory
- Contains detailed training curves for individual experiments
- Each file: step-by-step loss/metric values during training
- Used for generating training dynamics plots (Figure 8)
- Filenames typically match run IDs from runs_full.json

## Figure Files

Located in `analysis/paper_figures/`:

### Main Paper Figures (PDF + PNG)

**`fig1_architecture.pdf`**
- System architecture diagram showing skip connections
- Illustrates edge-backbone collaborative setup

**`fig2_skip_distance.pdf/.png`**
- Performance vs. skip distance analysis
- Shows optimal skip distances for different connector types

**`fig3_baselines.pdf/.png`**
- Baseline comparison: full model vs. naive skipping vs. skip connectors
- Demonstrates the value of trained connectors

**`fig4_cross_arch.pdf/.png`**
- Cross-architecture generalization results
- Tests connectors trained on one model, evaluated on another

**`fig5_hyperparams.pdf/.png`**
- Hyperparameter sensitivity analysis
- Learning rate, batch size, training steps effects

**`fig6_connectors.pdf`**
- Connector type comparison (LoRA vs. FFN vs. Transformer)
- Parameter-performance tradeoff

**`fig7_negative.pdf/.png`**
- Negative results and failure cases
- Shows when skip connectors don't work well

**`fig8_training.pdf/.png`**
- Training dynamics and convergence
- Loss curves over training steps

**`fig9_datasets.pdf/.png`**
- Dataset comparison results
- Performance across Aya-SFT, WikiText-2, C4

**`fig10_distributed.pdf/.png`**
- Distributed training results
- Edge-backbone collaboration performance

**`fig11_dist_efficiency.pdf/.png`**
- Distributed training efficiency analysis
- Latency vs. accuracy tradeoffs

**`fig12_compression.pdf`**
- Compression experiment results
- Quantization effects on skip connector models

### Additional Analysis Figures

**`fig_compression.pdf`**
- Extended compression analysis

**`fig_connector_count.pdf`**
- Effect of number of skip connectors

**`fig_cross_architecture.pdf`**
- Extended cross-architecture results

**`fig_hyperparams.pdf`**
- Extended hyperparameter analysis

**`fig_latency_tolerance.pdf/.png`**
- Latency tolerance in distributed setup

**`fig_model_gap.pdf`**
- Model size gap analysis

**`fig_skip_distance.pdf`**
- Extended skip distance analysis

## Generated Tables

Located in `analysis/tables/`:

All tables are generated from the data files above using scripts in `analysis/`.

**`table01_overall_summary.tex`** - Overall experimental summary
**`table02_baselines_comparison.tex`** - Baseline vs. skip connectors
**`table03_connector_comparison.tex`** - LoRA vs. FFN vs. Transformer
**`table04_skip_distance_analysis.tex`** - Skip distance effects
**`table05_lora_rank_ablation.tex`** - LoRA rank ablation study
**`table06_transformer_heads_ablation.tex`** - Transformer head count ablation
**`table07_phase2_embedding_privacy.tex`** - Privacy analysis results
**`table08_best_per_category.tex`** - Best configuration per category
**`table09_summary_statistics.tex`** - Statistical summary

## Analysis Scripts

Located in `analysis/`:

**`create_paper_figures.py`** (55KB)
- Main script for generating all paper figures
- Reads data from `analysis/data/`
- Outputs to `analysis/paper_figures/`

**`generate_final_figures.py`** (40KB)
- Alternative figure generation script
- May include final polish and formatting

**`run_analysis.py`** (15KB)
- Orchestrates full analysis pipeline
- Generates both figures and tables

**`figures.py`** (23KB)
- Figure generation utilities and plotting functions

**`tables.py`** (15KB)
- Table generation utilities

**`data_loader.py`** (16KB)
- Functions for loading and preprocessing data files

**`fetch_export_runs.py`** (8KB)
- Fetches runs with 'export' tag from WandB
- Generates `export_runs.csv`

**`fetch_wandb_data.py`** (8KB)
- General WandB data fetching utilities

**`config.py`** (14KB)
- Configuration for analysis pipeline

## Baseline Results

**`baseline_results.json`** (root directory)
- Baseline model performance without skip connectors
- Reference values for comparison in all experiments

## Reproducing Analysis

To regenerate all figures and tables:

```bash
# 1. Ensure data files are present
ls analysis/data/*.json analysis/data/*.csv

# 2. Run analysis
python analysis/run_analysis.py

# 3. Outputs appear in:
#    - analysis/paper_figures/  (figures)
#    - analysis/tables/         (tables)
```

## Data Sources

All experimental data comes from:
- Training runs logged to WandB (now anonymized)
- Experiments conducted on various hardware: HPC clusters, local GPUs, Apple Silicon
- Models: Qwen3-4B (36 layers), Llama-3.2-3B (28 layers)
- Datasets: Aya-SFT (9.8K samples), WikiText-2, C4
