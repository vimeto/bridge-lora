"""
BridgeLoRA Experiment Analysis Module.

This module provides tools for analyzing WandB experiment data from the
BridgeLoRA research project.

Usage:
    python analysis/run_analysis.py  # Run full analysis

Modules:
    - config: Configuration and constants
    - data_loader: WandB data loading and preprocessing
    - figures: Figure generation
    - tables: Table generation
    - run_analysis: Main analysis script
"""

from analysis.config import (
    WANDB_PROJECT,
    WANDB_TAG,
    CONNECTOR_COLORS,
    MODEL_COLORS,
    CONNECTOR_LABELS,
    MODEL_LABELS,
    get_run_metadata,
    get_runs_by_phase,
    get_runs_by_question,
)

from analysis.data_loader import (
    ExperimentDataLoader,
    ExperimentRun,
    load_experiment_data,
    get_summary_statistics,
)

__all__ = [
    # Config
    "WANDB_PROJECT",
    "WANDB_TAG",
    "CONNECTOR_COLORS",
    "MODEL_COLORS",
    "CONNECTOR_LABELS",
    "MODEL_LABELS",
    "get_run_metadata",
    "get_runs_by_phase",
    "get_runs_by_question",
    # Data loading
    "ExperimentDataLoader",
    "ExperimentRun",
    "load_experiment_data",
    "get_summary_statistics",
]
