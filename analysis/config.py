#!/usr/bin/env python3
"""Configuration and constants for the analysis module."""

from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional

# Paths
ANALYSIS_DIR = Path(__file__).parent
DATA_DIR = ANALYSIS_DIR / "data"
FIGURES_DIR = ANALYSIS_DIR / "figures"
TABLES_DIR = ANALYSIS_DIR / "tables"

# WandB Configuration
WANDB_PROJECT = "bridge-lora"
WANDB_TAG = "export"

# Visual Style Configuration
STYLE_CONFIG = {
    "figure.figsize": (12, 6),
    "font.size": 11,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
}

# Color Palettes
CONNECTOR_COLORS = {
    "lora": "#1f77b4",        # Blue
    "ffn": "#ff7f0e",          # Orange
    "transformer": "#2ca02c",  # Green
    "unknown": "#7f7f7f",      # Gray (for baselines)
}

MODEL_COLORS = {
    "qwen3": "#1f77b4",  # Blue
    "llama": "#d62728",  # Red
}

PHASE_COLORS = {
    "phase2": "#9467bd",  # Purple
    "phase3": "#8c564b",  # Brown
    "phase4": "#e377c2",  # Pink
    "phase5": "#17becf",  # Cyan
}

# Labels for display
CONNECTOR_LABELS = {
    "lora": "LoRA",
    "ffn": "GLU-FFN",
    "transformer": "Transformer",
    "unknown": "Baseline",
}

MODEL_LABELS = {
    "qwen3": "Qwen3-4B",
    "llama": "Llama-3.2-3B",
}


@dataclass
class RunMetadata:
    """Metadata for categorizing and filtering runs."""
    phase: str
    model: str
    connector_type: str
    skip_distance: Optional[int]
    research_question: str
    description: str


# Run to Phase Mapping
# This maps run names to their research phases and questions
RUN_PHASE_MAPPING: Dict[str, RunMetadata] = {
    # Phase 2: Embedding/Privacy experiments
    "exp1_transformer_skip_lora_lmhead": RunMetadata(
        phase="phase2", model="qwen3", connector_type="transformer",
        skip_distance=2, research_question="embedding_privacy",
        description="Transformer skip connectors with LoRA on LM head only"
    ),
    "exp2_lora_skip_lora_lmhead": RunMetadata(
        phase="phase2", model="qwen3", connector_type="lora",
        skip_distance=2, research_question="embedding_privacy",
        description="LoRA skip connectors with LoRA on LM head only"
    ),
    "exp3_lora_embed_transformer_skip": RunMetadata(
        phase="phase2", model="qwen3", connector_type="transformer",
        skip_distance=2, research_question="embedding_privacy",
        description="LoRA on embedding with Transformer skip connectors"
    ),
    "exp4_lora_embed_lora_skip": RunMetadata(
        phase="phase2", model="qwen3", connector_type="lora",
        skip_distance=2, research_question="embedding_privacy",
        description="LoRA on embedding with LoRA skip connectors"
    ),
    # Tied LoRA experiments (failed/diverged)
    "exp5_tied_lora_transformer_skip_rank32": RunMetadata(
        phase="phase2", model="qwen3", connector_type="transformer",
        skip_distance=2, research_question="tied_lora",
        description="Tied LoRA with Transformer skip (rank 32) - FAILED"
    ),
    "exp6_tied_lora_transformer_skip_rank64": RunMetadata(
        phase="phase2", model="qwen3", connector_type="transformer",
        skip_distance=2, research_question="tied_lora",
        description="Tied LoRA with Transformer skip (rank 64) - FAILED"
    ),
    "exp7_tied_lora_only_rank32": RunMetadata(
        phase="phase2", model="qwen3", connector_type="lora",
        skip_distance=2, research_question="tied_lora",
        description="Tied LoRA only (rank 32) - FAILED"
    ),
    "exp8_tied_lora_only_rank64": RunMetadata(
        phase="phase2", model="qwen3", connector_type="lora",
        skip_distance=2, research_question="tied_lora",
        description="Tied LoRA only (rank 64) - FAILED"
    ),

    # Phase 3: Baselines
    "baseline_full_finetune": RunMetadata(
        phase="phase3", model="qwen3", connector_type="unknown",
        skip_distance=None, research_question="baselines",
        description="Full fine-tuning baseline (all parameters)"
    ),
    "baseline_lora_all_layers": RunMetadata(
        phase="phase3", model="qwen3", connector_type="unknown",
        skip_distance=None, research_question="baselines",
        description="Standard LoRA on all layers"
    ),
    "baseline_lora_skip_positions_gap2": RunMetadata(
        phase="phase3", model="qwen3", connector_type="unknown",
        skip_distance=2, research_question="baselines",
        description="LoRA only at skip positions (gap 2)"
    ),
    "baseline_lora_skip_positions_gap4": RunMetadata(
        phase="phase3", model="qwen3", connector_type="unknown",
        skip_distance=4, research_question="baselines",
        description="LoRA only at skip positions (gap 4)"
    ),
    "baseline_lora_skip_positions_gap15": RunMetadata(
        phase="phase3", model="qwen3", connector_type="unknown",
        skip_distance=15, research_question="baselines",
        description="LoRA only at skip positions (gap 15)"
    ),

    # Phase 4: Llama experiments
    "llama_lora_gap2": RunMetadata(
        phase="phase4", model="llama", connector_type="lora",
        skip_distance=2, research_question="model_generalization",
        description="LoRA skip connectors on Llama (gap 2)"
    ),
    "llama_lora_gap15": RunMetadata(
        phase="phase4", model="llama", connector_type="lora",
        skip_distance=15, research_question="model_generalization",
        description="LoRA skip connectors on Llama (gap 15)"
    ),
    "llama_ffn_gap2": RunMetadata(
        phase="phase4", model="llama", connector_type="ffn",
        skip_distance=2, research_question="model_generalization",
        description="FFN skip connectors on Llama (gap 2)"
    ),
    "llama_ffn_gap15": RunMetadata(
        phase="phase4", model="llama", connector_type="ffn",
        skip_distance=15, research_question="model_generalization",
        description="FFN skip connectors on Llama (gap 15)"
    ),
    "llama_ffn_full_gap2": RunMetadata(
        phase="phase4", model="llama", connector_type="ffn",
        skip_distance=2, research_question="ffn_hidden_dim",
        description="FFN skip connectors full hidden dim (gap 2)"
    ),
    "llama_ffn_quarter_gap2": RunMetadata(
        phase="phase4", model="llama", connector_type="ffn",
        skip_distance=2, research_question="ffn_hidden_dim",
        description="FFN skip connectors quarter hidden dim (gap 2)"
    ),
    "llama_transformer_gap2": RunMetadata(
        phase="phase4", model="llama", connector_type="transformer",
        skip_distance=2, research_question="model_generalization",
        description="Transformer skip connectors on Llama (gap 2)"
    ),
    "llama_transformer_gap15": RunMetadata(
        phase="phase4", model="llama", connector_type="transformer",
        skip_distance=15, research_question="model_generalization",
        description="Transformer skip connectors on Llama (gap 15)"
    ),
    "llama_lora_all_layers": RunMetadata(
        phase="phase4", model="llama", connector_type="unknown",
        skip_distance=None, research_question="baselines",
        description="Llama LoRA on all layers baseline"
    ),
    "llama_lora_3conn": RunMetadata(
        phase="phase4", model="llama", connector_type="lora",
        skip_distance=None, research_question="connector_count",
        description="Llama with 3 LoRA connectors"
    ),
    "llama_lora_7conn": RunMetadata(
        phase="phase4", model="llama", connector_type="lora",
        skip_distance=None, research_question="connector_count",
        description="Llama with 7 LoRA connectors"
    ),

    # Phase 5: Ablations (partial)
    # Transformer head count ablations
    "llama_trans_4h_gap2": RunMetadata(
        phase="phase5", model="llama", connector_type="transformer",
        skip_distance=2, research_question="transformer_heads",
        description="Transformer with 4 heads (gap 2)"
    ),
    "llama_trans_8h_gap2": RunMetadata(
        phase="phase5", model="llama", connector_type="transformer",
        skip_distance=2, research_question="transformer_heads",
        description="Transformer with 8 heads (gap 2)"
    ),
    "llama_trans_16h_gap2": RunMetadata(
        phase="phase5", model="llama", connector_type="transformer",
        skip_distance=2, research_question="transformer_heads",
        description="Transformer with 16 heads (gap 2)"
    ),
    "qwen3_trans_8h_gap2": RunMetadata(
        phase="phase5", model="qwen3", connector_type="transformer",
        skip_distance=2, research_question="transformer_heads",
        description="Qwen3 Transformer with 8 heads (gap 2)"
    ),
    "qwen3_trans_16h_gap2": RunMetadata(
        phase="phase5", model="qwen3", connector_type="transformer",
        skip_distance=2, research_question="transformer_heads",
        description="Qwen3 Transformer with 16 heads (gap 2)"
    ),

    # LoRA rank ablations
    "llama_lora_rank2_gap2": RunMetadata(
        phase="phase5", model="llama", connector_type="lora",
        skip_distance=2, research_question="lora_rank",
        description="LoRA rank 2 (gap 2)"
    ),
    "llama_lora_rank16_gap2": RunMetadata(
        phase="phase5", model="llama", connector_type="lora",
        skip_distance=2, research_question="lora_rank",
        description="LoRA rank 16 (gap 2)"
    ),
    "qwen3_lora_rank8_gap2": RunMetadata(
        phase="phase5", model="qwen3", connector_type="lora",
        skip_distance=2, research_question="lora_rank",
        description="Qwen3 LoRA rank 8 (gap 2)"
    ),
    "qwen3_lora_rank32_gap2": RunMetadata(
        phase="phase5", model="qwen3", connector_type="lora",
        skip_distance=2, research_question="lora_rank",
        description="Qwen3 LoRA rank 32 (gap 2)"
    ),

    # FFN hidden dim ablations
    "qwen3_ffn_half_gap2": RunMetadata(
        phase="phase5", model="qwen3", connector_type="ffn",
        skip_distance=2, research_question="ffn_hidden_dim",
        description="Qwen3 FFN half hidden dim (gap 2)"
    ),

    # Standard LoRA baselines
    "qwen3_lora_all_rank16": RunMetadata(
        phase="phase5", model="qwen3", connector_type="unknown",
        skip_distance=None, research_question="baselines",
        description="Qwen3 standard LoRA rank 16 on all layers"
    ),
}


# Research questions and their descriptions
RESEARCH_QUESTIONS = {
    "embedding_privacy": {
        "title": "Can we keep embeddings private while still achieving good performance?",
        "description": "Explores whether skip connectors can work without training the embedding layer, "
                      "enabling privacy-preserving collaborative inference.",
        "metrics": ["best_val_loss", "wikitext2_post"],
    },
    "tied_lora": {
        "title": "Can tied (shared) LoRA weights work across layers?",
        "description": "Tests whether sharing LoRA weights across skip connections reduces "
                      "parameters without hurting performance. (FAILED - all diverged)",
        "metrics": ["best_val_loss", "wikitext2_post"],
    },
    "baselines": {
        "title": "How do skip connectors compare to standard fine-tuning approaches?",
        "description": "Compares skip connectors against full fine-tuning and standard LoRA.",
        "metrics": ["best_val_loss", "wikitext2_post", "runtime_seconds"],
    },
    "model_generalization": {
        "title": "Do skip connectors generalize across different model architectures?",
        "description": "Tests whether findings from Qwen3 transfer to Llama-3.2-3B.",
        "metrics": ["best_val_loss", "wikitext2_post"],
    },
    "connector_count": {
        "title": "How does the number of skip connectors affect performance?",
        "description": "Explores the trade-off between connector count and performance.",
        "metrics": ["best_val_loss", "wikitext2_post"],
    },
    "lora_rank": {
        "title": "How does LoRA rank affect skip connector performance?",
        "description": "Tests different LoRA ranks (2, 4, 8, 16, 32) to find optimal balance.",
        "metrics": ["best_val_loss", "wikitext2_post"],
    },
    "transformer_heads": {
        "title": "How does attention head count affect Transformer skip connectors?",
        "description": "Tests different head counts (4, 8, 16) for transformer connectors.",
        "metrics": ["best_val_loss", "wikitext2_post"],
    },
    "ffn_hidden_dim": {
        "title": "How does hidden dimension affect FFN skip connectors?",
        "description": "Tests different hidden dimensions (1/8, 1/4, 1/2, full) for FFN connectors.",
        "metrics": ["best_val_loss", "wikitext2_post"],
    },
}


def get_run_metadata(run_name: str) -> Optional[RunMetadata]:
    """Get metadata for a run by name."""
    return RUN_PHASE_MAPPING.get(run_name)


def get_runs_by_phase(phase: str) -> List[str]:
    """Get all run names for a given phase."""
    return [name for name, meta in RUN_PHASE_MAPPING.items() if meta.phase == phase]


def get_runs_by_question(question: str) -> List[str]:
    """Get all run names for a given research question."""
    return [name for name, meta in RUN_PHASE_MAPPING.items()
            if meta.research_question == question]


def get_runs_by_model(model: str) -> List[str]:
    """Get all run names for a given model."""
    return [name for name, meta in RUN_PHASE_MAPPING.items() if meta.model == model]


def get_runs_by_connector(connector: str) -> List[str]:
    """Get all run names for a given connector type."""
    return [name for name, meta in RUN_PHASE_MAPPING.items()
            if meta.connector_type == connector]
