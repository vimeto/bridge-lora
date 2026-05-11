"""Evaluation module for benchmarking skip-layer connector models."""

from .perplexity import (
    compute_perplexity,
    compute_perplexity_sliding_window,
    evaluate_perplexity_on_dataset,
)
from .deepeval_wrapper import BridgeLoRAModel

__all__ = [
    "compute_perplexity",
    "compute_perplexity_sliding_window",
    "evaluate_perplexity_on_dataset",
    "BridgeLoRAModel",
]
