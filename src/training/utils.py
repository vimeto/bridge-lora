"""Training utilities for skip-layer connector training.

This module contains reusable utilities extracted from train.py for better
modularity, testability, and DRY compliance.
"""

import math
import os
from typing import Callable, Optional, TypeVar

import torch
import torch.distributed as dist

# Type for dataset objects
T = TypeVar("T")

# Default effective batch size when not specified
DEFAULT_EFFECTIVE_BATCH_SIZE = 256

# Maximum loss value for perplexity calculation (prevents overflow)
MAX_LOSS_FOR_PPL = 20.0


def is_main_process() -> bool:
    """Check if this is the main process (rank 0) in distributed training."""
    return not dist.is_initialized() or dist.get_rank() == 0


def compute_grad_accum_steps(
    batch_size: int,
    world_size: int,
    effective_batch_size: Optional[int] = None,
    grad_accum_steps: Optional[int] = None,
) -> int:
    """Determine gradient accumulation steps based on config and world size.

    Args:
        batch_size: Per-device batch size
        world_size: Number of distributed processes
        effective_batch_size: Target effective batch size (optional)
        grad_accum_steps: Explicit grad accum steps (optional, takes precedence)

    Returns:
        Number of gradient accumulation steps
    """
    if grad_accum_steps:
        return max(1, grad_accum_steps)

    if effective_batch_size:
        total_batch_size = batch_size * world_size
        return max(1, math.ceil(effective_batch_size / total_batch_size))

    # Default to aiming for DEFAULT_EFFECTIVE_BATCH_SIZE
    total_batch_size = batch_size * world_size
    return max(1, math.ceil(DEFAULT_EFFECTIVE_BATCH_SIZE / total_batch_size))


def compute_perplexity(loss: float) -> float:
    """Compute perplexity from loss, capping to prevent overflow.

    Args:
        loss: Cross-entropy loss value

    Returns:
        Perplexity (exp of capped loss)
    """
    return math.exp(min(loss, MAX_LOSS_FOR_PPL))


def load_dataset_distributed(
    load_fn: Callable[[], T],
    *,
    use_barrier: bool = True,
) -> T:
    """Load a dataset with distributed-aware caching.

    Rank 0 loads first to populate any caches, then other ranks load.
    This prevents race conditions when multiple processes try to download
    or process datasets simultaneously.

    Args:
        load_fn: Function that loads and returns the dataset
        use_barrier: Whether to use distributed barrier (default True)

    Returns:
        The loaded dataset
    """
    if dist.is_initialized():
        if is_main_process():
            dataset = load_fn()
        if use_barrier:
            dist.barrier()
        if not is_main_process():
            dataset = load_fn()
    else:
        dataset = load_fn()
    return dataset


def get_grad_norm(model: torch.nn.Module) -> float:
    """Compute total gradient norm across all parameters.

    Args:
        model: PyTorch model

    Returns:
        L2 norm of all gradients
    """
    total_norm = 0.0
    for p in model.parameters():
        if p.grad is not None:
            param_norm = p.grad.data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5


def get_device_id_for_distributed(local_rank: int) -> int:
    """Get the CUDA device ID for distributed training.

    Handles ROCR_VISIBLE_DEVICES (AMD GPUs on LUMI) where each process
    sees only one GPU as cuda:0.

    Args:
        local_rank: Local rank from distributed setup

    Returns:
        Device ID to use (0 if ROCR_VISIBLE_DEVICES set, else local_rank)
    """
    rocr_visible = os.environ.get("ROCR_VISIBLE_DEVICES")
    if rocr_visible is not None:
        # ROCR_VISIBLE_DEVICES restricts visibility to single GPU
        return 0
    return local_rank


def aggregate_tensor(tensor: torch.Tensor, op: dist.ReduceOp = dist.ReduceOp.SUM) -> torch.Tensor:
    """Aggregate a tensor across all distributed processes.

    Args:
        tensor: Tensor to aggregate
        op: Reduce operation (default SUM)

    Returns:
        Aggregated tensor (in-place modified)
    """
    if dist.is_initialized():
        dist.all_reduce(tensor, op=op)
    return tensor


def safe_divide(numerator: float, denominator: float, default: float = 0.0) -> float:
    """Safely divide two numbers, returning default if denominator is zero.

    Args:
        numerator: Dividend
        denominator: Divisor
        default: Value to return if denominator is zero

    Returns:
        numerator / denominator or default
    """
    if denominator == 0:
        return default
    return numerator / denominator


class MetricsAccumulator:
    """Accumulator for training metrics with distributed support.

    Tracks loss and batch counts, with support for distributed aggregation.
    """

    def __init__(self, device: torch.device):
        """Initialize accumulator.

        Args:
            device: Device to store tensors on
        """
        self.device = device
        self.reset()

    def reset(self):
        """Reset accumulated values."""
        self.total_loss = torch.tensor(0.0, device=self.device)
        self.total_batches = torch.tensor(0, device=self.device)

    def update(self, loss: torch.Tensor, num_batches: int = 1):
        """Update with new loss value.

        Args:
            loss: Loss tensor (will be detached)
            num_batches: Number of batches (default 1)
        """
        self.total_loss += loss.detach()
        self.total_batches += num_batches

    def aggregate(self) -> float:
        """Aggregate across processes and compute average loss.

        Returns:
            Average loss across all processes
        """
        aggregate_tensor(self.total_loss, dist.ReduceOp.SUM)
        aggregate_tensor(self.total_batches, dist.ReduceOp.SUM)
        return safe_divide(
            self.total_loss.item(),
            max(self.total_batches.item(), 1),
        )


# Model name to HuggingFace ID mapping
HF_MODEL_MAPPING = {
    "qwen3": "Qwen/Qwen3-4B",
    "llama": "meta-llama/Llama-3.2-3B",
}


def get_hf_model_id(model_name: str) -> Optional[str]:
    """Get HuggingFace model ID for a model name.

    Args:
        model_name: Short model name (e.g., "qwen3", "llama")

    Returns:
        HuggingFace model ID or None if not found
    """
    return HF_MODEL_MAPPING.get(model_name)
