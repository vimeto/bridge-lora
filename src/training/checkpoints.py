"""Checkpointing utilities for skip-layer connector training."""

import os
import tempfile
from pathlib import Path
from typing import Optional, TYPE_CHECKING

import torch

from .utils import is_main_process

if TYPE_CHECKING:
    from src.config import ExperimentConfig


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    step: int,
    config: "ExperimentConfig",
    final: bool = False,
) -> Optional[Path]:
    """Save training checkpoint safely with atomic write.

    Only saves trainable parameters (connectors) to minimize checkpoint size.
    Uses atomic write (temp file + rename) to prevent corruption.

    Args:
        model: Model to save (may be wrapped in DDP)
        optimizer: Optimizer state
        scheduler: LR scheduler state
        step: Current training step
        config: Experiment configuration
        final: Whether this is the final checkpoint

    Returns:
        Path to saved checkpoint, or None if not main process or save failed
    """
    if not is_main_process():
        return None

    save_dir = Path(config.logging.save_dir)

    # If HF_SCRATCH_DIR is set and save_dir is relative, prepend it
    scratch_dir = os.environ.get("HF_SCRATCH_DIR")
    if scratch_dir and not save_dir.is_absolute():
        save_dir = Path(scratch_dir) / save_dir

    save_dir.mkdir(parents=True, exist_ok=True)

    if final:
        checkpoint_path = save_dir / "final.pt"
    else:
        checkpoint_path = save_dir / f"step_{step}.pt"

    # Unwrap DDP
    model_to_save = model.module if hasattr(model, "module") else model

    # Save only trainable parameters (connectors)
    trainable_state_dict = {
        name: param
        for name, param in model_to_save.named_parameters()
        if param.requires_grad
    }

    checkpoint = {
        "step": step,
        "model_state_dict": trainable_state_dict,
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "config": config,
    }

    # Atomic save: write to temp file then rename
    tmp_path = None
    try:
        # Create a temp file in the same directory to ensure atomic rename works
        with tempfile.NamedTemporaryFile(
            delete=False, dir=save_dir, suffix=".tmp"
        ) as tmp_file:
            torch.save(checkpoint, tmp_file.name)
            tmp_path = tmp_file.name

        # Rename to final path
        os.replace(tmp_path, checkpoint_path)
        print(f"✓ Checkpoint saved to {checkpoint_path}")
        return checkpoint_path
    except Exception as e:
        print(f"Error saving checkpoint: {e}")
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)
        return None


def load_checkpoint(
    checkpoint_path: str,
    model,
    optimizer=None,
    scheduler=None,
    device: torch.device = None,
):
    """Load a training checkpoint.

    Args:
        checkpoint_path: Path to checkpoint file
        model: Model to load weights into (may be wrapped in DDP)
        optimizer: Optimizer to restore state (optional)
        scheduler: Scheduler to restore state (optional)
        device: Device to map tensors to

    Returns:
        Tuple of (step, config) from checkpoint
    """
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Unwrap DDP
    model_to_load = model.module if hasattr(model, "module") else model

    # Load trainable parameters
    missing, unexpected = model_to_load.load_state_dict(
        checkpoint["model_state_dict"], strict=False
    )

    if is_main_process():
        if missing:
            print(f"Warning: Missing keys when loading checkpoint: {missing[:5]}...")
        if unexpected:
            print(f"Warning: Unexpected keys in checkpoint: {unexpected[:5]}...")

    if optimizer is not None and "optimizer_state_dict" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])

    if scheduler is not None and "scheduler_state_dict" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state_dict"])

    step = checkpoint.get("step", 0)
    config = checkpoint.get("config")

    if is_main_process():
        print(f"✓ Loaded checkpoint from step {step}")

    return step, config
