"""Unified WandB setup for all training modes.

This module provides a single source of truth for WandB initialization
across all training scripts (centralized, server mode, edge mode).
"""

from typing import Any, Optional

import torch
import torch.distributed as dist

# Optional WandB import with validation
WANDB_AVAILABLE = False
try:
    import wandb

    # Verify wandb is actually functional (not a stub or broken install)
    if hasattr(wandb, "init") and callable(wandb.init):
        WANDB_AVAILABLE = True
except ImportError:
    pass


def is_wandb_available() -> bool:
    """Check if WandB is available and functional."""
    return WANDB_AVAILABLE


def setup_wandb(
    config: Any,
    mode: str = "centralized",
    disabled: bool = False,
    name_suffix: Optional[str] = None,
) -> Optional[Any]:
    """Initialize WandB logging.

    This is the unified WandB setup function that should be used by all
    training scripts. It handles rank checking, config extraction, and
    mode-specific tags.

    Args:
        config: ExperimentConfig object with logging/training settings
        mode: Training mode - one of:
            - "centralized": DDP training with skip connectors
            - "server_mode": Distributed with adapters on edge, loss on server
            - "edge_mode": Distributed with frozen backbone on server
        disabled: Whether to disable WandB logging
        name_suffix: Optional suffix to append to experiment name

    Returns:
        wandb module if initialized successfully, None otherwise

    Example:
        >>> from src.utils.wandb_setup import setup_wandb
        >>> wb = setup_wandb(config, mode="edge_mode")
        >>> if wb:
        ...     wb.log({"loss": 0.5})
    """
    if not WANDB_AVAILABLE or disabled:
        return None

    # Only rank 0 should log to wandb
    if dist.is_initialized() and dist.get_rank() != 0:
        return None

    # Check if wandb is enabled in config
    if not config.logging.use_wandb:
        return None

    try:
        # Build base config dict
        wandb_config = {
            "model": config.model.name,
            "training_mode": mode,
            "learning_rate": config.training.learning_rate,
            "batch_size": config.training.batch_size,
            "epochs": config.training.epochs,
            "max_steps": config.training.max_steps,
            "dataset": config.data.dataset,
        }

        # Add world size if distributed
        if dist.is_initialized():
            wandb_config["world_size"] = dist.get_world_size()
        else:
            wandb_config["world_size"] = 1

        # Build tags based on mode
        tags = [config.model.name, mode]

        # Add mode-specific config
        training_mode = getattr(config.training, "mode", "skip_connectors")

        if training_mode == "skip_connectors" or mode in ("server_mode", "edge_mode"):
            wandb_config["connector_type"] = config.connectors.type
            wandb_config["skip_distance"] = config.connectors.skip_distance
            tags.append(config.connectors.type)

            # Add connector-specific config
            connector_cfg = config.connectors.config
            if connector_cfg is not None:
                if hasattr(connector_cfg, "rank"):
                    wandb_config["connector_rank"] = connector_cfg.rank
                if hasattr(connector_cfg, "alpha"):
                    wandb_config["connector_alpha"] = connector_cfg.alpha

        elif training_mode == "full_finetune":
            gc_cfg = config.training.gradient_checkpointing
            wandb_config["gradient_checkpointing"] = gc_cfg.enabled
            wandb_config["checkpoint_every_n_layers"] = gc_cfg.checkpoint_every_n_layers
            tags.extend(["full_finetune", "baseline"])

        elif training_mode in ("lora_all_layers", "lora_skip_positions"):
            lora_cfg = config.training.lora_config
            wandb_config["lora_rank"] = lora_cfg.rank
            wandb_config["lora_alpha"] = lora_cfg.alpha
            wandb_config["lora_target_modules"] = lora_cfg.target_modules
            if training_mode == "lora_skip_positions":
                wandb_config["skip_distance"] = config.connectors.skip_distance
            tags.extend([training_mode, "baseline"])

        # Add distributed-specific info
        if mode in ("server_mode", "edge_mode"):
            dist_cfg = config.collaborative.distributed
            wandb_config["async_mode"] = getattr(dist_cfg, "async_mode", False)
            wandb_config["added_latency_ms"] = dist_cfg.added_latency_ms
            tags.append("distributed")

        # Build experiment name
        experiment_name = config.logging.experiment_name
        if name_suffix:
            experiment_name = f"{experiment_name}_{name_suffix}"

        wandb.init(
            project=config.logging.wandb_project,
            name=experiment_name,
            config=wandb_config,
            tags=tags,
        )
        return wandb

    except Exception as e:
        print(f"Warning: Failed to initialize wandb: {e}. Continuing without wandb.")
        return None


def log_metrics(
    wb: Optional[Any],
    metrics: dict,
    step: int,
    prefix: str = "",
) -> None:
    """Log metrics to WandB if available.

    Args:
        wb: WandB module (or None if disabled)
        metrics: Dict of metric name -> value
        step: Current training step
        prefix: Optional prefix for metric names (e.g., "train/", "val/")
    """
    if wb is None:
        return

    if prefix:
        metrics = {f"{prefix}{k}": v for k, v in metrics.items()}

    wandb.log(metrics, step=step)


def log_gpu_memory(wb: Optional[Any], device: torch.device, step: int) -> None:
    """Log GPU memory usage to WandB.

    Args:
        wb: WandB module (or None if disabled)
        device: CUDA device to check
        step: Current training step
    """
    if wb is None or not torch.cuda.is_available():
        return

    mem_allocated = torch.cuda.memory_allocated(device) / 1024**3
    mem_reserved = torch.cuda.memory_reserved(device) / 1024**3

    wandb.log(
        {
            "system/gpu_mem_allocated_gb": mem_allocated,
            "system/gpu_mem_reserved_gb": mem_reserved,
        },
        step=step,
    )


def finish_wandb(wb: Optional[Any]) -> None:
    """Finish WandB run if active.

    Args:
        wb: WandB module (or None if disabled)
    """
    if wb is not None:
        wandb.finish()


__all__ = [
    "WANDB_AVAILABLE",
    "is_wandb_available",
    "setup_wandb",
    "log_metrics",
    "log_gpu_memory",
    "finish_wandb",
]
