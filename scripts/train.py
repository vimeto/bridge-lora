"""Training script with YAML config support for skip-layer connectors."""

import argparse
import os
import sys
import signal
from contextlib import nullcontext
from pathlib import Path
import torch
import torch.nn as nn
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, ConstantLR
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
import math
import time
from typing import Dict, Optional, Tuple

# Global flag for graceful shutdown on SLURM preemption (SIGTERM)
_SHUTDOWN_REQUESTED = False
_CHECKPOINT_STATE = None  # Will hold (model, optimizer, scheduler, step, config) for emergency save


def _signal_handler(signum, frame):
    """Handle SIGTERM for graceful shutdown on SLURM preemption."""
    global _SHUTDOWN_REQUESTED
    _SHUTDOWN_REQUESTED = True
    if is_main_process():
        print(f"\n⚠️  Received signal {signum} (SIGTERM). Will save checkpoint and exit gracefully...")


def setup_signal_handlers():
    """Setup signal handlers for graceful preemption handling."""
    signal.signal(signal.SIGTERM, _signal_handler)
    # Also handle SIGUSR1 which SLURM sometimes uses
    if hasattr(signal, 'SIGUSR1'):
        signal.signal(signal.SIGUSR1, _signal_handler)

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.hf_cache import configure_hf_cache

# Configure cache BEFORE importing transformers
if os.environ.get("HF_SCRATCH_DIR"):
    configure_hf_cache(os.environ.get("HF_SCRATCH_DIR"))

from transformers import AutoTokenizer, AutoModelForCausalLM

from src.config import load_config, print_config, ExperimentConfig, TrainingMode
from src.models.config import Qwen3Config, LlamaConfig
from src.models.skip_qwen3 import SkipQwen3ForCausalLM
from src.models.skip_llama import SkipLlamaForCausalLM
from src.models.collaborative_skip import (
    CollaborativeSkipQwen3ForCausalLM,
    CollaborativeSkipLlamaForCausalLM,
)
from src.models.baseline_models import (
    FullFinetuneQwen3ForCausalLM,
    FullFinetuneLlamaForCausalLM,
    LoRAAllLayersQwen3ForCausalLM,
    LoRAAllLayersLlamaForCausalLM,
    LoRASkipPositionsQwen3ForCausalLM,
    LoRASkipPositionsLlamaForCausalLM,
)
from src.models.base import enable_gradient_checkpointing
from src.connectors.factory import create_connector
from src.collaborative import LayerSplitConfig, CommunicationTracker
from src.data.sft_loaders import load_aya_sft_train_val, SFTDataCollator
from src.data.loaders import load_wikitext_dataset, create_dataloader
from src.utils.device import get_device
from src.training import (
    compute_grad_accum_steps,
    compute_perplexity,
    evaluate,
    evaluate_reference,
    get_device_id_for_distributed,
    get_grad_norm,
    get_hf_model_id,
    is_main_process as is_main,
    load_dataset_distributed,
    save_checkpoint,
)

# Optional WandB import - check that it's actually functional
WANDB_AVAILABLE = False
try:
    import wandb
    # Verify wandb is actually functional (not a stub or broken install)
    if hasattr(wandb, 'init') and callable(wandb.init):
        WANDB_AVAILABLE = True
    else:
        print("Warning: wandb module found but not functional (missing init). Disabling wandb.")
except ImportError:
    print("Warning: wandb not available. Install with: pip install wandb")


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train skip-layer connectors")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable WandB logging even if available",
    )
    parser.add_argument(
        "--local-rank",
        type=int,
        default=int(os.environ.get("LOCAL_RANK", -1)),
        help="Local rank for distributed training",
    )
    return parser.parse_args()


def is_main_process():
    """Check if this is the main process (rank 0)."""
    return is_main()


def setup_distributed():
    """Initialize distributed training.

    Returns:
        Tuple of (is_distributed, local_rank, device_id)
        - is_distributed: True if distributed training is enabled
        - local_rank: The local rank (0-7 for 8 GPUs per node)
        - device_id: The CUDA device ID to use (0 when ROCR_VISIBLE_DEVICES is set)
    """
    if int(os.environ.get("RANK", -1)) != -1:
        # Use NCCL backend (works for both NVIDIA CUDA and AMD ROCm via RCCL)
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        device_id = get_device_id_for_distributed(local_rank)

        torch.cuda.set_device(device_id)

        # Log from all ranks to help debug GPU visibility issues
        rocr_visible = os.environ.get("ROCR_VISIBLE_DEVICES")
        print(f"[Rank {os.environ.get('RANK')}] Distributed setup: "
              f"LOCAL_RANK={local_rank}, WORLD_SIZE={os.environ.get('WORLD_SIZE')}, "
              f"ROCR_VISIBLE_DEVICES={rocr_visible}, device_id={device_id}, "
              f"torch.cuda.device_count()={torch.cuda.device_count()}")
        return True, local_rank, device_id
    return False, 0, 0


def cleanup_distributed():
    """Clean up distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def get_torch_dtype(precision: str) -> torch.dtype:
    """Convert precision string to torch dtype.

    Args:
        precision: One of 'fp32', 'fp16', 'bf16'

    Returns:
        Corresponding torch dtype
    """
    dtype_map = {
        "fp32": torch.float32,
        "fp16": torch.float16,
        "bf16": torch.bfloat16,
    }
    if precision not in dtype_map:
        raise ValueError(f"Unknown precision: {precision}. Must be one of: {list(dtype_map.keys())}")
    return dtype_map[precision]


def get_autocast_dtype(precision: str) -> Optional[torch.dtype]:
    """Get the dtype for autocast based on precision setting.

    For fp32, returns None (no autocast).
    For fp16/bf16, returns the corresponding dtype.

    Args:
        precision: One of 'fp32', 'fp16', 'bf16'

    Returns:
        torch.dtype for autocast, or None for fp32
    """
    if precision == "fp32":
        return None
    return get_torch_dtype(precision)


def setup_mixed_precision(config: ExperimentConfig, device: torch.device) -> Tuple[Optional[GradScaler], bool]:
    """Setup mixed precision training components.

    Args:
        config: Experiment configuration
        device: Target device

    Returns:
        Tuple of (GradScaler or None, use_autocast bool)

    Notes:
        - For fp32: No scaler, no autocast
        - For bf16: No scaler needed (bf16 has good dynamic range), use autocast
        - For fp16: GradScaler required to prevent underflow, use autocast
    """
    precision = config.hardware.precision
    use_autocast = precision in ("fp16", "bf16")

    # GradScaler is only needed for fp16 (bf16 has sufficient dynamic range)
    # Also only works on CUDA
    if precision == "fp16" and device.type == "cuda":
        scaler = GradScaler()
        if is_main_process():
            print(f"Mixed precision: fp16 with GradScaler enabled")
    else:
        scaler = None
        if is_main_process():
            if precision == "bf16":
                print(f"Mixed precision: bf16 (no GradScaler needed)")
            elif precision == "fp32":
                print(f"Precision: fp32 (full precision, no autocast)")
            elif precision == "fp16" and device.type != "cuda":
                print(f"Warning: fp16 requested but device is {device.type}, GradScaler disabled")

    return scaler, use_autocast


def _compute_grad_accum_steps(config: ExperimentConfig, world_size: int) -> int:
    """Determine grad accumulation steps based on config and world size."""
    return compute_grad_accum_steps(
        batch_size=config.training.batch_size,
        world_size=world_size,
        effective_batch_size=config.training.effective_batch_size,
        grad_accum_steps=config.training.grad_accum_steps,
    )


def maybe_compile(model: nn.Module, enabled: bool) -> nn.Module:
    """Optionally torch.compile the model."""
    if not enabled or os.environ.get("DISABLE_TORCH_COMPILE") == "1":
        return model
    try:
        return torch.compile(model)
    except Exception as exc:
        if is_main_process():
            print(f"Warning: torch.compile failed ({exc}); continuing without compile.")
        return model


def setup_wandb(config: ExperimentConfig, disabled: bool = False):
    """Initialize WandB logging."""
    if not WANDB_AVAILABLE or disabled or not is_main_process():
        return None

    # Check if wandb is enabled in config
    if not config.logging.use_wandb:
        return None

    try:
        # Build config dict based on training mode
        training_mode = config.training.mode
        wandb_config = {
            "model": config.model.name,
            "training_mode": training_mode,
            "learning_rate": config.training.learning_rate,
            "batch_size": config.training.batch_size,
            "epochs": config.training.epochs,
            "dataset": config.data.dataset,
            "world_size": dist.get_world_size() if dist.is_initialized() else 1,
        }

        # Add mode-specific config
        if training_mode == "skip_connectors":
            wandb_config["connector_type"] = config.connectors.type
            wandb_config["skip_distance"] = config.connectors.skip_distance
            tags = [config.connectors.type, config.model.name, "skip_connectors"]
        elif training_mode == "full_finetune":
            gc_cfg = config.training.gradient_checkpointing
            wandb_config["gradient_checkpointing"] = gc_cfg.enabled
            wandb_config["checkpoint_every_n_layers"] = gc_cfg.checkpoint_every_n_layers
            tags = [config.model.name, "full_finetune", "baseline"]
        elif training_mode in ["lora_all_layers", "lora_skip_positions"]:
            lora_cfg = config.training.lora_config
            wandb_config["lora_rank"] = lora_cfg.rank
            wandb_config["lora_alpha"] = lora_cfg.alpha
            wandb_config["lora_target_modules"] = lora_cfg.target_modules
            if training_mode == "lora_skip_positions":
                wandb_config["skip_distance"] = config.connectors.skip_distance
            tags = [config.model.name, training_mode, "baseline"]
        else:
            tags = [config.model.name]

        wandb.init(
            project=config.logging.wandb_project,
            name=config.logging.experiment_name,
            config=wandb_config,
            tags=tags,
        )
        return wandb
    except Exception as e:
        print(f"Warning: Failed to initialize wandb: {e}. Continuing without wandb.")
        return None


# ==============================================================================
# Pretrained Weight Loading (Distributed-Safe)
# ==============================================================================
#
# In distributed training, concurrent file reads from Lustre can cause deadlocks.
# Solution: Only rank 0 reads from disk, then broadcasts to other ranks.
# ==============================================================================

# HuggingFace model ID mapping
HF_MODEL_MAPPING = {
    "qwen3": "Qwen/Qwen3-4B",
    "llama": "meta-llama/Llama-3.2-3B",
}

# Attention projection names that may be LoRA-wrapped
LORA_ATTENTION_PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def _load_state_dict_from_safetensors(
    model_name: str,
    target_dtype: Optional[torch.dtype] = None,
) -> Dict[str, torch.Tensor]:
    """Load state dict from HuggingFace safetensors files.

    This function reads model weights from disk. In distributed training,
    it should only be called by rank 0 to avoid filesystem contention.

    Args:
        model_name: Name of the model ('qwen3' or 'llama')
        target_dtype: Optional dtype to convert weights to (e.g., torch.bfloat16)

    Returns:
        State dict with weights loaded from safetensors files

    Raises:
        ValueError: If model_name is not recognized
        FileNotFoundError: If safetensors files are not found
    """
    from safetensors import safe_open
    from huggingface_hub import snapshot_download
    import glob

    hf_model_id = HF_MODEL_MAPPING.get(model_name)
    if not hf_model_id:
        raise ValueError(f"Unknown model: {model_name}. Valid options: {list(HF_MODEL_MAPPING.keys())}")

    print(f"  Loading safetensors from: {hf_model_id}")

    # Get path to cached model files
    model_path = snapshot_download(
        hf_model_id,
        local_files_only=True,
        allow_patterns=["*.safetensors", "*.json"],
    )
    print(f"  Model path: {model_path}")

    # Find safetensors files
    safetensor_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if not safetensor_files:
        raise FileNotFoundError(f"No safetensors files found in {model_path}")
    print(f"  Found {len(safetensor_files)} safetensors file(s)")

    # Load tensors from all safetensors files
    state_dict = {}
    for sf_file in safetensor_files:
        with safe_open(sf_file, framework="pt", device="cpu") as f:
            for key in f.keys():
                # Remove "model." prefix if present (HuggingFace format)
                clean_key = key[6:] if key.startswith("model.") else key
                tensor = f.get_tensor(key)

                # Convert dtype if specified
                if target_dtype is not None and tensor.is_floating_point():
                    tensor = tensor.to(target_dtype)

                state_dict[clean_key] = tensor

    print(f"  Loaded {len(state_dict)} tensors from safetensors")
    return state_dict


def _add_lora_key_variants(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    """Add LoRA-compatible key variants to state dict.

    When a linear layer is wrapped with LoRA, the original weights are stored
    under a different key (e.g., q_proj.weight -> q_proj.frozen_linear.weight).
    This function adds both key variants so load_state_dict works regardless
    of whether the target model uses LoRA or not.

    Args:
        state_dict: Original state dict from HuggingFace

    Returns:
        State dict with additional LoRA-wrapped key variants
    """
    augmented_dict = {}
    remapped_count = 0

    for key, tensor in state_dict.items():
        # Always include the original key
        augmented_dict[key] = tensor

        # For attention projections, also add the LoRA-wrapped variant
        for proj in LORA_ATTENTION_PROJECTIONS:
            if f".{proj}.weight" in key:
                lora_key = key.replace(f".{proj}.weight", f".{proj}.frozen_linear.weight")
                augmented_dict[lora_key] = tensor
                remapped_count += 1
                break

    if remapped_count > 0:
        print(f"  Added {remapped_count} LoRA-wrapped key variants for attention projections")

    return augmented_dict


def _broadcast_state_dict(
    state_dict: Optional[Dict[str, torch.Tensor]],
    src: int = 0,
) -> Dict[str, torch.Tensor]:
    """Broadcast state dict from source rank to all other ranks.

    Uses torch.distributed.broadcast_object_list to efficiently distribute
    the state dict across all processes. This avoids filesystem contention
    by having only one rank read from disk.

    Args:
        state_dict: State dict (only needs to be valid on src rank)
        src: Source rank to broadcast from (default: 0)

    Returns:
        State dict (valid on all ranks after broadcast)
    """
    object_list = [state_dict]
    dist.broadcast_object_list(object_list, src=src)
    return object_list[0]


def load_pretrained_weights(
    model,
    model_name: str,
    device,
    target_dtype: Optional[torch.dtype] = None,
):
    """Load pretrained weights from HuggingFace into custom model.

    In distributed training, only rank 0 reads from disk to avoid Lustre
    filesystem contention. Weights are then broadcast to all other ranks
    via the high-speed interconnect.

    Args:
        model: The model to load weights into
        model_name: Name of the model ('qwen3' or 'llama')
        device: Target device (unused, kept for API compatibility)
        target_dtype: Optional dtype to convert weights to (e.g., torch.bfloat16)

    Returns:
        Model with pretrained weights loaded
    """
    is_distributed = dist.is_initialized() if dist.is_available() else False

    if is_main_process():
        dtype_str = str(target_dtype).replace("torch.", "") if target_dtype else "original"
        print(f"\nLoading pretrained weights from {model_name} (dtype: {dtype_str})...")

    # Check if model is supported
    if model_name not in HF_MODEL_MAPPING:
        if is_main_process():
            print(f"Warning: No HuggingFace model mapping for {model_name}, skipping weight loading")
        return model

    try:
        # === DISTRIBUTED WEIGHT LOADING ===
        # Only rank 0 reads from disk to avoid Lustre filesystem contention.
        # State dict is then broadcast to all ranks via high-speed interconnect.

        if is_distributed:
            if is_main_process():
                print("  [Distributed] Rank 0 loading weights from disk...")
                state_dict = _load_state_dict_from_safetensors(model_name, target_dtype)
                state_dict = _add_lora_key_variants(state_dict)
            else:
                state_dict = None

            # Synchronize: broadcast state dict from rank 0 to all ranks
            if is_main_process():
                print("  [Distributed] Broadcasting weights to all ranks...")
            state_dict = _broadcast_state_dict(state_dict, src=0)
            if is_main_process():
                print("  [Distributed] Broadcast complete")
        else:
            # Non-distributed: just load directly
            state_dict = _load_state_dict_from_safetensors(model_name, target_dtype)
            state_dict = _add_lora_key_variants(state_dict)

        # === LOAD INTO MODEL ===
        # Access the underlying model (handles DDP wrapping)
        model_to_load = model.module.model if hasattr(model, "module") else model.model

        # Load with strict=False to allow LoRA/connector parameters to be missing
        missing_keys, unexpected_keys = model_to_load.load_state_dict(state_dict, strict=False)

        # Filter out expected missing/unexpected keys
        # - lora/connector: LoRA adapters and skip connectors (expected missing)
        # - frozen_linear: LoRA-remapped key variants that weren't used (expected unexpected)
        lora_connector_patterns = ["lora", "connector", "frozen_linear"]
        actual_missing = [k for k in missing_keys if not any(p in k for p in lora_connector_patterns)]
        actual_unexpected = [k for k in unexpected_keys if not any(p in k for p in lora_connector_patterns)]

        if is_main_process():
            if actual_missing:
                print(f"  Warning: Missing keys (not LoRA/connector): {actual_missing[:5]}...")
            if actual_unexpected:
                print(f"  Warning: Unexpected keys: {actual_unexpected[:5]}...")
            print("✓ Pretrained weights loaded successfully")

        # Clean up to free memory
        del state_dict
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    except Exception as e:
        if is_main_process():
            print(f"Warning: Failed to load pretrained weights: {e}")
            import traceback
            traceback.print_exc()
            print("Continuing with random initialization...")

    return model


def setup_baseline_model(config: ExperimentConfig, device):
    """Initialize baseline model (full finetune, lora_all_layers, or lora_skip_positions).

    This function handles the baseline training modes that don't use skip connectors.
    """
    training_mode = config.training.mode
    model_name = config.model.name
    precision = config.hardware.precision

    # Get target dtype for model parameters
    target_dtype = get_torch_dtype(precision)

    if is_main_process():
        print("\n" + "="*80)
        print("BASELINE MODEL SETUP")
        print("="*80)
        print(f"Training mode: {training_mode}")
        print(f"Model: {model_name}")
        print(f"Precision: {precision} ({target_dtype})")

    # Get model config
    if model_name == "qwen3":
        model_config = Qwen3Config()
        tokenizer_name = "Qwen/Qwen3-4B"
    elif model_name == "llama":
        model_config = LlamaConfig()
        tokenizer_name = "meta-llama/Llama-3.2-3B"
    else:
        raise ValueError(f"Unknown model: {model_name}")

    # Create model based on training mode
    if training_mode == "full_finetune":
        gc_config = config.training.gradient_checkpointing
        if is_main_process():
            print(f"\nFull fine-tuning mode:")
            print(f"  Gradient checkpointing: {gc_config.enabled}")
            if gc_config.enabled:
                print(f"  Checkpoint every N layers: {gc_config.checkpoint_every_n_layers or 'all'}")

        if model_name == "qwen3":
            model = FullFinetuneQwen3ForCausalLM(
                config=model_config,
                gradient_checkpointing=gc_config.enabled,
                checkpoint_every_n_layers=gc_config.checkpoint_every_n_layers,
            )
        else:
            model = FullFinetuneLlamaForCausalLM(
                config=model_config,
                gradient_checkpointing=gc_config.enabled,
                checkpoint_every_n_layers=gc_config.checkpoint_every_n_layers,
            )

    elif training_mode == "lora_all_layers":
        lora_config = config.training.lora_config
        if is_main_process():
            print(f"\nLoRA all layers mode:")
            print(f"  Rank: {lora_config.rank}")
            print(f"  Alpha: {lora_config.alpha}")
            print(f"  Dropout: {lora_config.dropout}")
            print(f"  Target modules: {lora_config.target_modules}")

        if model_name == "qwen3":
            model = LoRAAllLayersQwen3ForCausalLM(
                config=model_config,
                rank=lora_config.rank,
                alpha=lora_config.alpha,
                dropout=lora_config.dropout,
                target_modules=lora_config.target_modules,
            )
        else:
            model = LoRAAllLayersLlamaForCausalLM(
                config=model_config,
                rank=lora_config.rank,
                alpha=lora_config.alpha,
                dropout=lora_config.dropout,
                target_modules=lora_config.target_modules,
            )

    elif training_mode == "lora_skip_positions":
        lora_config = config.training.lora_config
        skip_distance = config.connectors.skip_distance
        if is_main_process():
            print(f"\nLoRA at skip positions mode:")
            print(f"  Skip distance: {skip_distance}")
            print(f"  Rank: {lora_config.rank}")
            print(f"  Alpha: {lora_config.alpha}")
            print(f"  Dropout: {lora_config.dropout}")
            print(f"  Target modules: {lora_config.target_modules}")

        if model_name == "qwen3":
            model = LoRASkipPositionsQwen3ForCausalLM(
                config=model_config,
                skip_distance=skip_distance,
                rank=lora_config.rank,
                alpha=lora_config.alpha,
                dropout=lora_config.dropout,
                target_modules=lora_config.target_modules,
            )
        else:
            model = LoRASkipPositionsLlamaForCausalLM(
                config=model_config,
                skip_distance=skip_distance,
                rank=lora_config.rank,
                alpha=lora_config.alpha,
                dropout=lora_config.dropout,
                target_modules=lora_config.target_modules,
            )

    else:
        raise ValueError(f"Invalid training mode for baseline: {training_mode}")

    # Convert model to target dtype BEFORE loading weights
    # This ensures newly initialized parameters (like LoRA) are in the correct dtype
    if target_dtype != torch.float32:
        model = model.to(target_dtype)

    # Load pretrained weights (with dtype conversion)
    model = load_pretrained_weights(model, model_name, device, target_dtype=target_dtype)

    # Move to device (dtype already set)
    model = model.to(device)

    # Print parameter info
    if is_main_process():
        param_info = model.get_trainable_parameters()
        print(f"\n{'='*80}")
        print(f"Model: {model_name} ({training_mode})")
        print(f"Total parameters: {param_info['total']:,}")
        print(f"Trainable parameters: {param_info['trainable']:,} ({param_info['trainable_pct']:.4f}%)")
        print(f"Frozen parameters: {param_info['frozen']:,}")
        print(f"{'='*80}\n")

    # Load tokenizer
    if is_main_process():
        print(f"Loading tokenizer: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def setup_model(config: ExperimentConfig, device):
    """Initialize model based on training mode.

    Dispatches to appropriate setup function based on config.training.mode:
    - skip_connectors: Skip connector models (original behavior)
    - full_finetune: Full fine-tuning baseline
    - lora_all_layers: LoRA on all layers baseline
    - lora_skip_positions: LoRA at skip positions baseline
    """
    training_mode = config.training.mode

    # Dispatch to baseline setup for non-skip-connector modes
    if training_mode in ["full_finetune", "lora_all_layers", "lora_skip_positions"]:
        return setup_baseline_model(config, device)

    # Original skip connector setup
    precision = config.hardware.precision
    target_dtype = get_torch_dtype(precision)

    if is_main_process():
        print("\n" + "="*80)
        print("MODEL SETUP")
        print("="*80)
        print(f"Precision: {precision} ({target_dtype})")

    # Check if collaborative mode is enabled
    collaborative_enabled = config.collaborative.enabled

    # Create model config
    if config.model.name == "qwen3":
        model_config = Qwen3Config()
        if collaborative_enabled:
            model_cls = CollaborativeSkipQwen3ForCausalLM
        else:
            model_cls = SkipQwen3ForCausalLM
        tokenizer_name = "Qwen/Qwen3-4B"  # Must match model for correct vocabulary
    elif config.model.name == "llama":
        model_config = LlamaConfig()
        if collaborative_enabled:
            model_cls = CollaborativeSkipLlamaForCausalLM
        else:
            model_cls = SkipLlamaForCausalLM
        tokenizer_name = "meta-llama/Llama-3.2-3B"  # Must match model for correct vocabulary
    else:
        raise ValueError(f"Unknown model: {config.model.name}")

    if is_main_process() and collaborative_enabled:
        print("\n*** COLLABORATIVE MODE ENABLED ***")
        print(f"Edge devices: {config.collaborative.num_edge_devices}")
        print(f"Network latency: {config.collaborative.min_latency_ms}-{config.collaborative.max_latency_ms} ms")
        print(f"Bandwidth: {config.collaborative.bandwidth_mbps} Mbps")
        print(f"Edge compute device: {config.collaborative.edge_compute_device}")

    # Log connector configuration
    if is_main_process():
        print(f"\nCreating {config.connectors.type} connectors...")
        print(f"Strategy: {config.connectors.strategy}")
        print(f"Skip distance: {config.connectors.skip_distance}")

    num_layers = model_config.num_hidden_layers
    skip_mappings = []
    if config.connectors.custom_mappings is not None:
        # For custom mappings, config might still be a dict - convert to typed config
        connector_config = config.connectors.config
        if isinstance(connector_config, dict):
            from src.config.schema import LoRAConnectorConfig, FFNConnectorConfig, TransformerConnectorConfig
            if config.connectors.type == "lora":
                connector_config = LoRAConnectorConfig(**connector_config)
            elif config.connectors.type == "ffn":
                connector_config = FFNConnectorConfig(**connector_config)
            elif config.connectors.type == "transformer":
                connector_config = TransformerConnectorConfig(**connector_config)

        for mapping in config.connectors.custom_mappings:
            source = mapping.get("source")
            target = mapping.get("target")
            if target is None or source is None:
                raise ValueError("custom_mappings entries must have source and target")
            if target < 0:
                target = num_layers + target
            if target >= num_layers or source >= num_layers:
                raise ValueError(f"Invalid mapping source {source} -> target {target} for {num_layers} layers")
            connector = create_connector(
                config.connectors.type,
                model_config.hidden_size,
                connector_config,
            )
            skip_mappings.append((source, target, connector))
    else:
        sd = config.connectors.skip_distance
        for layer_idx in range(num_layers - sd):
            target_idx = layer_idx + sd
            connector = create_connector(
                config.connectors.type,
                model_config.hidden_size,
                config.connectors.config,
            )
            skip_mappings.append((layer_idx, target_idx, connector))

    from src.connectors import LoRAConfig
    # Create legacy config for model initialization
    # Use defaults if no connector config is provided (e.g., when using only embedding LoRA)
    connector_cfg = config.connectors.config
    legacy_config = LoRAConfig(
        rank=getattr(connector_cfg, 'rank', 4) if connector_cfg else 4,
        alpha=getattr(connector_cfg, 'alpha', 8.0) if connector_cfg else 8.0,
        skip_distance=config.connectors.skip_distance,
    )

    # Get embedding LoRA config if specified
    embedding_lora_config = config.connectors.embedding_lora

    # Log embedding LoRA configuration
    if is_main_process() and embedding_lora_config and embedding_lora_config.enabled:
        print(f"\nEmbedding LoRA enabled:")
        print(f"  Rank: {embedding_lora_config.rank}")
        print(f"  Alpha: {embedding_lora_config.alpha}")
        print(f"  Apply to embedding: {embedding_lora_config.apply_to_embedding}")
        print(f"  Apply to LM head: {embedding_lora_config.apply_to_lm_head}")
        print(f"  Trainable: {embedding_lora_config.trainable}")

    # Create model with appropriate class
    if collaborative_enabled:
        # Create collaborative config for layer splitter
        collab_cfg = LayerSplitConfig(
            num_edge_devices=config.collaborative.num_edge_devices,
            edge_compute_device=config.collaborative.edge_compute_device,
            min_latency_ms=config.collaborative.min_latency_ms,
            max_latency_ms=config.collaborative.max_latency_ms,
            bandwidth_mbps=config.collaborative.bandwidth_mbps,
            jitter_factor=config.collaborative.jitter_factor,
            packet_loss_rate=config.collaborative.packet_loss_rate,
        )
        model = model_cls(
            model_config,
            legacy_config,
            skip_mappings=skip_mappings,
            collaborative_config=collab_cfg,
        )
    else:
        model = model_cls(
            model_config,
            legacy_config,
            skip_layers=None,
            skip_mappings=skip_mappings,
            embedding_lora_config=embedding_lora_config,
        )

    # Convert model to target dtype BEFORE loading weights
    if target_dtype != torch.float32:
        model = model.to(target_dtype)

    # Load pretrained weights (with dtype conversion)
    model = load_pretrained_weights(model, config.model.name, device, target_dtype=target_dtype)

    # Move to device (dtype already set)
    model = model.to(device)

    # Apply simulate_delays setting for collaborative mode
    if collaborative_enabled and hasattr(model, 'model') and hasattr(model.model, 'set_simulate_delays'):
        model.model.set_simulate_delays(config.collaborative.simulate_delays)
        if is_main_process():
            if config.collaborative.simulate_delays:
                print("Network delays: ENABLED (actual time.sleep)")
            else:
                print("Network delays: DISABLED (fast training, metrics still tracked)")

    # Print parameter info
    if is_main_process():
        param_info = model.get_trainable_parameters()
        print(f"\n{'='*80}")
        print(f"Model: {config.model.name}")
        print(f"Total parameters: {param_info['total']:,}")
        print(f"Trainable parameters: {param_info['trainable']:,} ({param_info['trainable_pct']:.4f}%)")
        print(f"Frozen parameters: {param_info['frozen']:,}")
        print(f"{'='*80}\n")

    # Load tokenizer
    if is_main_process():
        print(f"Loading tokenizer: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def setup_data(config: ExperimentConfig, tokenizer):
    """Setup dataset and dataloaders (train + val)."""
    if is_main_process():
        print("\n" + "="*80)
        print("DATA SETUP")
        print("="*80)

    is_sft = config.data.dataset == "aya-sft"
    data_cfg = config.data
    batch_size = config.training.batch_size

    if is_sft:
        if is_main_process():
            print(f"Dataset: Aya SFT")
            print(f"Languages: {data_cfg.languages}")
            print(f"Max samples: {data_cfg.max_samples if data_cfg.max_samples else 'all'}")
            print(f"Max length: {data_cfg.max_length}")
            print(f"Val split: {data_cfg.val_split*100:.1f}%")

        train_dataset, val_dataset = load_dataset_distributed(
            lambda: load_aya_sft_train_val(
                tokenizer, languages=data_cfg.languages, max_samples=data_cfg.max_samples,
                max_length=data_cfg.max_length, val_split=data_cfg.val_split, seed=data_cfg.val_seed,
            )
        )

        if is_main_process():
            print(f"Loaded {len(train_dataset)} training samples, {len(val_dataset)} validation samples")

        sampler_train = DistributedSampler(train_dataset, shuffle=True) if dist.is_initialized() else None
        sampler_val = DistributedSampler(val_dataset, shuffle=False) if dist.is_initialized() else None

        train_loader = DataLoader(
            train_dataset, batch_size=batch_size, shuffle=(sampler_train is None),
            collate_fn=SFTDataCollator(tokenizer), num_workers=0, sampler=sampler_train,
        )
        val_loader = DataLoader(
            val_dataset, batch_size=batch_size, shuffle=False,
            collate_fn=SFTDataCollator(tokenizer), num_workers=0, sampler=sampler_val,
        )
    else:
        if is_main_process():
            print(f"Dataset: WikiText-2")
            print(f"Max samples: {data_cfg.max_samples if data_cfg.max_samples else 'all'}")
            print(f"Max length: {data_cfg.max_length}")

        val_max_samples = min(data_cfg.max_samples, 2000) if data_cfg.max_samples else 2000

        train_dataset = load_dataset_distributed(
            lambda: load_wikitext_dataset(
                tokenizer, split="train", max_samples=data_cfg.max_samples, max_length=data_cfg.max_length,
            )
        )
        val_dataset = load_dataset_distributed(
            lambda: load_wikitext_dataset(
                tokenizer, split="validation", max_samples=val_max_samples, max_length=data_cfg.max_length,
            )
        )

        if is_main_process():
            print(f"Loaded {len(train_dataset)} training samples")

        sampler_train = DistributedSampler(train_dataset, shuffle=True) if dist.is_initialized() else None
        sampler_val = DistributedSampler(val_dataset, shuffle=False) if dist.is_initialized() else None

        train_loader = create_dataloader(
            train_dataset, batch_size=batch_size, shuffle=(sampler_train is None), sampler=sampler_train,
        )
        val_loader = create_dataloader(
            val_dataset, batch_size=batch_size, shuffle=False, sampler=sampler_val,
        )

    if is_main_process():
        print(f"Batches per epoch: {len(train_loader)}")
        print("="*80 + "\n")

    return train_loader, val_loader, is_sft, sampler_train


def setup_optimizer_scheduler(config: ExperimentConfig, model, total_steps: int):
    """Setup optimizer and learning rate scheduler."""
    if is_main_process():
        print("\n" + "="*80)
        print("OPTIMIZER & SCHEDULER SETUP")
        print("="*80)

    # Optimizer
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = AdamW(
        trainable_params,
        lr=config.training.learning_rate,
        weight_decay=config.training.weight_decay,
    )

    if is_main_process():
        print(f"Optimizer: AdamW")
        print(f"Learning rate: {config.training.learning_rate}")
        print(f"Weight decay: {config.training.weight_decay}")

    # Scheduler
    scheduler_type = config.training.scheduler.type
    warmup_steps = config.training.scheduler.warmup_steps

    # Auto-clamp warmup steps if they exceed total steps
    if warmup_steps >= total_steps:
        original_warmup = warmup_steps
        warmup_steps = max(1, total_steps // 10)  # Use 10% of total steps
        if is_main_process():
            print(f"WARNING: warmup_steps ({original_warmup}) >= total_steps ({total_steps})")
            print(f"         Auto-adjusted warmup_steps to {warmup_steps}")

    if is_main_process():
        print(f"Scheduler: {scheduler_type}")
        print(f"Total steps: {total_steps}")
        print(f"Warmup steps: {warmup_steps}")

    main_steps = max(total_steps - warmup_steps, 1)

    if scheduler_type == "cosine":
        scheduler = CosineAnnealingLR(
            optimizer,
            T_max=main_steps,
            eta_min=config.training.scheduler.min_lr,
        )
    elif scheduler_type == "linear":
        scheduler = LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=config.training.scheduler.min_lr / config.training.learning_rate,
            total_iters=main_steps,
        )
    elif scheduler_type == "constant":
        scheduler = ConstantLR(optimizer, factor=1.0)
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")

    # Wrap with warmup if needed
    if warmup_steps > 0:
        warmup_scheduler = LinearLR(
            optimizer,
            start_factor=0.01,
            end_factor=1.0,
            total_iters=warmup_steps,
        )
        # Simple warmup wrapper
        from torch.optim.lr_scheduler import SequentialLR
        scheduler = SequentialLR(
            optimizer,
            schedulers=[warmup_scheduler, scheduler],
            milestones=[warmup_steps],
        )

    if is_main_process():
        print("="*80 + "\n")
    return optimizer, scheduler


def train_step(
    model,
    batch,
    device,
    is_sft: bool,
    autocast_ctx=None,
):
    """Perform single training step with optional mixed precision.

    Args:
        model: The model to train
        batch: Input batch dict
        device: Target device
        is_sft: Whether this is SFT (supervised fine-tuning) data
        autocast_ctx: Optional autocast context for mixed precision
    """
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    # For SFT, labels are in batch; for regular LM, clone input_ids
    if is_sft and "labels" in batch:
        labels = batch["labels"].to(device)
    else:
        labels = input_ids.clone()
        # Mask padding tokens in labels (set to -100 so they're ignored by CrossEntropyLoss)
        labels = labels.masked_fill(attention_mask == 0, -100)

    # Forward pass with optional autocast for mixed precision
    ctx = autocast_ctx if autocast_ctx is not None else nullcontext()
    with ctx:
        loss, logits = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_skip_connections=True,
        )

    return loss


def train(config: ExperimentConfig, args):
    """Main training loop."""
    # Setup distributed - returns (is_distributed, local_rank, device_id)
    # device_id is the actual CUDA device to use (0 when ROCR_VISIBLE_DEVICES restricts visibility)
    is_distributed, local_rank, device_id = setup_distributed()

    if is_main_process():
        print("\n" + "="*80)
        print("TRAINING CONFIGURATION")
        print("="*80)
        print_config(config)
        print("="*80 + "\n")

    # Setup device - use device_id from setup_distributed which handles ROCR_VISIBLE_DEVICES
    if is_distributed:
        device = torch.device(f"cuda:{device_id}")
    elif config.hardware.device == "auto":
        device = get_device()
    else:
        device = torch.device(config.hardware.device)

    if is_main_process():
        print(f"Using device: {device} (local_rank={local_rank}, device_id={device_id})")
        if is_distributed:
            print(f"Distributed training enabled. World size: {dist.get_world_size()}")

    # Setup WandB (only on rank 0)
    wb = setup_wandb(config, disabled=args.no_wandb)

    # Setup model and tokenizer
    model, tokenizer = setup_model(config, device)

    # Wrap in DDP if distributed
    if is_distributed:
        # find_unused_parameters=True might be needed if some connectors are skipped in forward pass
        # but usually False is faster. We'll try False first.
        # Use device_id from setup_distributed() which handles ROCR_VISIBLE_DEVICES correctly
        model = DDP(model, device_ids=[device_id], output_device=device_id, find_unused_parameters=False)

    model = maybe_compile(model, config.training.torch_compile)

    # Setup data
    train_loader, val_loader, is_sft, train_sampler = setup_data(config, tokenizer)

    world_size = dist.get_world_size() if is_distributed else 1
    grad_accum = _compute_grad_accum_steps(config, world_size)
    micro_batches = len(train_loader)
    optimizer_steps_per_epoch = math.ceil(micro_batches / grad_accum)
    total_steps = optimizer_steps_per_epoch * config.training.epochs
    effective_batch = config.training.batch_size * grad_accum * world_size

    # Setup optimizer and scheduler
    optimizer, scheduler = setup_optimizer_scheduler(config, model, total_steps)
    optimizer.zero_grad()

    # Setup mixed precision training
    scaler, use_autocast = setup_mixed_precision(config, device)
    precision = config.hardware.precision
    autocast_dtype = get_autocast_dtype(precision)

    # Create autocast context (reusable)
    if use_autocast and device.type == "cuda":
        autocast_ctx = autocast(device_type="cuda", dtype=autocast_dtype)
    else:
        autocast_ctx = None

    # Training loop
    if is_main_process():
        print("\n" + "="*80)
        print("TRAINING START")
        print("="*80, flush=True)
        print(f"Epochs: {config.training.epochs}")
        print(f"Optimizer steps: {total_steps} (micro batches/epoch: {micro_batches}, grad_accum: {grad_accum})")
        print(f"Per-device batch size: {config.training.batch_size}")
        print(f"Global effective batch size: {effective_batch}")
        print(f"Gradient clip: {config.training.gradient_clip}")
        print(f"Precision: {precision} (autocast: {use_autocast}, scaler: {scaler is not None})")
        print(f"Log interval (opt steps): {config.logging.log_interval}")
        print(f"Val interval (opt steps): {config.logging.val_interval}")
        print(f"Save interval (opt steps): {config.logging.save_interval}")
        print(f"Torch compile: {config.training.torch_compile}")
        print("="*80 + "\n", flush=True)

    # Pre-training reference evaluation
    if is_main_process():
        print("[Reference Eval] Pre-training baseline...", flush=True)

    # Ensure all processes wait before eval
    if is_distributed:
        dist.barrier()

    pre_ref = evaluate_reference(model, tokenizer, config, device)

    if is_main_process():
        for k, v in pre_ref.items():
            print(f"[Reference Eval] pre/{k}: {v:.4f}")
        if wb and pre_ref:
            wandb.log({f"ref/pre/{k}": v for k, v in pre_ref.items()}, step=0)

    model.train()
    global_micro_step = 0
    opt_step = 0
    start_time = time.time()
    best_val_loss = float('inf')

    # Reset communication stats before training (clears any stats from reference eval)
    if config.collaborative.enabled:
        base_model = model.module if hasattr(model, 'module') else model
        if hasattr(base_model, 'reset_stats'):
            base_model.reset_stats()

    for epoch in range(config.training.epochs):
        if is_distributed:
            train_sampler.set_epoch(epoch)

        epoch_loss = torch.tensor(0.0, device=device)
        num_batches = torch.tensor(0, device=device)

        for batch_idx, batch in enumerate(train_loader, start=1):
            # Forward pass with autocast for mixed precision
            loss = train_step(model, batch, device, is_sft=is_sft, autocast_ctx=autocast_ctx)
            loss = loss / grad_accum

            # Backward pass - use scaler if available (fp16 only)
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            epoch_loss += loss.detach()
            num_batches += 1
            global_micro_step += 1

            if batch_idx % grad_accum == 0 or batch_idx == len(train_loader):
                grad_norm = 0.0
                if scaler is not None:
                    # Unscale gradients before clipping
                    scaler.unscale_(optimizer)

                if config.training.gradient_clip > 0:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        [p for p in model.parameters() if p.requires_grad],
                        config.training.gradient_clip,
                    )
                else:
                    grad_norm = get_grad_norm(model)

                # Optimizer step - use scaler if available
                if scaler is not None:
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    optimizer.step()

                scheduler.step()
                optimizer.zero_grad()
                opt_step += 1

                # Log on first step and every log_interval steps
                if opt_step == 1 or opt_step % config.logging.log_interval == 0:
                    # Sync loss for logging
                    current_loss = loss.item() * grad_accum
                    if is_distributed:
                        # We just log the local loss to avoid too much sync overhead,
                        # or we could all_reduce. Let's all_reduce for accurate logging.
                        loss_tensor = torch.tensor(current_loss, device=device)
                        dist.all_reduce(loss_tensor, op=dist.ReduceOp.AVG)
                        current_loss = loss_tensor.item()

                    # Calculate perplexity from loss
                    perplexity = compute_perplexity(current_loss)

                    elapsed = time.time() - start_time
                    steps_per_sec = opt_step / max(elapsed, 1e-8)

                    if is_main_process():
                        print(
                            f"Epoch {epoch+1}/{config.training.epochs} | "
                            f"Opt Step {opt_step}/{total_steps} | "
                            f"Loss: {current_loss:.4f} | "
                            f"PPL: {perplexity:.2f} | "
                            f"GradNorm: {grad_norm:.4f} | "
                            f"LR: {scheduler.get_last_lr()[0]:.2e} | "
                            f"{steps_per_sec:.2f} opt_steps/s"
                        )
                        if wb:
                            wandb.log(
                                {
                                    "train/loss": current_loss,
                                    "train/perplexity": perplexity,
                                    "train/grad_norm": grad_norm,
                                    "train/lr": scheduler.get_last_lr()[0],
                                    "train/opt_step": opt_step,
                                    "train/steps_per_sec": steps_per_sec,
                                },
                                step=opt_step,
                            )

                        # Log GPU memory if available
                        if torch.cuda.is_available():
                            mem_allocated = torch.cuda.memory_allocated(device) / 1024**3
                            mem_reserved = torch.cuda.memory_reserved(device) / 1024**3
                            if is_main_process() and wb:
                                wandb.log(
                                    {
                                        "system/gpu_mem_allocated_gb": mem_allocated,
                                        "system/gpu_mem_reserved_gb": mem_reserved,
                                    },
                                    step=opt_step,
                                )

                        # Log collaborative communication stats if enabled
                        if config.collaborative.enabled and config.collaborative.log_communication_stats:
                            # Get the underlying model (unwrap DDP if needed)
                            base_model = model.module if hasattr(model, 'module') else model
                            if hasattr(base_model, 'model') and hasattr(base_model.model, 'comm_tracker'):
                                collab_metrics = base_model.model.comm_tracker.get_wandb_metrics()
                                if is_main_process() and wb:
                                    wandb.log(collab_metrics, step=opt_step)

                if opt_step % config.logging.val_interval == 0:
                    val_loss = evaluate(model, val_loader, device, is_sft=is_sft)
                    val_ppl = compute_perplexity(val_loss)
                    if is_main_process():
                        print(f"[Validation] Step {opt_step}: loss={val_loss:.4f}, ppl={val_ppl:.2f}")
                        if wb:
                            wandb.log({"val/loss": val_loss, "val/perplexity": val_ppl}, step=opt_step)
                        best_val_loss = min(best_val_loss, val_loss)

                if config.logging.save_interval and opt_step % config.logging.save_interval == 0:
                    save_checkpoint(model, optimizer, scheduler, opt_step, config)

                if config.training.max_steps and opt_step >= config.training.max_steps:
                    break

                # Check for preemption signal (SIGTERM from SLURM)
                if _SHUTDOWN_REQUESTED:
                    if is_main_process():
                        print(f"\n⚠️  Shutdown requested. Saving emergency checkpoint at step {opt_step}...")
                    save_checkpoint(model, optimizer, scheduler, opt_step, config)
                    if wb:
                        wandb.finish()
                    cleanup_distributed()
                    sys.exit(0)

        # End of epoch logging
        if is_distributed:
            dist.all_reduce(epoch_loss, op=dist.ReduceOp.SUM)
            dist.all_reduce(num_batches, op=dist.ReduceOp.SUM)

        # epoch_loss is sum(loss_micro / grad_accum)
        # We want avg_loss_micro = sum(loss_micro) / num_batches
        # sum(loss_micro) = epoch_loss * grad_accum
        epoch_avg_loss = (epoch_loss * grad_accum / max(num_batches, 1)).item()
        val_loss = evaluate(model, val_loader, device, is_sft=is_sft)
        best_val_loss = min(best_val_loss, val_loss)

        if is_main_process():
            print(f"\nEpoch {epoch+1} finished. Avg loss: {epoch_avg_loss:.4f} | Val loss: {val_loss:.4f}\n")
            if wb:
                wandb.log(
                    {
                        "epoch": epoch + 1,
                        "train/epoch_loss": epoch_avg_loss,
                        "val/epoch_loss": val_loss,
                        "best_val_loss": best_val_loss,
                    },
                    step=opt_step,
                )

        if config.training.max_steps and opt_step >= config.training.max_steps:
            break

    # Post-training reference eval (only once after all epochs)
    if is_main_process():
        print("[Reference Eval] Post-training evaluation...", flush=True)

    if is_distributed:
        dist.barrier()
    ref_results = evaluate_reference(model, tokenizer, config, device)

    if is_main_process():
        for k, v in ref_results.items():
            print(f"[Reference Eval] post/{k}: {v:.4f}")
        if wb and ref_results:
            wandb.log({f"ref/post/{k}": v for k, v in ref_results.items()}, step=opt_step)

    # Save final checkpoint
    final_checkpoint = save_checkpoint(model, optimizer, scheduler, opt_step, config, final=True)
    if wb and final_checkpoint:
        wandb.save(str(final_checkpoint))

    # Training summary
    total_time = time.time() - start_time
    if is_main_process():
        print("\n" + "="*80)
        print("TRAINING COMPLETE")
        print("="*80)
        print(f"Total time: {total_time:.2f}s ({total_time/60:.2f}m)")
        print(f"Final loss: {loss.item():.4f}")
        print(f"Best val loss: {best_val_loss:.4f}")
        print(f"Average opt steps/sec: {opt_step/total_time:.2f}")

        # Print and save collaborative communication report if enabled
        if config.collaborative.enabled:
            base_model = model.module if hasattr(model, 'module') else model
            if hasattr(base_model, 'get_communication_stats'):
                print("\n" + "-"*40)
                print("COLLABORATIVE COMMUNICATION SUMMARY")
                print("-"*40)
                comm_stats = base_model.get_communication_stats()
                summary = comm_stats.get("summary", {})
                total_steps = summary.get('total_steps', 0)
                total_network_ms = summary.get('total_network_time_ms', 0)
                total_compute_ms = summary.get('total_compute_time_ms', 0)

                # Per-forward-pass metrics (more interpretable)
                avg_network_per_step = total_network_ms / max(total_steps, 1)
                avg_compute_per_step = total_compute_ms / max(total_steps, 1)

                print(f"Training forward passes tracked: {total_steps}")
                print(f"Simulated network overhead per forward pass: {avg_network_per_step:.2f} ms")
                print(f"Connector compute time per forward pass: {avg_compute_per_step:.2f} ms")
                print(f"Network overhead ratio: {summary.get('network_overhead_ratio', 0):.2%}")
                print(f"Transfer latency (p50): {summary.get('latency_p50_ms', 0):.2f} ms")
                print(f"Transfer latency (p95): {summary.get('latency_p95_ms', 0):.2f} ms")
                print(f"Total bytes transferred: {summary.get('total_bytes_transferred_gb', 0):.4f} GB")
                print(f"(Note: Network times are simulated based on config latency/bandwidth)")

                # Save communication report if enabled
                if config.collaborative.save_communication_report:
                    save_dir = Path(config.logging.save_dir)
                    scratch_dir = os.environ.get("HF_SCRATCH_DIR")
                    if scratch_dir and not save_dir.is_absolute():
                        save_dir = Path(scratch_dir) / save_dir
                    save_dir.mkdir(parents=True, exist_ok=True)
                    report_path = save_dir / "communication_report.json"
                    base_model.model.comm_tracker.save_report(str(report_path))
                    print(f"Communication report saved to: {report_path}")

        print("="*80 + "\n")

    if wb:
        wandb.finish()

    cleanup_distributed()


def main():
    """Main entry point."""
    args = parse_args()

    # Setup signal handlers for graceful SLURM preemption
    setup_signal_handlers()

    cache_root = configure_hf_cache(os.environ.get("HF_SCRATCH_DIR"))
    if is_main_process():
        print(f"✓ Using HuggingFace cache: {cache_root}")
        if os.environ.get('HF_DATASETS_CACHE'):
            print(f"  - HF_DATASETS_CACHE: {os.environ['HF_DATASETS_CACHE']}")
        if os.environ.get('HUGGINGFACE_HUB_CACHE'):
            print(f"  - HUGGINGFACE_HUB_CACHE: {os.environ['HUGGINGFACE_HUB_CACHE']}")
        if os.environ.get('TRANSFORMERS_CACHE'):
            print(f"  - TRANSFORMERS_CACHE: {os.environ['TRANSFORMERS_CACHE']}")
        if os.environ.get('WANDB_DIR'):
            print(f"  - WANDB_DIR: {os.environ['WANDB_DIR']}")

        # Load config
        print(f"Loading config from: {args.config}")

    config = load_config(args.config)

    # Validate config
    config.validate()

    # Run training
    train(config, args)


if __name__ == "__main__":
    main()
