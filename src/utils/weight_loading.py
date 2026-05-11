"""Pretrained weight loading utilities.

This module provides a single source of truth for loading pretrained weights
from HuggingFace into custom models. It handles:
- Loading from safetensors files
- Distributed training (broadcast from rank 0)
- LoRA-compatible key remapping
- Dtype conversion
"""

import glob
import os
from pathlib import Path
from typing import Dict, Optional, List

import torch
import torch.nn as nn
import torch.distributed as dist

from .skip_mappings import HF_MODEL_MAPPING


# Attention projection names that may be LoRA-wrapped
LORA_ATTENTION_PROJECTIONS = ["q_proj", "k_proj", "v_proj", "o_proj"]


def is_main_process() -> bool:
    """Check if this is the main process (rank 0)."""
    if not dist.is_initialized():
        return True
    return dist.get_rank() == 0


def load_state_dict_from_safetensors(
    model_name: str,
    target_dtype: Optional[torch.dtype] = None,
    verbose: bool = True,
) -> Dict[str, torch.Tensor]:
    """Load state dict from HuggingFace safetensors files.

    This function reads model weights from disk. In distributed training,
    it should only be called by rank 0 to avoid filesystem contention.

    Args:
        model_name: Name of the model ('qwen3' or 'llama')
        target_dtype: Optional dtype to convert weights to (e.g., torch.bfloat16)
        verbose: Whether to print progress

    Returns:
        State dict with weights loaded from safetensors files

    Raises:
        ValueError: If model_name is not recognized
        FileNotFoundError: If safetensors files are not found
    """
    from safetensors import safe_open
    from huggingface_hub import snapshot_download

    hf_model_id = HF_MODEL_MAPPING.get(model_name.lower())
    if not hf_model_id:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Valid options: {list(HF_MODEL_MAPPING.keys())}"
        )

    if verbose:
        print(f"  Loading safetensors from: {hf_model_id}")

    # Get path to cached model files
    model_path = snapshot_download(
        hf_model_id,
        local_files_only=True,
        allow_patterns=["*.safetensors", "*.json"],
    )

    if verbose:
        print(f"  Model path: {model_path}")

    # Find safetensors files
    safetensor_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if not safetensor_files:
        raise FileNotFoundError(f"No safetensors files found in {model_path}")

    if verbose:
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

    if verbose:
        print(f"  Loaded {len(state_dict)} tensors from safetensors")

    return state_dict


def add_lora_key_variants(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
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

    if remapped_count > 0 and is_main_process():
        print(f"  Added {remapped_count} LoRA-wrapped key variants")

    return augmented_dict


def broadcast_state_dict(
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
    if not dist.is_initialized():
        return state_dict

    object_list = [state_dict]
    dist.broadcast_object_list(object_list, src=src)
    return object_list[0]


def load_pretrained_weights(
    model: nn.Module,
    model_name: str,
    target_dtype: Optional[torch.dtype] = None,
    add_lora_variants: bool = True,
    verbose: bool = True,
) -> nn.Module:
    """Load pretrained weights from HuggingFace into custom model.

    This is the main entry point for loading pretrained weights. It handles:
    - Distributed training (only rank 0 reads from disk)
    - Broadcasting weights to all ranks
    - LoRA-compatible key remapping
    - Dtype conversion

    Args:
        model: The model to load weights into
        model_name: Name of the model ('qwen3' or 'llama')
        target_dtype: Optional dtype to convert weights to (e.g., torch.bfloat16)
        add_lora_variants: Whether to add LoRA-wrapped key variants
        verbose: Whether to print progress

    Returns:
        Model with pretrained weights loaded

    Example:
        >>> model = Qwen3Model(Qwen3Config())
        >>> model = load_pretrained_weights(model, "qwen3", torch.bfloat16)
    """
    is_distributed = dist.is_initialized() if dist.is_available() else False

    if verbose and is_main_process():
        dtype_str = str(target_dtype).replace("torch.", "") if target_dtype else "original"
        print(f"\nLoading pretrained weights from {model_name} (dtype: {dtype_str})...")

    # Check if model is supported
    if model_name.lower() not in HF_MODEL_MAPPING:
        if verbose and is_main_process():
            print(f"Warning: No HuggingFace mapping for {model_name}, skipping weight loading")
        return model

    try:
        # === DISTRIBUTED WEIGHT LOADING ===
        # Only rank 0 reads from disk to avoid Lustre filesystem contention.
        # State dict is then broadcast to all ranks via high-speed interconnect.

        if is_distributed:
            if is_main_process():
                if verbose:
                    print("  [Distributed] Rank 0 loading weights from disk...")
                state_dict = load_state_dict_from_safetensors(model_name, target_dtype, verbose)
                if add_lora_variants:
                    state_dict = add_lora_key_variants(state_dict)
            else:
                state_dict = None

            # Synchronize: broadcast state dict from rank 0 to all ranks
            if verbose and is_main_process():
                print("  [Distributed] Broadcasting weights to all ranks...")
            state_dict = broadcast_state_dict(state_dict, src=0)
            if verbose and is_main_process():
                print("  [Distributed] Broadcast complete")
        else:
            # Non-distributed: just load directly
            state_dict = load_state_dict_from_safetensors(model_name, target_dtype, verbose)
            if add_lora_variants:
                state_dict = add_lora_key_variants(state_dict)

        # === LOAD INTO MODEL ===
        # Access the underlying model (handles DDP wrapping and ForCausalLM)
        if hasattr(model, "module"):
            # DDP wrapped
            target = model.module.model if hasattr(model.module, "model") else model.module
        elif hasattr(model, "model"):
            # ForCausalLM wrapper
            target = model.model
        else:
            target = model

        # Load with strict=False to allow LoRA/connector parameters to be missing
        missing_keys, unexpected_keys = target.load_state_dict(state_dict, strict=False)

        # Filter out expected missing/unexpected keys
        # - lora/connector: LoRA adapters and skip connectors (expected missing)
        # - frozen_linear: LoRA-remapped key variants that weren't used (expected unexpected)
        lora_connector_patterns = ["lora", "connector", "frozen_linear"]
        actual_missing = [k for k in missing_keys if not any(p in k for p in lora_connector_patterns)]
        actual_unexpected = [k for k in unexpected_keys if not any(p in k for p in lora_connector_patterns)]

        if verbose and is_main_process():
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
        if verbose and is_main_process():
            print(f"Warning: Failed to load pretrained weights: {e}")
            import traceback
            traceback.print_exc()
            print("Continuing with random initialization...")

    return model


def load_backbone_weights(
    backbone_layers: nn.ModuleList,
    norm: nn.Module,
    model_name: str,
    device: str = "cpu",
    dtype: Optional[torch.dtype] = None,
    verbose: bool = True,
) -> None:
    """Load pretrained weights into backbone layers only.

    This is useful for edge mode where we only need the backbone
    (transformer layers + norm), not embedding or LM head.

    Args:
        backbone_layers: ModuleList of transformer layers
        norm: Final layer norm
        model_name: Model name ('qwen3' or 'llama')
        device: Target device
        dtype: Target dtype
        verbose: Whether to print progress
    """
    # Create a temporary container module to load into
    class BackboneContainer(nn.Module):
        def __init__(self, layers, norm):
            super().__init__()
            self.layers = layers
            self.norm = norm

    container = BackboneContainer(backbone_layers, norm)

    # Load state dict
    state_dict = load_state_dict_from_safetensors(model_name, dtype, verbose)

    # Filter to only backbone keys
    backbone_dict = {}
    for key, tensor in state_dict.items():
        if key.startswith("layers.") or key.startswith("norm."):
            backbone_dict[key] = tensor

    # Load weights
    missing, unexpected = container.load_state_dict(backbone_dict, strict=False)

    if verbose:
        if missing:
            print(f"  Missing backbone keys: {len(missing)}")
        print(f"  Loaded {len(backbone_dict)} backbone tensors")

    # Move to device
    container.to(device)


__all__ = [
    "is_main_process",
    "load_state_dict_from_safetensors",
    "add_lora_key_variants",
    "broadcast_state_dict",
    "load_pretrained_weights",
    "load_backbone_weights",
    "LORA_ATTENTION_PROJECTIONS",
]
