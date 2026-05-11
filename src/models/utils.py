"""Model utilities for weight loading and conversion."""

import glob
import os
import torch
import torch.nn as nn
from pathlib import Path
from typing import Dict, Any, Optional
from transformers import AutoModel, AutoModelForCausalLM


def load_weights_from_hf(
    model: nn.Module,
    hf_model_name: str,
    device: str = "cpu",
    dtype: Optional[torch.dtype] = None,
) -> nn.Module:
    """
    Load pretrained weights from HuggingFace model into a custom model.

    Uses safetensors files from the cached HuggingFace model.

    Args:
        model: The model to load weights into
        hf_model_name: HuggingFace model identifier (e.g., "Qwen/Qwen3-4B")
        device: Device to load weights to
        dtype: Optional dtype to convert weights to

    Returns:
        The model with loaded weights
    """
    from safetensors import safe_open
    from huggingface_hub import snapshot_download

    print(f"  Loading pretrained weights from: {hf_model_name}")

    # Get path to cached model files
    model_path = snapshot_download(
        hf_model_name,
        local_files_only=True,
        allow_patterns=["*.safetensors", "*.json"],
    )
    print(f"  Model path: {model_path}")

    # Find safetensor files
    safetensor_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if not safetensor_files:
        raise RuntimeError(f"No safetensors files found in {model_path}")

    print(f"  Found {len(safetensor_files)} safetensors files")

    # Load tensors from all safetensors files
    state_dict = {}
    for sf_file in safetensor_files:
        print(f"    Loading {Path(sf_file).name}...")
        with safe_open(sf_file, framework="pt", device="cpu") as f:
            for key in f.keys():
                # Remove "model." prefix if present
                clean_key = key[6:] if key.startswith("model.") else key
                tensor = f.get_tensor(key)

                if dtype is not None and tensor.is_floating_point():
                    tensor = tensor.to(dtype)

                state_dict[clean_key] = tensor

    # Load into model (into the .model attribute for ForCausalLM)
    target = model.model if hasattr(model, "model") else model
    missing, unexpected = target.load_state_dict(state_dict, strict=False)
    if missing:
        print(f"  Warning: Missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"  Warning: Unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")

    print(f"  Loaded {len(state_dict)} tensors")

    # Move model to device and convert dtype if specified
    if dtype is not None:
        model = model.to(device=device, dtype=dtype)
    else:
        model = model.to(device=device)

    return model


def load_hf_weights_to_qwen3(hf_model_name: str = "Qwen/Qwen3-4B") -> Dict[str, torch.Tensor]:
    """
    Load pretrained weights from HuggingFace Qwen3 model.

    Args:
        hf_model_name: HuggingFace model identifier

    Returns:
        Dictionary of state dict weights
    """
    print(f"Loading HuggingFace model: {hf_model_name}")
    hf_model = AutoModelForCausalLM.from_pretrained(
        hf_model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    # Extract state dict
    state_dict = hf_model.state_dict()

    # Convert HF naming to our naming
    converted_state_dict = {}

    for name, param in state_dict.items():
        # Remove 'model.' prefix if present
        if name.startswith("model."):
            new_name = name[6:]  # Remove 'model.'
        else:
            new_name = name

        converted_state_dict[new_name] = param

    print(f"Loaded {len(converted_state_dict)} parameters")
    return converted_state_dict


def load_hf_weights_to_llama(hf_model_name: str = "meta-llama/Llama-3.2-3B") -> Dict[str, torch.Tensor]:
    """
    Load pretrained weights from HuggingFace Llama-3.2-3B model.

    Args:
        hf_model_name: HuggingFace model identifier

    Returns:
        Dictionary of state dict weights
    """
    print(f"Loading HuggingFace model: {hf_model_name}")
    hf_model = AutoModelForCausalLM.from_pretrained(
        hf_model_name,
        torch_dtype=torch.bfloat16,
        trust_remote_code=True,
    )

    # Extract state dict
    state_dict = hf_model.state_dict()

    # Convert HF naming to our naming
    converted_state_dict = {}

    for name, param in state_dict.items():
        # Remove 'model.' prefix if present
        if name.startswith("model."):
            new_name = name[6:]  # Remove 'model.'
        else:
            new_name = name

        converted_state_dict[new_name] = param

    print(f"Loaded {len(converted_state_dict)} parameters")
    return converted_state_dict


def compare_outputs(
    output1: torch.Tensor,
    output2: torch.Tensor,
    rtol: float = 1e-5,
    atol: float = 1e-5,
) -> bool:
    """
    Compare two output tensors.

    Args:
        output1: First output tensor
        output2: Second output tensor
        rtol: Relative tolerance
        atol: Absolute tolerance

    Returns:
        True if outputs match within tolerance
    """
    if output1.shape != output2.shape:
        print(f"Shape mismatch: {output1.shape} vs {output2.shape}")
        return False

    are_close = torch.allclose(output1, output2, rtol=rtol, atol=atol)

    if not are_close:
        max_diff = torch.max(torch.abs(output1 - output2))
        mean_diff = torch.mean(torch.abs(output1 - output2))
        print(f"Outputs differ! Max diff: {max_diff:.6f}, Mean diff: {mean_diff:.6f}")
    else:
        max_diff = torch.max(torch.abs(output1 - output2))
        print(f"Outputs match! Max diff: {max_diff:.6f}")

    return are_close
