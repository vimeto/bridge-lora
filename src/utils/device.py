"""Device detection and management utilities."""

import torch
from typing import Optional


def get_device(device: Optional[str] = None) -> torch.device:
    """
    Detect and return the best available device.

    Args:
        device: Optional device string ('cuda', 'mps', 'cpu', or 'auto')
               If 'auto' or None, automatically detect best available device.

    Returns:
        torch.device: The device to use for computations
    """
    if device is None or device == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        elif torch.backends.mps.is_available():
            return torch.device("mps")
        else:
            return torch.device("cpu")
    return torch.device(device)


def get_device_name() -> str:
    """Get human-readable name of the current device."""
    if torch.cuda.is_available():
        return f"CUDA ({torch.cuda.get_device_name(0)})"
    elif torch.backends.mps.is_available():
        return "Metal (Apple Silicon)"
    else:
        return "CPU"


def print_device_info():
    """Print information about available devices."""
    print("=== Device Information ===")
    print(f"CUDA available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"  CUDA version: {torch.version.cuda}")
        print(f"  Device count: {torch.cuda.device_count()}")
        print(f"  Current device: {torch.cuda.current_device()}")
        print(f"  Device name: {torch.cuda.get_device_name(0)}")

    print(f"MPS available: {torch.backends.mps.is_available()}")
    print(f"Default device: {get_device()}")
    print(f"Device name: {get_device_name()}")
