"""Pytest configuration and fixtures."""

import pytest
import torch

from src.models.config import TinyQwen3Config, TinyLlamaConfig


@pytest.fixture
def device():
    """Get the best available device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


@pytest.fixture
def batch_size():
    """Standard batch size for tests."""
    return 2


@pytest.fixture
def seq_len():
    """Standard sequence length for tests."""
    return 32


@pytest.fixture
def seed():
    """Random seed for reproducibility."""
    return 42


@pytest.fixture(autouse=True)
def set_seed(seed):
    """Set random seed before each test."""
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# Tiny model configs for fast testing
@pytest.fixture
def tiny_qwen3_config():
    """Tiny Qwen3 config for fast testing (~1M params instead of 4B)."""
    return TinyQwen3Config()


@pytest.fixture
def tiny_llama_config():
    """Tiny Llama config for fast testing (~1M params instead of 3B)."""
    return TinyLlamaConfig()
