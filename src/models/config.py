"""Model configuration dataclasses."""

from dataclasses import dataclass
from typing import Optional, Dict, Any


@dataclass
class ModelConfig:
    """Base configuration for transformer models."""

    # Model dimensions
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    intermediate_size: int
    vocab_size: int
    max_position_embeddings: int

    # Attention config
    attention_dropout: float = 0.0
    attention_bias: bool = False
    use_qk_norm: bool = False  # Qwen3 uses query/key normalization
    head_dim: Optional[int] = None  # If None, calculated as hidden_size // num_heads

    # RoPE config
    rope_theta: float = 10000.0
    rope_scaling: Optional[Dict[str, Any]] = None

    # Normalization
    rms_norm_eps: float = 1e-6

    # Activation
    hidden_act: str = "silu"

    # Other
    tie_word_embeddings: bool = False
    use_cache: bool = True

    def get_head_dim(self) -> int:
        """Get dimension of each attention head."""
        if self.head_dim is not None:
            return self.head_dim
        return self.hidden_size // self.num_attention_heads


@dataclass
class Qwen3Config(ModelConfig):
    """Configuration for Qwen3-4B model (Qwen/Qwen3-4B)."""

    def __init__(self):
        super().__init__(
            hidden_size=2560,
            num_hidden_layers=36,
            num_attention_heads=32,
            num_key_value_heads=8,  # GQA: 4 query heads per KV head
            intermediate_size=9728,
            vocab_size=151936,
            max_position_embeddings=32768,  # Native context (131K with YaRN)
            attention_dropout=0.0,
            attention_bias=False,
            rope_theta=1000000.0,  # High theta for long context
            rope_scaling=None,  # Can add YaRN scaling if needed
            rms_norm_eps=1e-6,
            hidden_act="silu",
            tie_word_embeddings=True,
            use_cache=True,
            use_qk_norm=True,  # Qwen3 uses Q/K normalization
            head_dim=128,  # Qwen3 uses 128 instead of hidden_size/num_heads=80
        )


@dataclass
class LlamaConfig(ModelConfig):
    """Configuration for Llama-3.2-3B model (meta-llama/Llama-3.2-3B)."""

    def __init__(self):
        super().__init__(
            hidden_size=3072,
            num_hidden_layers=28,
            num_attention_heads=24,
            num_key_value_heads=8,  # GQA: 3 query heads per KV head
            intermediate_size=8192,
            vocab_size=128256,
            max_position_embeddings=131072,  # 128K context
            attention_dropout=0.0,
            attention_bias=False,
            rope_theta=500000.0,
            rope_scaling=None,  # Llama 3.2 uses scaled RoPE for 128K
            rms_norm_eps=1e-5,
            hidden_act="silu",
            tie_word_embeddings=True,  # Llama 3.2 uses tied embeddings
            use_cache=True,
        )


@dataclass
class TinyQwen3Config(ModelConfig):
    """Tiny Qwen3 config for fast unit testing (~1M params instead of 4B)."""

    def __init__(self):
        super().__init__(
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=128,
            vocab_size=1000,
            max_position_embeddings=512,
            attention_dropout=0.0,
            attention_bias=False,
            rope_theta=10000.0,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            tie_word_embeddings=True,
            use_cache=True,
            use_qk_norm=True,  # Keep Qwen3-specific feature
            head_dim=16,  # Qwen3 uses explicit head_dim
        )


@dataclass
class TinyLlamaConfig(ModelConfig):
    """Tiny Llama config for fast unit testing (~1M params instead of 3B)."""

    def __init__(self):
        super().__init__(
            hidden_size=64,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=128,
            vocab_size=1000,
            max_position_embeddings=512,
            attention_dropout=0.0,
            attention_bias=False,
            rope_theta=10000.0,
            rms_norm_eps=1e-5,
            hidden_act="silu",
            tie_word_embeddings=True,
            use_cache=True,
        )


def get_model_config(model_name: str) -> ModelConfig:
    """
    Get model configuration by name.

    Args:
        model_name: Name of the model ('qwen3-4b' or 'llama-3.2-3b')

    Returns:
        ModelConfig: Configuration for the specified model
    """
    model_name = model_name.lower()
    if "qwen" in model_name:
        return Qwen3Config()
    elif "llama" in model_name:
        return LlamaConfig()
    else:
        raise ValueError(f"Unknown model name: {model_name}")
