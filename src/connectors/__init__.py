"""Skip-layer connectors for collaborative inference."""

from .config import LoRAConfig, SkipModelConfig
from .lora import LoRAConnector
from .lora_layers import (
    LoRAEmbedding,
    LoRALinear,
    TiedLoRALMHead,
    wrap_embedding_with_lora,
    wrap_linear_with_lora,
)
from .ffn import FFNConnector
from .transformer import TransformerConnector
from .factory import create_connector

# Alias for backwards compatibility
LoRAConnectorConfig = LoRAConfig

__all__ = [
    "LoRAConfig",
    "LoRAConnectorConfig",
    "SkipModelConfig",
    "LoRAConnector",
    "LoRAEmbedding",
    "LoRALinear",
    "TiedLoRALMHead",
    "wrap_embedding_with_lora",
    "wrap_linear_with_lora",
    "FFNConnector",
    "TransformerConnector",
    "create_connector",
]
