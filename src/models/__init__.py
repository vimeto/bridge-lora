"""Model implementations."""

from .config import ModelConfig, Qwen3Config, LlamaConfig, get_model_config
from .base import (
    RMSNorm,
    RotaryEmbedding,
    GroupedQueryAttention,
    SwiGLU_MLP,
    TransformerBlock,
    enable_gradient_checkpointing,
    disable_gradient_checkpointing,
)
from .qwen3 import Qwen3Model, Qwen3ForCausalLM
from .llama import LlamaModel, LlamaForCausalLM
from .baseline_models import (
    FullFinetuneQwen3ForCausalLM,
    FullFinetuneLlamaForCausalLM,
    LoRAAllLayersQwen3ForCausalLM,
    LoRAAllLayersLlamaForCausalLM,
    LoRASkipPositionsQwen3ForCausalLM,
    LoRASkipPositionsLlamaForCausalLM,
)
from .distributed_collaborative import (
    DistributedCollaborativeModel,
    DistributedCollaborativeQwen3Model,
    DistributedCollaborativeLlamaModel,
    DistributedCollaborativeQwen3ForCausalLM,
    DistributedCollaborativeLlamaForCausalLM,
)
from .utils import (
    load_hf_weights_to_qwen3,
    load_hf_weights_to_llama,
    compare_outputs,
)

__all__ = [
    # Configs
    "ModelConfig",
    "Qwen3Config",
    "LlamaConfig",
    "get_model_config",
    # Base components
    "RMSNorm",
    "RotaryEmbedding",
    "GroupedQueryAttention",
    "SwiGLU_MLP",
    "TransformerBlock",
    "enable_gradient_checkpointing",
    "disable_gradient_checkpointing",
    # Qwen3
    "Qwen3Model",
    "Qwen3ForCausalLM",
    # Llama
    "LlamaModel",
    "LlamaForCausalLM",
    # Baseline models
    "FullFinetuneQwen3ForCausalLM",
    "FullFinetuneLlamaForCausalLM",
    "LoRAAllLayersQwen3ForCausalLM",
    "LoRAAllLayersLlamaForCausalLM",
    "LoRASkipPositionsQwen3ForCausalLM",
    "LoRASkipPositionsLlamaForCausalLM",
    # Distributed collaborative models (real TCP training)
    "DistributedCollaborativeModel",
    "DistributedCollaborativeQwen3Model",
    "DistributedCollaborativeLlamaModel",
    "DistributedCollaborativeQwen3ForCausalLM",
    "DistributedCollaborativeLlamaForCausalLM",
    # Utils
    "load_hf_weights_to_qwen3",
    "load_hf_weights_to_llama",
    "compare_outputs",
]
