"""Utility functions for the bridge-lora project."""

from .device import get_device, get_device_name

# New shared utilities
from .skip_mappings import (
    MODEL_CONFIGS,
    HF_MODEL_MAPPING,
    get_model_config,
    get_hf_model_id,
    get_num_layers,
    get_hidden_size,
    generate_skip_mappings,
    generate_skip_mappings_from_config,
    get_source_layers_from_mappings,
    get_target_layers_from_mappings,
    build_skip_targets_dict,
)

from .weight_loading import (
    is_main_process,
    load_state_dict_from_safetensors,
    add_lora_key_variants,
    broadcast_state_dict,
    load_pretrained_weights,
    load_backbone_weights,
)

from .wandb_setup import (
    WANDB_AVAILABLE,
    is_wandb_available,
    setup_wandb,
    log_metrics,
    log_gpu_memory,
    finish_wandb,
)

__all__ = [
    # Device utilities
    "get_device",
    "get_device_name",
    # Model configs
    "MODEL_CONFIGS",
    "HF_MODEL_MAPPING",
    "get_model_config",
    "get_hf_model_id",
    "get_num_layers",
    "get_hidden_size",
    # Skip mappings
    "generate_skip_mappings",
    "generate_skip_mappings_from_config",
    "get_source_layers_from_mappings",
    "get_target_layers_from_mappings",
    "build_skip_targets_dict",
    # Weight loading
    "is_main_process",
    "load_state_dict_from_safetensors",
    "add_lora_key_variants",
    "broadcast_state_dict",
    "load_pretrained_weights",
    "load_backbone_weights",
    # WandB
    "WANDB_AVAILABLE",
    "is_wandb_available",
    "setup_wandb",
    "log_metrics",
    "log_gpu_memory",
    "finish_wandb",
]
