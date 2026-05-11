"""Skip mapping generation utilities.

This module provides a single source of truth for generating skip mappings
across all training scripts and collaborative modules.
"""

from typing import Any, Dict, List, Optional, Tuple

from ..models.config import Qwen3Config, LlamaConfig, ModelConfig


# Model configurations registry
MODEL_CONFIGS: Dict[str, ModelConfig] = {
    "qwen3": Qwen3Config(),
    "llama": LlamaConfig(),
}

# HuggingFace model ID mapping
HF_MODEL_MAPPING: Dict[str, str] = {
    "qwen3": "Qwen/Qwen3-4B",
    "llama": "meta-llama/Llama-3.2-3B",
}


def get_model_config(model_name: str) -> ModelConfig:
    """Get model configuration by name.

    Args:
        model_name: Model name ("qwen3" or "llama")

    Returns:
        ModelConfig instance

    Raises:
        ValueError: If model_name is not recognized
    """
    model_name = model_name.lower()
    if model_name not in MODEL_CONFIGS:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: {list(MODEL_CONFIGS.keys())}"
        )
    return MODEL_CONFIGS[model_name]


def get_hf_model_id(model_name: str) -> str:
    """Get HuggingFace model ID for a model name.

    Args:
        model_name: Model name ("qwen3" or "llama")

    Returns:
        HuggingFace model ID string

    Raises:
        ValueError: If model_name is not recognized
    """
    model_name = model_name.lower()
    if model_name not in HF_MODEL_MAPPING:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Available models: {list(HF_MODEL_MAPPING.keys())}"
        )
    return HF_MODEL_MAPPING[model_name]


def get_num_layers(model_name: str) -> int:
    """Get number of layers for a model.

    Args:
        model_name: Model name ("qwen3" or "llama")

    Returns:
        Number of transformer layers
    """
    config = get_model_config(model_name)
    return config.num_hidden_layers


def get_hidden_size(model_name: str) -> int:
    """Get hidden size for a model.

    Args:
        model_name: Model name ("qwen3" or "llama")

    Returns:
        Hidden dimension size
    """
    config = get_model_config(model_name)
    return config.hidden_size


def generate_skip_mappings(
    model_name: str,
    skip_distance: int,
    strategy: str = "uniform",
    custom_mappings: Optional[List[Dict[str, int]]] = None,
) -> List[Tuple[int, int]]:
    """Generate skip mappings for a model.

    This is the canonical function for generating skip mappings across
    the entire codebase. It replaces duplicate implementations in:
    - scripts/train.py
    - scripts/distributed_train.py
    - scripts/backbone_server.py
    - scripts/edge_mode_train.py
    - scripts/edge_training_server.py

    Args:
        model_name: Model name ("qwen3" or "llama")
        skip_distance: Distance between source and target layers
        strategy: Skip strategy - "uniform" or "custom"
        custom_mappings: List of {"source": int, "target": int} for custom strategy

    Returns:
        List of (source_layer, target_layer) tuples

    Raises:
        ValueError: If strategy is invalid or custom_mappings not provided for custom

    Example:
        >>> mappings = generate_skip_mappings("qwen3", skip_distance=2)
        >>> print(mappings[:3])
        [(0, 2), (2, 4), (4, 6)]

        >>> custom = [{"source": 0, "target": 4}, {"source": 4, "target": 8}]
        >>> mappings = generate_skip_mappings("qwen3", 4, "custom", custom)
    """
    num_layers = get_num_layers(model_name)

    if strategy == "custom":
        if not custom_mappings:
            raise ValueError("custom_mappings required for 'custom' strategy")

        mappings = []
        for m in custom_mappings:
            source = m["source"]
            target = m["target"]

            # Handle negative indices (e.g., -1 for last layer)
            if target < 0:
                target = num_layers + target
            if source < 0:
                source = num_layers + source

            # Validate bounds
            if source >= num_layers or target >= num_layers:
                raise ValueError(
                    f"Invalid mapping {source} -> {target} "
                    f"for model with {num_layers} layers"
                )
            if source >= target:
                raise ValueError(
                    f"Source layer ({source}) must be less than target layer ({target})"
                )

            mappings.append((source, target))

        return mappings

    elif strategy == "uniform":
        # Generate uniform skip mappings
        mappings = []
        for source in range(0, num_layers - skip_distance, skip_distance):
            target = source + skip_distance
            if target < num_layers:
                mappings.append((source, target))
        return mappings

    else:
        raise ValueError(
            f"Unknown strategy: {strategy}. "
            f"Expected 'uniform' or 'custom'"
        )


def generate_skip_mappings_from_config(config: Any) -> List[Tuple[int, int]]:
    """Generate skip mappings from an ExperimentConfig.

    Convenience function that extracts parameters from config object.

    Args:
        config: ExperimentConfig with model.name, connectors.skip_distance,
                connectors.strategy, and optionally connectors.custom_mappings

    Returns:
        List of (source_layer, target_layer) tuples
    """
    return generate_skip_mappings(
        model_name=config.model.name,
        skip_distance=config.connectors.skip_distance,
        strategy=config.connectors.strategy,
        custom_mappings=config.connectors.custom_mappings,
    )


def get_source_layers_from_mappings(
    mappings: List[Tuple[int, int]]
) -> List[int]:
    """Extract unique source layers from skip mappings.

    Args:
        mappings: List of (source, target) tuples

    Returns:
        Sorted list of unique source layer indices
    """
    return sorted(set(source for source, _ in mappings))


def get_target_layers_from_mappings(
    mappings: List[Tuple[int, int]]
) -> List[int]:
    """Extract unique target layers from skip mappings.

    Args:
        mappings: List of (source, target) tuples

    Returns:
        Sorted list of unique target layer indices
    """
    return sorted(set(target for _, target in mappings))


def build_skip_targets_dict(
    mappings: List[Tuple[int, int]]
) -> Dict[int, List[int]]:
    """Build a dict mapping target layers to their source layers.

    This is useful for the backbone to know which source layers
    contribute to each target layer.

    Args:
        mappings: List of (source, target) tuples

    Returns:
        Dict mapping target_layer -> list of source_layers

    Example:
        >>> mappings = [(0, 2), (2, 4), (4, 6)]
        >>> build_skip_targets_dict(mappings)
        {2: [0], 4: [2], 6: [4]}
    """
    skip_targets: Dict[int, List[int]] = {}
    for source, target in mappings:
        if target not in skip_targets:
            skip_targets[target] = []
        skip_targets[target].append(source)
    return skip_targets


__all__ = [
    "MODEL_CONFIGS",
    "HF_MODEL_MAPPING",
    "get_model_config",
    "get_hf_model_id",
    "get_num_layers",
    "get_hidden_size",
    "generate_skip_mappings",
    "generate_skip_mappings_from_config",
    "get_source_layers_from_mappings",
    "get_target_layers_from_mappings",
    "build_skip_targets_dict",
]
