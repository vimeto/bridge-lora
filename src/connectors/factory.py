"""Factory for creating connectors from configuration."""

from typing import Dict, List, Optional, Tuple, Union, Any
import torch
import torch.nn as nn

from ..config.schema import (
    ExperimentConfig,
    LoRAConnectorConfig,
    FFNConnectorConfig,
    TransformerConnectorConfig,
)
from .lora import LoRAConnector
from .ffn import FFNConnector
from .transformer import TransformerConnector


def create_connector(
    connector_type: str,
    hidden_size: int,
    config: Union[LoRAConnectorConfig, FFNConnectorConfig, TransformerConnectorConfig],
) -> nn.Module:
    """
    Create a connector from configuration.

    Args:
        connector_type: Type of connector ('lora', 'ffn', 'transformer')
        hidden_size: Hidden dimension of the model
        config: Connector-specific configuration

    Returns:
        Connector module instance

    Raises:
        ValueError: If connector_type is invalid or config doesn't match type

    Example:
        >>> config = LoRAConnectorConfig(rank=4, alpha=8.0)
        >>> connector = create_connector('lora', 2560, config)
    """
    connector_type = connector_type.lower()

    if connector_type == "lora":
        if not isinstance(config, LoRAConnectorConfig):
            raise ValueError(f"Expected LoRAConnectorConfig, got {type(config)}")
        return LoRAConnector(hidden_size, config)

    elif connector_type == "ffn":
        if not isinstance(config, FFNConnectorConfig):
            raise ValueError(f"Expected FFNConnectorConfig, got {type(config)}")
        return FFNConnector(hidden_size, config)

    elif connector_type == "transformer":
        if not isinstance(config, TransformerConnectorConfig):
            raise ValueError(f"Expected TransformerConnectorConfig, got {type(config)}")
        return TransformerConnector(hidden_size, config)

    else:
        raise ValueError(
            f"Unknown connector type: {connector_type}. "
            f"Expected one of: 'lora', 'ffn', 'transformer'"
        )


def create_connectors_from_config(
    config: ExperimentConfig,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    verbose: bool = True,
) -> Dict[int, nn.Module]:
    """Create all connector modules from experiment config.

    This is the canonical function for creating connectors from config,
    replacing duplicate implementations in:
    - scripts/train.py
    - scripts/edge_training_server.py
    - scripts/edge_mode_train.py

    Args:
        config: ExperimentConfig with model.name, connectors settings
        device: Target device for connectors
        dtype: Target dtype for connectors
        verbose: Whether to print creation info

    Returns:
        Dict mapping source layer index to connector module

    Example:
        >>> connectors = create_connectors_from_config(config, device="cuda:0")
        >>> print(f"Created {len(connectors)} connectors")
    """
    from ..utils.skip_mappings import (
        generate_skip_mappings_from_config,
        get_hidden_size,
    )

    # Get hidden size for model
    hidden_size = get_hidden_size(config.model.name)

    # Get skip mappings
    skip_mappings = generate_skip_mappings_from_config(config)

    # Create connectors
    connectors: Dict[int, nn.Module] = {}
    for source, target in skip_mappings:
        # Get config for this layer (handles uniform, mixed, custom strategies)
        layer_config = config.connectors.get_config_for_layer(source)
        if layer_config is None:
            continue

        connector_type, connector_cfg = layer_config
        connector = create_connector(connector_type, hidden_size, connector_cfg)
        connector = connector.to(device=device, dtype=dtype)
        connectors[source] = connector

        if verbose:
            print(f"  Created {connector_type} connector for layer {source} -> {target}")

    if verbose:
        total_params = sum(
            p.numel() for c in connectors.values() for p in c.parameters()
        )
        trainable_params = sum(
            p.numel() for c in connectors.values()
            for p in c.parameters() if p.requires_grad
        )
        print(f"  Total connector parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")

    return connectors


def create_skip_mappings_with_connectors(
    config: ExperimentConfig,
    device: str = "cpu",
    dtype: torch.dtype = torch.float32,
    verbose: bool = True,
) -> List[Tuple[int, int, nn.Module]]:
    """Create skip mappings with connector modules attached.

    This returns the format expected by SkipQwen3ForCausalLM and similar models:
    a list of (source_layer, target_layer, connector_module) tuples.

    Args:
        config: ExperimentConfig with model.name, connectors settings
        device: Target device for connectors
        dtype: Target dtype for connectors
        verbose: Whether to print creation info

    Returns:
        List of (source, target, connector) tuples
    """
    from ..utils.skip_mappings import (
        generate_skip_mappings_from_config,
        get_hidden_size,
    )

    hidden_size = get_hidden_size(config.model.name)
    skip_mappings = generate_skip_mappings_from_config(config)

    result: List[Tuple[int, int, nn.Module]] = []
    for source, target in skip_mappings:
        layer_config = config.connectors.get_config_for_layer(source)
        if layer_config is None:
            continue

        connector_type, connector_cfg = layer_config
        connector = create_connector(connector_type, hidden_size, connector_cfg)
        connector = connector.to(device=device, dtype=dtype)
        result.append((source, target, connector))

        if verbose:
            print(f"  Created {connector_type} connector for layer {source} -> {target}")

    return result


__all__ = [
    "create_connector",
    "create_connectors_from_config",
    "create_skip_mappings_with_connectors",
]
