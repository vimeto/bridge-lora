"""Configuration file parser and utilities."""

import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from .schema import ExperimentConfig


def load_yaml(config_path: str) -> Dict[str, Any]:
    """
    Load YAML configuration file.

    Args:
        config_path: Path to YAML config file

    Returns:
        Dictionary with configuration

    Raises:
        FileNotFoundError: If config file doesn't exist
        yaml.YAMLError: If YAML is invalid
    """
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    return config if config is not None else {}


def merge_configs(base: Dict[str, Any], override: Dict[str, Any]) -> Dict[str, Any]:
    """
    Recursively merge override config into base config.

    Args:
        base: Base configuration dictionary
        override: Override configuration dictionary

    Returns:
        Merged configuration dictionary
    """
    merged = base.copy()

    for key, value in override.items():
        if key in merged and isinstance(merged[key], dict) and isinstance(value, dict):
            # Recursively merge nested dicts
            merged[key] = merge_configs(merged[key], value)
        else:
            # Override value
            merged[key] = value

    return merged


def load_config(
    config_path: str,
    base_configs: Optional[list] = None,
    overrides: Optional[Dict[str, Any]] = None,
) -> ExperimentConfig:
    """
    Load configuration with support for base configs and overrides.

    Args:
        config_path: Path to main config file
        base_configs: Optional list of base config paths to merge (in order)
        overrides: Optional dictionary of overrides to apply

    Returns:
        Parsed and validated ExperimentConfig

    Example:
        >>> config = load_config(
        ...     "configs/experiments/my_exp.yaml",
        ...     base_configs=["configs/base/training_default.yaml"],
        ...     overrides={"training": {"learning_rate": 2e-4}}
        ... )
    """
    # Start with empty config
    merged_config = {}

    # Merge base configs in order
    if base_configs:
        for base_path in base_configs:
            base = load_yaml(base_path)
            merged_config = merge_configs(merged_config, base)

    # Merge main config
    main_config = load_yaml(config_path)
    merged_config = merge_configs(merged_config, main_config)

    # Apply overrides
    if overrides:
        merged_config = merge_configs(merged_config, overrides)

    # Parse into ExperimentConfig
    config = ExperimentConfig(**merged_config)

    # Validate
    errors = config.validate()
    if errors:
        raise ValueError(f"Invalid configuration:\n" + "\n".join(f"  - {err}" for err in errors))

    return config


def save_config(config: ExperimentConfig, output_path: str) -> None:
    """
    Save configuration to YAML file.

    Args:
        config: ExperimentConfig to save
        output_path: Path to output YAML file
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Convert dataclasses to dict
    config_dict = dataclass_to_dict(config)

    with open(output_path, 'w') as f:
        yaml.dump(config_dict, f, default_flow_style=False, sort_keys=False)


def dataclass_to_dict(obj: Any) -> Any:
    """
    Recursively convert dataclass to dictionary.

    Args:
        obj: Dataclass instance or primitive

    Returns:
        Dictionary representation
    """
    if hasattr(obj, '__dataclass_fields__'):
        # It's a dataclass
        result = {}
        for field_name in obj.__dataclass_fields__:
            value = getattr(obj, field_name)
            result[field_name] = dataclass_to_dict(value)
        return result
    elif isinstance(obj, list):
        return [dataclass_to_dict(item) for item in obj]
    elif isinstance(obj, dict):
        return {key: dataclass_to_dict(value) for key, value in obj.items()}
    else:
        return obj


def config_to_dict(config: ExperimentConfig) -> Dict[str, Any]:
    """
    Convert ExperimentConfig to dictionary for serialization.

    Args:
        config: ExperimentConfig instance

    Returns:
        Dictionary representation
    """
    return dataclass_to_dict(config)


def print_config(config: ExperimentConfig) -> None:
    """
    Pretty print configuration.

    Args:
        config: ExperimentConfig to print
    """
    config_dict = config_to_dict(config)
    yaml_str = yaml.dump(config_dict, default_flow_style=False, sort_keys=False)
    print("=" * 60)
    print("Configuration:")
    print("=" * 60)
    print(yaml_str)
    print("=" * 60)
