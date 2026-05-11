"""Connector configuration dataclasses."""

from dataclasses import dataclass
from typing import List, Optional


@dataclass
class LoRAConfig:
    """Configuration for LoRA skip connector."""

    # LoRA hyperparameters
    rank: int = 2  # Rank of LoRA matrices (very small for initial experiments)
    alpha: float = 4.0  # Scaling factor (typically 2*rank)
    dropout: float = 0.0  # Dropout probability

    # Skip pattern configuration
    skip_distance: int = 2  # Number of layers to skip (e.g., 2 means layer 1→3)
    insert_at_layers: Optional[List[int]] = None  # Which layers get LoRA connectors

    def get_scaling(self) -> float:
        """Get LoRA scaling factor (alpha/rank)."""
        return self.alpha / self.rank


@dataclass
class SkipModelConfig:
    """Configuration for skip-enabled models."""

    # Connector configuration
    lora_config: LoRAConfig

    # Which layers have skip connectors
    # If None, connectors are added to all layers where skip_distance makes sense
    skip_layers: Optional[List[int]] = None

    def __post_init__(self):
        """Initialize skip layers if not provided."""
        if self.skip_layers is None and self.lora_config.insert_at_layers is not None:
            self.skip_layers = self.lora_config.insert_at_layers
