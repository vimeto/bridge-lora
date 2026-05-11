"""FFN (Feed-Forward Network) skip connector implementation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from ..config.schema import FFNConnectorConfig


class FFNConnector(nn.Module):
    """
    FFN skip connector for bridging transformer layers.

    Supports:
    - Standard FFN: input -> Linear -> Activation -> Linear -> output
    - GLU-style FFN: input -> (Gate ⊙ Up) -> Down -> output
    - Configurable activation functions
    - Optional layer normalization
    """

    def __init__(
        self,
        hidden_size: int,
        config: FFNConnectorConfig,
    ):
        """
        Initialize FFN connector.

        Args:
            hidden_size: Hidden dimension of the model
            config: FFN configuration (hidden_dim, activation, use_glu, etc.)
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.hidden_dim = config.hidden_dim
        self.use_glu = config.use_glu
        self.activation_name = config.activation

        # Get activation function
        self.activation = self._get_activation(config.activation)

        # Layer normalization (optional)
        self.layer_norm = nn.LayerNorm(hidden_size) if config.layer_norm else None

        if config.use_glu:
            # GLU-style: gate_proj + up_proj + down_proj
            self.gate_proj = nn.Linear(hidden_size, self.hidden_dim, bias=False)
            self.up_proj = nn.Linear(hidden_size, self.hidden_dim, bias=False)
            self.down_proj = nn.Linear(self.hidden_dim, hidden_size, bias=False)
        else:
            # Standard FFN: up + down
            self.up_proj = nn.Linear(hidden_size, self.hidden_dim, bias=False)
            self.down_proj = nn.Linear(self.hidden_dim, hidden_size, bias=False)
            self.gate_proj = None

        # Dropout (optional)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else None

        self._initialize_weights()

    def _get_activation(self, activation: str):
        """Get activation function by name."""
        if activation == "silu":
            return F.silu
        elif activation == "gelu":
            return F.gelu
        elif activation == "relu":
            return F.relu
        elif activation == "swiglu":
            # SwiGLU is handled in forward (requires gating)
            return F.silu
        else:
            raise ValueError(f"Unknown activation: {activation}")

    def _initialize_weights(self):
        """Initialize weights following standard practices."""
        # Initialize all linear layers
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        # Zero-initialize the output projection so the connector starts as identity
        # This ensures the model behaves exactly like the pretrained model at step 0
        nn.init.zeros_(self.down_proj.weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Apply FFN transformation to skip connection.

        Args:
            hidden_states: Input tensor from source layer (batch, seq_len, hidden_size)

        Returns:
            Delta to add to target hidden states (batch, seq_len, hidden_size)

        Note:
            This returns only the FFN transformation delta, not input + delta.
            The residual is added by the model's forward pass, not here.
            At initialization (down_proj=0), this returns zeros, so the model
            behaves exactly like the pretrained model.
        """
        # Optional input layer norm
        if self.layer_norm:
            hidden_states = self.layer_norm(hidden_states)

        if self.use_glu or self.activation_name == "swiglu":
            # GLU-style: (gate ⊙ up) -> down
            gate = self.activation(self.gate_proj(hidden_states))
            up = self.up_proj(hidden_states)
            hidden_states = gate * up
        else:
            # Standard FFN: up -> activation -> down
            hidden_states = self.up_proj(hidden_states)
            hidden_states = self.activation(hidden_states)

        if self.dropout is not None:
            hidden_states = self.dropout(hidden_states)

        hidden_states = self.down_proj(hidden_states)

        # Return only the delta, NOT input + delta
        # The model's forward pass adds this to the target layer's hidden states
        return hidden_states

    def extra_repr(self) -> str:
        """String representation for debugging."""
        return (
            f"hidden_size={self.hidden_size}, "
            f"hidden_dim={self.hidden_dim}, "
            f"activation={self.activation_name}, "
            f"use_glu={self.use_glu}"
        )
