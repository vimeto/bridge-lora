"""LoRA (Low-Rank Adaptation) skip connector implementation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from .config import LoRAConfig


class LoRAConnector(nn.Module):
    """
    LoRA skip connector for bridging transformer layers.

    Uses low-rank decomposition: output = input + (input @ A @ B) * scaling
    where A is (hidden_size, rank) and B is (rank, hidden_size).

    This allows skipping intermediate layers with minimal parameters.
    For rank=2 and hidden_size=2560, this adds only 2*2560*2 = 10,240 parameters.
    """

    def __init__(
        self,
        hidden_size: int,
        config: LoRAConfig,
    ):
        """
        Initialize LoRA connector.

        Args:
            hidden_size: Hidden dimension of the model
            config: LoRA configuration (rank, alpha, dropout)
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.rank = config.rank
        self.alpha = config.alpha
        self.scaling = config.get_scaling()

        # LoRA matrices
        # A: project down to low rank
        self.lora_A = nn.Linear(hidden_size, self.rank, bias=False)
        # B: project back up to hidden size
        self.lora_B = nn.Linear(self.rank, hidden_size, bias=False)

        # Dropout (optional)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else None

        self._initialize_weights()

    def _initialize_weights(self):
        """
        Initialize LoRA weights.

        Following standard LoRA initialization:
        - A: kaiming_uniform (random initialization)
        - B: zeros (so initially LoRA contributes nothing)
        """
        nn.init.kaiming_uniform_(self.lora_A.weight, a=5**0.5)
        nn.init.zeros_(self.lora_B.weight)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Apply LoRA transformation to skip connection.

        Args:
            hidden_states: Input tensor from source layer (batch, seq_len, hidden_size)

        Returns:
            Delta to add to target hidden states (batch, seq_len, hidden_size)

        Note:
            This returns only the LoRA delta, not input + delta.
            The residual is added by the model's forward pass, not here.
            At initialization (B=0), this returns zeros, so the model
            behaves exactly like the pretrained model.
        """
        # Apply LoRA: input @ A @ B * scaling
        # A: (batch, seq_len, hidden_size) -> (batch, seq_len, rank)
        # B: (batch, seq_len, rank) -> (batch, seq_len, hidden_size)
        lora_output = self.lora_A(hidden_states)

        if self.dropout is not None:
            lora_output = self.dropout(lora_output)

        lora_output = self.lora_B(lora_output)

        # Return only the delta (scaled), NOT input + delta
        # The model's forward pass adds this to the target layer's hidden states
        return lora_output * self.scaling

    def extra_repr(self) -> str:
        """String representation for debugging."""
        return f"hidden_size={self.hidden_size}, rank={self.rank}, alpha={self.alpha}, scaling={self.scaling:.2f}"
