"""Transformer block skip connector implementation."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional

from ..config.schema import TransformerConnectorConfig
from ..models.base import RMSNorm


class TransformerConnector(nn.Module):
    """
    Mini transformer block connector for skip connections.

    Consists of:
    - Multi-head self-attention (with optional sliding window)
    - Optional FFN layer
    - Layer normalization
    - Residual connections
    """

    def __init__(
        self,
        hidden_size: int,
        config: TransformerConnectorConfig,
    ):
        """
        Initialize Transformer connector.

        Args:
            hidden_size: Hidden dimension of the model
            config: Transformer connector configuration
        """
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = config.num_heads
        self.head_dim = config.head_dim
        self.use_sliding_window = config.use_sliding_window
        self.window_size = config.window_size
        self.inner_hidden_size = config.bottleneck_dim or hidden_size
        self.tie_projections = config.tie_projections

        # Attention components
        self.input_down_proj = (
            nn.Linear(hidden_size, self.inner_hidden_size, bias=False)
            if self.inner_hidden_size != hidden_size
            else None
        )
        self.input_up_proj = (
            None
            if self.inner_hidden_size == hidden_size or self.tie_projections
            else nn.Linear(self.inner_hidden_size, hidden_size, bias=False)
        )

        # QKV projections operate on inner_hidden_size
        self.q_proj = nn.Linear(self.inner_hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.inner_hidden_size, self.num_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.inner_hidden_size, self.num_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.inner_hidden_size, bias=False)

        # Normalization
        self.input_norm = RMSNorm(hidden_size)

        # Optional FFN
        self.has_ffn = config.has_ffn
        if self.has_ffn:
            self.post_attention_norm = RMSNorm(hidden_size)
            # Use FFN config if provided
            if config.ffn_config:
                ffn_hidden_dim = config.ffn_config.hidden_dim
                use_glu = config.ffn_config.use_glu
                activation = config.ffn_config.activation

                if use_glu or activation == "swiglu":
                    self.gate_proj = nn.Linear(hidden_size, ffn_hidden_dim, bias=False)
                    self.up_proj = nn.Linear(hidden_size, ffn_hidden_dim, bias=False)
                else:
                    self.gate_proj = None
                    self.up_proj = nn.Linear(hidden_size, ffn_hidden_dim, bias=False)

                self.down_proj = nn.Linear(ffn_hidden_dim, hidden_size, bias=False)
                self.ffn_activation = activation
                self.ffn_use_glu = use_glu
            else:
                # Default FFN: hidden_size -> 4*hidden_size -> hidden_size
                ffn_hidden_dim = 4 * hidden_size
                self.gate_proj = nn.Linear(hidden_size, ffn_hidden_dim, bias=False)
                self.up_proj = nn.Linear(hidden_size, ffn_hidden_dim, bias=False)
                self.down_proj = nn.Linear(ffn_hidden_dim, hidden_size, bias=False)
                self.ffn_activation = "silu"
                self.ffn_use_glu = True

        # Dropout
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else None

        self._initialize_weights()

    def _initialize_weights(self):
        """Initialize weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

        # Zero-initialize output projections for identity behavior at start
        nn.init.zeros_(self.o_proj.weight)
        if self.has_ffn:
            nn.init.zeros_(self.down_proj.weight)

    def _apply_attention(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply multi-head self-attention.

        Args:
            hidden_states: Input tensor (batch, seq_len, hidden_size)

        Returns:
            Attention output (batch, seq_len, hidden_size)
        """
        batch_size, seq_len, _ = hidden_states.shape

        # Optional bottleneck projection
        if self.input_down_proj is not None:
            hidden_states = self.input_down_proj(hidden_states)

        # Project to Q, K, V
        q = self.q_proj(hidden_states)
        k = self.k_proj(hidden_states)
        v = self.v_proj(hidden_states)

        # Reshape to (batch, num_heads, seq_len, head_dim)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)

        # Scaled dot-product attention
        scale = self.head_dim ** -0.5
        attn_weights = torch.matmul(q, k.transpose(-2, -1)) * scale

        # Apply causal mask
        causal_mask = torch.triu(
            torch.ones((seq_len, seq_len), dtype=torch.bool, device=hidden_states.device),
            diagonal=1,
        )
        attn_weights = attn_weights.masked_fill(causal_mask, float('-inf'))

        # Apply sliding window mask if configured
        if self.use_sliding_window and self.window_size:
            # Create sliding window mask
            window_mask = torch.ones((seq_len, seq_len), dtype=torch.bool, device=hidden_states.device)
            for i in range(seq_len):
                window_start = max(0, i - self.window_size)
                window_mask[i, window_start:i+1] = False
            attn_weights = attn_weights.masked_fill(window_mask, float('-inf'))

        attn_weights = F.softmax(attn_weights, dim=-1)

        if self.dropout is not None:
            attn_weights = self.dropout(attn_weights)

        # Apply attention to values
        attn_output = torch.matmul(attn_weights, v)

        # Reshape back to (batch, seq_len, hidden_size)
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.view(batch_size, seq_len, self.num_heads * self.head_dim)

        # Output projection
        attn_output = self.o_proj(attn_output)

        # Optional up-projection back to model hidden size
        if self.input_down_proj is not None:
            if self.tie_projections:
                # Use the transpose of the down projection weight
                attn_output = attn_output @ self.input_down_proj.weight
            else:
                attn_output = self.input_up_proj(attn_output)

        return attn_output

    def _apply_ffn(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Apply feed-forward network.

        Args:
            hidden_states: Input tensor (batch, seq_len, hidden_size)

        Returns:
            FFN output (batch, seq_len, hidden_size)
        """
        if self.ffn_use_glu:
            # GLU-style FFN
            if self.ffn_activation == "silu":
                gate = F.silu(self.gate_proj(hidden_states))
            elif self.ffn_activation == "gelu":
                gate = F.gelu(self.gate_proj(hidden_states))
            else:
                gate = F.relu(self.gate_proj(hidden_states))

            up = self.up_proj(hidden_states)
            hidden_states = gate * up
        else:
            # Standard FFN
            hidden_states = self.up_proj(hidden_states)
            if self.ffn_activation == "silu":
                hidden_states = F.silu(hidden_states)
            elif self.ffn_activation == "gelu":
                hidden_states = F.gelu(hidden_states)
            else:
                hidden_states = F.relu(hidden_states)

        hidden_states = self.down_proj(hidden_states)

        if self.dropout is not None:
            hidden_states = self.dropout(hidden_states)

        return hidden_states

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Apply transformer block to skip connection.

        Args:
            hidden_states: Input tensor from source layer (batch, seq_len, hidden_size)

        Returns:
            Delta to add to target hidden states (batch, seq_len, hidden_size)

        Note:
            This returns only the transformation delta, not input + delta.
            The residual is added by the model's forward pass, not here.
            At initialization (o_proj=0, down_proj=0), this returns zeros,
            so the model behaves exactly like the pretrained model.
        """
        # Store original input
        original_input = hidden_states

        # Input normalization + attention (internal residual for transformer processing)
        residual = hidden_states
        hidden_states = self.input_norm(hidden_states)
        hidden_states = self._apply_attention(hidden_states)
        hidden_states = residual + hidden_states

        # Optional FFN with internal residual
        if self.has_ffn:
            residual = hidden_states
            hidden_states = self.post_attention_norm(hidden_states)
            hidden_states = self._apply_ffn(hidden_states)
            hidden_states = residual + hidden_states

        # Return only the delta (difference from original input)
        # The model's forward pass adds this to the target layer's hidden states
        return hidden_states - original_input

    def extra_repr(self) -> str:
        """String representation for debugging."""
        return (
            f"num_heads={self.num_heads}, "
            f"head_dim={self.head_dim}, "
            f"has_ffn={self.has_ffn}, "
            f"sliding_window={self.use_sliding_window}, "
            f"bottleneck={self.inner_hidden_size}, "
            f"tied_proj={self.tie_projections}"
        )
