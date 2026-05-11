"""Base transformer components and shared utilities."""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Optional, Tuple, Dict, Callable

from .config import ModelConfig


# Type alias for KV cache: tuple of (key_states, value_states)
KVCache = Tuple[torch.Tensor, torch.Tensor]


def prepare_causal_mask(
    attention_mask: torch.Tensor,
    batch_size: int,
    seq_len: int,
    total_seq_len: int,
) -> torch.Tensor:
    """Prepare causal attention mask with KV cache support.

    Args:
        attention_mask: Mask of shape (batch_size, total_seq_len) where 1=attend, 0=mask
        batch_size: Batch size
        seq_len: Query sequence length (current tokens being processed)
        total_seq_len: Total key/value sequence length (including cached tokens)

    Returns:
        4D attention mask of shape (batch_size, 1, seq_len, total_seq_len)
    """
    device = attention_mask.device
    past_length = total_seq_len - seq_len

    # Create causal mask using triu for efficiency
    causal_mask = torch.triu(
        torch.ones((seq_len, total_seq_len), dtype=torch.bool, device=device),
        diagonal=past_length + 1,
    )

    # Expand attention mask to 4D
    expanded_mask = attention_mask[:, None, None, :].expand(batch_size, 1, seq_len, total_seq_len)

    # Combine masks
    combined_mask = expanded_mask.masked_fill(causal_mask, 0).float()
    combined_mask = (1.0 - combined_mask) * torch.finfo(combined_mask.dtype).min

    return combined_mask


def count_parameters(module: nn.Module) -> Dict[str, int]:
    """Count trainable and frozen parameters efficiently (single pass).

    Args:
        module: PyTorch module to count parameters for

    Returns:
        Dictionary with 'trainable', 'frozen', 'total', and 'trainable_pct' keys
    """
    trainable = 0
    frozen = 0
    for p in module.parameters():
        n = p.numel()
        if p.requires_grad:
            trainable += n
        else:
            frozen += n
    total = trainable + frozen
    return {
        "trainable": trainable,
        "frozen": frozen,
        "total": total,
        "trainable_pct": 100.0 * trainable / total if total > 0 else 0.0,
    }


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization."""

    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class RotaryEmbedding(nn.Module):
    """Rotary Position Embedding (RoPE)."""

    def __init__(self, dim: int, max_position_embeddings: int = 2048, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base

        # Precompute inv_freq
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, seq_len: Optional[int] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x: Input tensor of shape (batch_size, num_heads, seq_len, head_dim)
            seq_len: Sequence length

        Returns:
            Tuple of (cos, sin) tensors for rotary embedding
        """
        if seq_len is None:
            seq_len = x.shape[-2]

        # Create position indices
        t = torch.arange(seq_len, device=x.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        # Different from standard: repeat instead of concat for consistency with HF
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos()
        sin = emb.sin()
        return cos.to(x.dtype), sin.to(x.dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dims of the input."""
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply rotary position embedding to query and key tensors.

    Args:
        q: Query tensor of shape (batch_size, num_heads, seq_len, head_dim)
        k: Key tensor of shape (batch_size, num_kv_heads, seq_len, head_dim)
        cos: Cosine tensor of shape (max_seq_len, head_dim)
        sin: Sine tensor of shape (max_seq_len, head_dim)
        position_offset: Starting position for RoPE (used with KV cache)

    Returns:
        Rotated (query, key) tensors
    """
    seq_len = q.shape[2]
    # Slice cos/sin to the correct positions
    cos = cos[position_offset : position_offset + seq_len]
    sin = sin[position_offset : position_offset + seq_len]

    # Ensure cos and sin have the right shape
    cos = cos.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, dim)
    sin = sin.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, dim)

    q_embed = (q * cos) + (rotate_half(q) * sin)
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Repeat key/value tensors for Grouped Query Attention.

    Args:
        hidden_states: Tensor of shape (batch, num_kv_heads, seq_len, head_dim)
        n_rep: Number of times to repeat each KV head

    Returns:
        Tensor of shape (batch, num_kv_heads * n_rep, seq_len, head_dim)
    """
    batch, num_kv_heads, seq_len, head_dim = hidden_states.shape
    if n_rep == 1:
        return hidden_states
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, seq_len, head_dim
    )
    return hidden_states.reshape(batch, num_kv_heads * n_rep, seq_len, head_dim)


class GroupedQueryAttention(nn.Module):
    """Grouped Query Attention (GQA) with RoPE and KV cache support."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.head_dim = config.get_head_dim()
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        # Projections
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=config.attention_bias)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=config.attention_bias)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=config.attention_bias)

        # Q/K normalization (used by Qwen3)
        self.use_qk_norm = getattr(config, "use_qk_norm", False)
        if self.use_qk_norm:
            self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

        # RoPE
        self.rotary_emb = RotaryEmbedding(
            self.head_dim,
            max_position_embeddings=config.max_position_embeddings,
            base=config.rope_theta,
        )

        self.attention_dropout = config.attention_dropout

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_value: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        """
        Args:
            hidden_states: Input tensor of shape (batch_size, seq_len, hidden_size)
            attention_mask: Attention mask of shape (batch_size, 1, seq_len, kv_seq_len)
            position_ids: Position IDs (not used with RoPE, kept for compatibility)
            past_key_value: Cached (key, value) from previous steps
            use_cache: Whether to return updated cache

        Returns:
            Tuple of (output tensor, optional updated cache)
        """
        batch_size, seq_len, _ = hidden_states.shape

        # Project to Q, K, V
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)

        # Reshape to (batch, seq_len, num_heads, head_dim)
        query_states = query_states.view(batch_size, seq_len, self.num_heads, self.head_dim)
        key_states = key_states.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)
        value_states = value_states.view(batch_size, seq_len, self.num_kv_heads, self.head_dim)

        # Apply Q/K normalization BEFORE transpose (Qwen3)
        if self.use_qk_norm:
            query_states = self.q_norm(query_states)
            key_states = self.k_norm(key_states)

        # Now transpose to (batch, num_heads, seq_len, head_dim)
        query_states = query_states.transpose(1, 2)
        key_states = key_states.transpose(1, 2)
        value_states = value_states.transpose(1, 2)

        # Determine position offset for RoPE when using cache
        kv_seq_len = seq_len
        position_offset = 0
        if past_key_value is not None:
            position_offset = past_key_value[0].shape[2]
            kv_seq_len += position_offset

        # Apply RoPE with position offset
        cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
        query_states, key_states = apply_rotary_pos_emb(
            query_states, key_states, cos, sin, position_offset=position_offset
        )

        # Concatenate with cached KV if available
        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)

        # Update cache if needed
        new_cache = (key_states, value_states) if use_cache else None

        # Repeat KV heads for GQA
        key_states_expanded = repeat_kv(key_states, self.num_kv_groups)
        value_states_expanded = repeat_kv(value_states, self.num_kv_groups)

        # Attention
        attn_weights = torch.matmul(query_states, key_states_expanded.transpose(2, 3)) / math.sqrt(self.head_dim)

        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask

        # Softmax and dropout
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = F.dropout(attn_weights, p=self.attention_dropout, training=self.training)

        # Apply attention to values
        attn_output = torch.matmul(attn_weights, value_states_expanded)

        # Reshape and project
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_len, self.num_heads * self.head_dim)
        attn_output = self.o_proj(attn_output)

        return attn_output, new_cache


class SwiGLU_MLP(nn.Module):
    """SwiGLU MLP with gating mechanism."""

    def __init__(self, config: ModelConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size

        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)
        self.act_fn = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        SwiGLU forward pass: down_proj(silu(gate_proj(x)) * up_proj(x))

        Args:
            x: Input tensor of shape (batch_size, seq_len, hidden_size)

        Returns:
            Output tensor of shape (batch_size, seq_len, hidden_size)
        """
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    """Single transformer block with pre-normalization, KV cache, and gradient checkpointing support."""

    def __init__(self, config: ModelConfig, layer_idx: int):
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = config.hidden_size

        # Pre-norm
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Attention and MLP
        self.self_attn = GroupedQueryAttention(config)
        self.mlp = SwiGLU_MLP(config)

        # Gradient checkpointing flag (set externally)
        self.gradient_checkpointing = False

    def _attention_forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Forward through attention without cache (for gradient checkpointing)."""
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, _ = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=None,
            use_cache=False,
        )
        return residual + hidden_states

    def _mlp_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Forward through MLP (for gradient checkpointing)."""
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        return residual + hidden_states

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_value: Optional[KVCache] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[KVCache]]:
        """
        Args:
            hidden_states: Input tensor of shape (batch_size, seq_len, hidden_size)
            attention_mask: Attention mask
            position_ids: Position IDs
            past_key_value: Cached (key, value) from previous steps
            use_cache: Whether to return updated cache

        Returns:
            Tuple of (output tensor, optional updated cache)
        """
        # Gradient checkpointing during training (incompatible with KV cache)
        if self.gradient_checkpointing and self.training and not use_cache:
            # Checkpoint attention
            hidden_states = checkpoint(
                self._attention_forward,
                hidden_states,
                attention_mask,
                position_ids,
                use_reentrant=False,
            )
            # Checkpoint MLP
            hidden_states = checkpoint(
                self._mlp_forward,
                hidden_states,
                use_reentrant=False,
            )
            return hidden_states, None

        # Standard forward pass
        # Self-attention with residual
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, new_cache = self.self_attn(
            hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states

        # MLP with residual
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, new_cache


def enable_gradient_checkpointing(
    model: nn.Module,
    checkpoint_every_n_layers: Optional[int] = None,
) -> None:
    """Enable gradient checkpointing for transformer blocks in a model.

    Args:
        model: Model containing TransformerBlock layers
        checkpoint_every_n_layers: Only checkpoint every N layers (None = all layers)
    """
    layer_count = 0
    for module in model.modules():
        if isinstance(module, TransformerBlock):
            if checkpoint_every_n_layers is None or layer_count % checkpoint_every_n_layers == 0:
                module.gradient_checkpointing = True
            layer_count += 1


def disable_gradient_checkpointing(model: nn.Module) -> None:
    """Disable gradient checkpointing for all transformer blocks in a model."""
    for module in model.modules():
        if isinstance(module, TransformerBlock):
            module.gradient_checkpointing = False
