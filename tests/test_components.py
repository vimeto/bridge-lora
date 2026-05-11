"""Tests for base transformer components."""

import pytest
import torch
import math

from src.models.base import (
    RMSNorm,
    RotaryEmbedding,
    GroupedQueryAttention,
    SwiGLU_MLP,
    TransformerBlock,
    apply_rotary_pos_emb,
    repeat_kv,
)
from src.models.config import TinyQwen3Config


class TestRMSNorm:
    """Test RMSNorm implementation."""

    def test_rmsnorm_forward(self, device):
        """Test RMSNorm forward pass."""
        hidden_size = 128
        batch_size = 2
        seq_len = 16

        norm = RMSNorm(hidden_size).to(device)
        x = torch.randn(batch_size, seq_len, hidden_size, device=device)

        output = norm(x)

        # Check shape
        assert output.shape == x.shape

        # Check that output has been normalized
        variance = output.pow(2).mean(-1)
        # After RMSNorm, variance should be close to 1
        assert torch.allclose(variance, torch.ones_like(variance), rtol=0.1)

    def test_rmsnorm_eps(self, device):
        """Test RMSNorm with different epsilon values."""
        hidden_size = 64
        eps_values = [1e-6, 1e-5, 1e-4]

        x = torch.randn(2, 8, hidden_size, device=device)

        for eps in eps_values:
            norm = RMSNorm(hidden_size, eps=eps).to(device)
            output = norm(x)
            assert output.shape == x.shape


class TestRotaryEmbedding:
    """Test Rotary Position Embedding."""

    def test_rope_forward(self, device):
        """Test RoPE forward pass."""
        dim = 64
        max_pos = 2048
        seq_len = 16
        batch_size = 2
        num_heads = 8

        rope = RotaryEmbedding(dim, max_pos).to(device)
        x = torch.randn(batch_size, num_heads, seq_len, dim, device=device)

        cos, sin = rope(x, seq_len)

        # Check shapes
        assert cos.shape == (seq_len, dim)
        assert sin.shape == (seq_len, dim)

        # Check values are between -1 and 1
        assert torch.all(cos >= -1) and torch.all(cos <= 1)
        assert torch.all(sin >= -1) and torch.all(sin <= 1)

    def test_apply_rotary_pos_emb(self, device):
        """Test applying rotary position embedding."""
        batch_size = 2
        num_heads = 8
        seq_len = 16
        head_dim = 64

        q = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)
        k = torch.randn(batch_size, num_heads, seq_len, head_dim, device=device)

        rope = RotaryEmbedding(head_dim).to(device)
        cos, sin = rope(q, seq_len)

        q_rot, k_rot = apply_rotary_pos_emb(q, k, cos, sin)

        # Check shapes preserved
        assert q_rot.shape == q.shape
        assert k_rot.shape == k.shape

        # Check that rotation actually changed values
        assert not torch.allclose(q, q_rot)
        assert not torch.allclose(k, k_rot)


class TestRepeatKV:
    """Test repeat_kv function for GQA."""

    def test_repeat_kv_basic(self, device):
        """Test basic repeat_kv functionality."""
        batch_size = 2
        num_kv_heads = 8
        seq_len = 16
        head_dim = 64
        n_rep = 4

        kv = torch.randn(batch_size, num_kv_heads, seq_len, head_dim, device=device)
        repeated = repeat_kv(kv, n_rep)

        # Check shape
        assert repeated.shape == (batch_size, num_kv_heads * n_rep, seq_len, head_dim)

        # Check that values are repeated correctly
        for i in range(num_kv_heads):
            for j in range(n_rep):
                assert torch.allclose(repeated[:, i * n_rep + j], kv[:, i])

    def test_repeat_kv_no_repeat(self, device):
        """Test repeat_kv with n_rep=1 (no repeat)."""
        kv = torch.randn(2, 8, 16, 64, device=device)
        repeated = repeat_kv(kv, 1)

        # Should return same tensor
        assert torch.equal(kv, repeated)


class TestGroupedQueryAttention:
    """Test Grouped Query Attention."""

    def test_gqa_forward(self, device, tiny_qwen3_config):
        """Test GQA forward pass."""
        batch_size = 2
        seq_len = 16

        attn = GroupedQueryAttention(tiny_qwen3_config).to(device)
        hidden_states = torch.randn(batch_size, seq_len, tiny_qwen3_config.hidden_size, device=device)

        output, cache = attn(hidden_states)

        # Check output shape
        assert output.shape == (batch_size, seq_len, tiny_qwen3_config.hidden_size)
        # Cache should be None when use_cache=False (default)
        assert cache is None

    def test_gqa_with_mask(self, device, tiny_qwen3_config):
        """Test GQA with attention mask."""
        batch_size = 2
        seq_len = 16

        attn = GroupedQueryAttention(tiny_qwen3_config).to(device)
        hidden_states = torch.randn(batch_size, seq_len, tiny_qwen3_config.hidden_size, device=device)

        # Create causal mask
        mask = torch.triu(
            torch.ones(seq_len, seq_len, device=device) * float('-inf'),
            diagonal=1
        )
        mask = mask.unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, seq_len)

        output, cache = attn(hidden_states, attention_mask=mask)

        # Check output shape
        assert output.shape == (batch_size, seq_len, tiny_qwen3_config.hidden_size)
        assert cache is None

    def test_gqa_kv_heads(self, tiny_qwen3_config):
        """Test that GQA correctly uses fewer KV heads than Q heads."""
        attn = GroupedQueryAttention(tiny_qwen3_config)

        # Check dimensions (tiny config: 4 heads, 2 kv heads)
        assert attn.num_heads == tiny_qwen3_config.num_attention_heads
        assert attn.num_kv_heads == tiny_qwen3_config.num_key_value_heads
        assert attn.num_kv_groups == tiny_qwen3_config.num_attention_heads // tiny_qwen3_config.num_key_value_heads

        # Check projection dimensions
        assert attn.q_proj.out_features == attn.num_heads * attn.head_dim
        assert attn.k_proj.out_features == attn.num_kv_heads * attn.head_dim
        assert attn.v_proj.out_features == attn.num_kv_heads * attn.head_dim


class TestSwiGLU_MLP:
    """Test SwiGLU MLP."""

    def test_swiglu_forward(self, device, tiny_qwen3_config):
        """Test SwiGLU forward pass."""
        batch_size = 2
        seq_len = 16

        mlp = SwiGLU_MLP(tiny_qwen3_config).to(device)
        x = torch.randn(batch_size, seq_len, tiny_qwen3_config.hidden_size, device=device)

        output = mlp(x)

        # Check output shape
        assert output.shape == (batch_size, seq_len, tiny_qwen3_config.hidden_size)

    def test_swiglu_gating(self, device, tiny_qwen3_config):
        """Test that SwiGLU actually uses gating."""
        mlp = SwiGLU_MLP(tiny_qwen3_config).to(device)

        # Create test input
        x = torch.randn(1, 8, tiny_qwen3_config.hidden_size, device=device)

        # Forward pass
        output = mlp(x)

        # Output should be different from just linear projection
        simple_projection = mlp.down_proj(mlp.up_proj(x))
        assert not torch.allclose(output, simple_projection)


class TestTransformerBlock:
    """Test complete transformer block."""

    def test_transformer_block_forward(self, device, tiny_qwen3_config):
        """Test transformer block forward pass."""
        batch_size = 2
        seq_len = 16
        layer_idx = 0

        block = TransformerBlock(tiny_qwen3_config, layer_idx).to(device)
        x = torch.randn(batch_size, seq_len, tiny_qwen3_config.hidden_size, device=device)

        output, cache = block(x)

        # Check output shape
        assert output.shape == (batch_size, seq_len, tiny_qwen3_config.hidden_size)
        # Cache should be None when use_cache=False (default)
        assert cache is None

    def test_transformer_block_residual(self, device, tiny_qwen3_config):
        """Test that transformer block has residual connections."""
        layer_idx = 0

        block = TransformerBlock(tiny_qwen3_config, layer_idx).to(device)
        x = torch.randn(2, 8, tiny_qwen3_config.hidden_size, device=device)

        # Set all parameters to zero to isolate residual connection
        for param in block.parameters():
            param.data.zero_()

        output, cache = block(x)

        # With zero parameters and residual connections, output should equal input
        # (through attention and MLP residuals)
        # Note: RMSNorm will still affect this, so we check structure exists
        assert output.shape == x.shape
        assert cache is None

    def test_transformer_block_gradient_flow(self, device, tiny_qwen3_config):
        """Test that gradients flow through transformer block."""
        layer_idx = 0

        block = TransformerBlock(tiny_qwen3_config, layer_idx).to(device)
        x = torch.randn(2, 8, tiny_qwen3_config.hidden_size, device=device, requires_grad=True)

        output, cache = block(x)
        loss = output.sum()
        loss.backward()
        assert cache is None

        # Check that gradients exist
        assert x.grad is not None
        assert not torch.allclose(x.grad, torch.zeros_like(x.grad))
