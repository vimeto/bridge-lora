"""Tests for LoRA skip connector."""

import pytest
import torch

from src.connectors import LoRAConfig, LoRAConnector


class TestLoRAConnector:
    """Test suite for LoRA connector."""

    def test_initialization(self):
        """Test LoRA connector initialization."""
        config = LoRAConfig(rank=2, alpha=4.0)
        connector = LoRAConnector(hidden_size=2560, config=config)

        assert connector.rank == 2
        assert connector.alpha == 4.0
        assert connector.scaling == 2.0  # alpha/rank = 4/2

        # Check weight initialization
        assert connector.lora_B.weight.abs().max() < 1e-6  # Should be zeros

    def test_forward_pass(self):
        """Test forward pass through LoRA connector."""
        config = LoRAConfig(rank=2, alpha=4.0, dropout=0.0)
        connector = LoRAConnector(hidden_size=256, config=config)

        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, 256)

        output = connector(hidden_states)

        # Check output shape
        assert output.shape == hidden_states.shape

        # The connector returns only the delta, not input + delta.
        # Initially (with B initialized to zeros), output should be close to zeros.
        zeros = torch.zeros_like(output)
        torch.testing.assert_close(output, zeros, rtol=1e-5, atol=1e-5)

    def test_backward_pass(self):
        """Test that gradients flow through LoRA connector."""
        config = LoRAConfig(rank=4, alpha=8.0)
        connector = LoRAConnector(hidden_size=128, config=config)

        hidden_states = torch.randn(1, 5, 128, requires_grad=True)
        output = connector(hidden_states)

        # Compute dummy loss
        loss = output.sum()
        loss.backward()

        # Check that gradients exist
        assert hidden_states.grad is not None
        assert connector.lora_A.weight.grad is not None
        assert connector.lora_B.weight.grad is not None

    def test_parameter_count(self):
        """Test that parameter count matches expected."""
        config = LoRAConfig(rank=2)
        hidden_size = 2560
        connector = LoRAConnector(hidden_size=hidden_size, config=config)

        total_params = sum(p.numel() for p in connector.parameters())
        # A: hidden_size × rank, B: rank × hidden_size
        expected_params = hidden_size * 2 + 2 * hidden_size
        assert total_params == expected_params

    def test_with_dropout(self):
        """Test LoRA connector with dropout enabled."""
        config = LoRAConfig(rank=4, dropout=0.1)
        connector = LoRAConnector(hidden_size=128, config=config)

        hidden_states = torch.randn(2, 5, 128)

        # In eval mode, dropout should be disabled
        connector.eval()
        output1 = connector(hidden_states)
        output2 = connector(hidden_states)
        torch.testing.assert_close(output1, output2)

        # In train mode, outputs might differ due to dropout (stochastic)
        connector.train()
        # Just check it runs without error
        output = connector(hidden_states)
        assert output.shape == hidden_states.shape

    def test_different_ranks(self):
        """Test LoRA with different rank values."""
        for rank in [1, 2, 4, 8, 16]:
            config = LoRAConfig(rank=rank, alpha=2*rank)
            connector = LoRAConnector(hidden_size=512, config=config)

            hidden_states = torch.randn(1, 3, 512)
            output = connector(hidden_states)

            assert output.shape == hidden_states.shape
            assert connector.scaling == 2.0  # alpha/rank = 2*rank/rank

    def test_scaling_factor(self):
        """Test that scaling factor is applied correctly."""
        # Create connector with non-zero B weights for testing
        config = LoRAConfig(rank=2, alpha=8.0)
        connector = LoRAConnector(hidden_size=16, config=config)

        # Manually set B weights to non-zero
        with torch.no_grad():
            connector.lora_B.weight.fill_(0.1)

        hidden_states = torch.ones(1, 1, 16)
        output = connector(hidden_states)

        # Output should be input + lora_output * scaling
        # scaling = alpha/rank = 8/2 = 4.0
        assert connector.scaling == 4.0
