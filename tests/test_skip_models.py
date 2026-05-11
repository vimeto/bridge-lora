"""Tests for skip-enabled models."""

import pytest
import torch

from src.models.config import TinyQwen3Config, TinyLlamaConfig
from src.models.skip_qwen3 import SkipQwen3Model, SkipQwen3ForCausalLM
from src.models.skip_llama import SkipLlamaModel, SkipLlamaForCausalLM
from src.connectors import LoRAConfig


class TestSkipQwen3Model:
    """Test suite for skip-enabled Qwen3 model."""

    def test_initialization(self, tiny_qwen3_config):
        """Test skip model initialization."""
        lora_config = LoRAConfig(rank=2, skip_distance=2)

        model = SkipQwen3Model(tiny_qwen3_config, lora_config)

        # Check that skip connectors were created
        assert len(model.skip_connectors) == tiny_qwen3_config.num_hidden_layers - lora_config.skip_distance
        assert len(model.skip_layers) == tiny_qwen3_config.num_hidden_layers - lora_config.skip_distance

    def test_custom_skip_layers(self, tiny_qwen3_config):
        """Test initialization with custom skip layers."""
        lora_config = LoRAConfig(rank=2, skip_distance=2)
        skip_layers = [0, 1]  # Only add connectors to these layers (tiny model has 4 layers)

        model = SkipQwen3Model(tiny_qwen3_config, lora_config, skip_layers=skip_layers)

        assert len(model.skip_connectors) == len(skip_layers)
        assert model.skip_layers == skip_layers

    def test_parameter_freezing(self, tiny_qwen3_config):
        """Test that base model parameters are frozen."""
        lora_config = LoRAConfig(rank=2)

        model = SkipQwen3Model(tiny_qwen3_config, lora_config)

        # Check that embeddings are frozen
        for param in model.embed_tokens.parameters():
            assert not param.requires_grad

        # Check that transformer layers are frozen
        for layer in model.layers:
            for param in layer.parameters():
                assert not param.requires_grad

        # Check that norm is frozen
        for param in model.norm.parameters():
            assert not param.requires_grad

        # Check that LoRA connectors are trainable
        for connector in model.skip_connectors.values():
            for param in connector.parameters():
                assert param.requires_grad

    def test_trainable_parameter_count(self, tiny_qwen3_config):
        """Test trainable parameter reporting."""
        lora_config = LoRAConfig(rank=2, skip_distance=2)

        model = SkipQwen3Model(tiny_qwen3_config, lora_config)
        param_info = model.get_trainable_parameters()

        # Should have trainable parameters (LoRA)
        assert param_info["trainable"] > 0
        # Should have frozen parameters (base model)
        assert param_info["frozen"] > 0
        # Total should match
        assert param_info["total"] == param_info["trainable"] + param_info["frozen"]
        # Trainable should be small percentage
        assert param_info["trainable_pct"] < 10.0  # Less than 10% trainable (higher for tiny model)

    def test_forward_pass(self, tiny_qwen3_config):
        """Test forward pass through skip model."""
        lora_config = LoRAConfig(rank=2, skip_distance=2)

        model = SkipQwen3Model(tiny_qwen3_config, lora_config)
        model.eval()

        batch_size, seq_len = 2, 10
        input_ids = torch.randint(0, tiny_qwen3_config.vocab_size, (batch_size, seq_len))

        with torch.no_grad():
            output = model(input_ids, use_skip_connections=True)

        # Check output shape
        assert output.shape == (batch_size, seq_len, tiny_qwen3_config.hidden_size)

    def test_forward_without_skip(self, tiny_qwen3_config):
        """Test forward pass without skip connections."""
        lora_config = LoRAConfig(rank=2, skip_distance=2)

        model = SkipQwen3Model(tiny_qwen3_config, lora_config)
        model.eval()

        input_ids = torch.randint(0, tiny_qwen3_config.vocab_size, (1, 5))

        with torch.no_grad():
            output_with_skip = model(input_ids, use_skip_connections=True)
            output_without_skip = model(input_ids, use_skip_connections=False)

        # Both should run without errors and produce valid outputs
        assert output_with_skip.shape == output_without_skip.shape
        assert not torch.isnan(output_with_skip).any()
        assert not torch.isnan(output_without_skip).any()

    def test_backward_pass(self, tiny_qwen3_config):
        """Test that gradients only flow to LoRA parameters."""
        lora_config = LoRAConfig(rank=2, skip_distance=2)

        model = SkipQwen3Model(tiny_qwen3_config, lora_config)
        model.train()

        input_ids = torch.randint(0, tiny_qwen3_config.vocab_size, (1, 5))
        output = model(input_ids)

        # Compute dummy loss
        loss = output.sum()
        loss.backward()

        # Check that LoRA parameters have gradients
        for connector in model.skip_connectors.values():
            assert connector.lora_A.weight.grad is not None
            assert connector.lora_B.weight.grad is not None

        # Check that base model parameters don't have gradients
        for param in model.embed_tokens.parameters():
            assert param.grad is None or param.grad.abs().sum() == 0

        for layer in model.layers:
            for param in layer.parameters():
                assert param.grad is None or param.grad.abs().sum() == 0


class TestSkipQwen3ForCausalLM:
    """Test suite for skip Qwen3 with LM head."""

    def test_forward_with_labels(self, tiny_qwen3_config):
        """Test forward pass with labels for training."""
        lora_config = LoRAConfig(rank=2, skip_distance=2)

        model = SkipQwen3ForCausalLM(tiny_qwen3_config, lora_config)
        model.train()

        batch_size, seq_len = 2, 10
        input_ids = torch.randint(0, tiny_qwen3_config.vocab_size, (batch_size, seq_len))
        labels = torch.randint(0, tiny_qwen3_config.vocab_size, (batch_size, seq_len))

        loss, logits = model(input_ids, labels=labels)

        # Check loss exists
        assert loss is not None
        assert loss.item() > 0

        # Check logits shape
        assert logits.shape == (batch_size, seq_len, tiny_qwen3_config.vocab_size)

    def test_forward_without_labels(self, tiny_qwen3_config):
        """Test forward pass without labels (inference)."""
        lora_config = LoRAConfig(rank=2)

        model = SkipQwen3ForCausalLM(tiny_qwen3_config, lora_config)
        model.eval()

        input_ids = torch.randint(0, tiny_qwen3_config.vocab_size, (1, 5))

        with torch.no_grad():
            logits = model(input_ids)

        assert logits.shape == (1, 5, tiny_qwen3_config.vocab_size)


class TestSkipLlamaModel:
    """Test suite for skip-enabled Llama model."""

    def test_initialization(self, tiny_llama_config):
        """Test skip Llama model initialization."""
        lora_config = LoRAConfig(rank=2, skip_distance=2)

        model = SkipLlamaModel(tiny_llama_config, lora_config)

        assert len(model.skip_connectors) == tiny_llama_config.num_hidden_layers - lora_config.skip_distance

    def test_parameter_freezing(self, tiny_llama_config):
        """Test that base model parameters are frozen."""
        lora_config = LoRAConfig(rank=2)

        model = SkipLlamaModel(tiny_llama_config, lora_config)

        # Check base model is frozen
        for param in model.embed_tokens.parameters():
            assert not param.requires_grad

        for layer in model.layers:
            for param in layer.parameters():
                assert not param.requires_grad

        # Check LoRA is trainable
        for connector in model.skip_connectors.values():
            for param in connector.parameters():
                assert param.requires_grad

    def test_forward_pass(self, tiny_llama_config):
        """Test forward pass through skip Llama model."""
        lora_config = LoRAConfig(rank=2, skip_distance=2)

        model = SkipLlamaModel(tiny_llama_config, lora_config)
        model.eval()

        input_ids = torch.randint(0, tiny_llama_config.vocab_size, (1, 5))

        with torch.no_grad():
            output = model(input_ids)

        assert output.shape == (1, 5, tiny_llama_config.hidden_size)

    def test_backward_pass(self, tiny_llama_config):
        """Test that gradients only flow to LoRA parameters."""
        lora_config = LoRAConfig(rank=2, skip_distance=2)

        model = SkipLlamaModel(tiny_llama_config, lora_config)
        model.train()

        input_ids = torch.randint(0, tiny_llama_config.vocab_size, (1, 5))
        output = model(input_ids)

        loss = output.sum()
        loss.backward()

        # LoRA should have gradients
        for connector in model.skip_connectors.values():
            assert connector.lora_A.weight.grad is not None
            assert connector.lora_B.weight.grad is not None

        # Base model should not
        for param in model.embed_tokens.parameters():
            assert param.grad is None or param.grad.abs().sum() == 0


class TestSkipLlamaForCausalLM:
    """Test suite for skip Llama with LM head."""

    def test_forward_with_labels(self, tiny_llama_config):
        """Test forward pass with labels."""
        lora_config = LoRAConfig(rank=2, skip_distance=2)

        model = SkipLlamaForCausalLM(tiny_llama_config, lora_config)
        model.train()

        input_ids = torch.randint(0, tiny_llama_config.vocab_size, (1, 5))
        labels = torch.randint(0, tiny_llama_config.vocab_size, (1, 5))

        loss, logits = model(input_ids, labels=labels)

        assert loss is not None
        assert logits.shape == (1, 5, tiny_llama_config.vocab_size)
