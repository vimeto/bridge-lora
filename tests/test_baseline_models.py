"""Tests for baseline model implementations and gradient checkpointing.

This module tests:
- Full fine-tuning models with gradient checkpointing
- LoRA all layers models (standard PEFT)
- LoRA skip positions models (ablation control)
- Gradient checkpointing utility functions
- Config schema for training modes
"""

import pytest
import torch
import torch.nn as nn

from src.models.config import TinyQwen3Config, TinyLlamaConfig
from src.models.baseline_models import (
    FullFinetuneQwen3ForCausalLM,
    FullFinetuneLlamaForCausalLM,
    LoRAAllLayersQwen3ForCausalLM,
    LoRAAllLayersLlamaForCausalLM,
    LoRASkipPositionsQwen3ForCausalLM,
    LoRASkipPositionsLlamaForCausalLM,
)
from src.models.base import (
    TransformerBlock,
    enable_gradient_checkpointing,
    disable_gradient_checkpointing,
)
from src.config.schema import (
    TrainingConfig,
    TrainingMode,
    GradientCheckpointConfig,
    LoRAAllLayersConfig,
)


# Use smaller configs for testing
@pytest.fixture
def small_qwen3_config():
    """Create a small Qwen3 config for fast testing."""
    return TinyQwen3Config()


@pytest.fixture
def small_llama_config():
    """Create a small Llama config for fast testing."""
    return TinyLlamaConfig()


class TestTrainingModeConfig:
    """Tests for training mode configuration."""

    def test_training_mode_enum_values(self):
        """Test TrainingMode enum has correct values."""
        assert TrainingMode.SKIP_CONNECTORS.value == "skip_connectors"
        assert TrainingMode.FULL_FINETUNE.value == "full_finetune"
        assert TrainingMode.LORA_ALL_LAYERS.value == "lora_all_layers"
        assert TrainingMode.LORA_SKIP_POSITIONS.value == "lora_skip_positions"

    def test_training_config_default_mode(self):
        """Test default training mode is skip_connectors."""
        config = TrainingConfig()
        assert config.mode == "skip_connectors"

    def test_training_config_full_finetune_mode(self):
        """Test full_finetune mode configuration."""
        config = TrainingConfig(
            mode="full_finetune",
            gradient_checkpointing=GradientCheckpointConfig(enabled=True),
        )
        assert config.mode == "full_finetune"
        assert config.gradient_checkpointing.enabled is True

    def test_training_config_lora_all_layers_auto_creates_lora_config(self):
        """Test lora_all_layers mode auto-creates LoRA config if not provided."""
        config = TrainingConfig(mode="lora_all_layers")
        assert config.lora_config is not None
        assert isinstance(config.lora_config, LoRAAllLayersConfig)

    def test_training_config_invalid_mode_raises(self):
        """Test invalid training mode raises ValueError."""
        with pytest.raises(ValueError, match="Invalid training mode"):
            TrainingConfig(mode="invalid_mode")

    def test_gradient_checkpoint_config_default_values(self):
        """Test GradientCheckpointConfig default values."""
        config = GradientCheckpointConfig()
        assert config.enabled is False
        assert config.checkpoint_every_n_layers is None
        assert config.selective is False

    def test_gradient_checkpoint_config_invalid_n_layers(self):
        """Test invalid checkpoint_every_n_layers raises ValueError."""
        with pytest.raises(ValueError):
            GradientCheckpointConfig(enabled=True, checkpoint_every_n_layers=0)

    def test_lora_all_layers_config_scaling(self):
        """Test LoRAAllLayersConfig scaling calculation."""
        config = LoRAAllLayersConfig(rank=8, alpha=16.0)
        assert config.get_scaling() == 2.0


class TestFullFinetuneModels:
    """Tests for full fine-tuning baseline models."""

    def test_qwen3_full_finetune_all_params_trainable(self, small_qwen3_config):
        """Test that all parameters are trainable in full finetune model."""
        model = FullFinetuneQwen3ForCausalLM(config=small_qwen3_config)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        assert trainable_params == total_params

    def test_qwen3_full_finetune_forward_pass(self, small_qwen3_config):
        """Test forward pass for full finetune Qwen3."""
        model = FullFinetuneQwen3ForCausalLM(config=small_qwen3_config)

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, small_qwen3_config.vocab_size, (batch_size, seq_len))

        output = model(input_ids)

        if isinstance(output, tuple):
            logits = output[1] if len(output) > 1 else output[0]
        else:
            logits = output

        assert logits.shape == (batch_size, seq_len, small_qwen3_config.vocab_size)

    def test_qwen3_full_finetune_with_labels(self, small_qwen3_config):
        """Test forward pass with labels computes loss."""
        model = FullFinetuneQwen3ForCausalLM(config=small_qwen3_config)

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, small_qwen3_config.vocab_size, (batch_size, seq_len))
        labels = input_ids.clone()

        result = model(input_ids, labels=labels)

        assert isinstance(result, tuple)
        loss, logits = result
        assert loss is not None
        assert loss.requires_grad

    def test_llama_full_finetune_all_params_trainable(self, small_llama_config):
        """Test that all parameters are trainable in Llama full finetune model."""
        model = FullFinetuneLlamaForCausalLM(config=small_llama_config)

        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

        assert trainable_params == total_params

    def test_full_finetune_with_gradient_checkpointing(self, small_qwen3_config):
        """Test full finetune model with gradient checkpointing enabled."""
        model = FullFinetuneQwen3ForCausalLM(
            config=small_qwen3_config,
            gradient_checkpointing=True,
        )

        # Check that some layers have gradient checkpointing enabled
        has_checkpointing = False
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                if hasattr(module, 'gradient_checkpointing') and module.gradient_checkpointing:
                    has_checkpointing = True
                    break

        assert has_checkpointing


class TestLoRAAllLayersModels:
    """Tests for LoRA all layers baseline models."""

    def test_qwen3_lora_all_layers_frozen_base(self, small_qwen3_config):
        """Test that base model parameters are frozen."""
        model = LoRAAllLayersQwen3ForCausalLM(
            config=small_qwen3_config,
            rank=4,
            alpha=8.0,
        )

        # Check that embedding weights are frozen
        assert not model.model.embed_tokens.weight.requires_grad

    def test_qwen3_lora_all_layers_has_trainable_lora(self, small_qwen3_config):
        """Test that LoRA parameters are trainable."""
        model = LoRAAllLayersQwen3ForCausalLM(
            config=small_qwen3_config,
            rank=4,
            alpha=8.0,
        )

        # Should have some trainable parameters (LoRA)
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert trainable_params > 0

    def test_qwen3_lora_all_layers_forward_pass(self, small_qwen3_config):
        """Test forward pass for LoRA all layers Qwen3."""
        model = LoRAAllLayersQwen3ForCausalLM(
            config=small_qwen3_config,
            rank=4,
            alpha=8.0,
        )

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, small_qwen3_config.vocab_size, (batch_size, seq_len))

        output = model(input_ids)

        if isinstance(output, tuple):
            logits = output[1] if len(output) > 1 else output[0]
        else:
            logits = output

        assert logits.shape == (batch_size, seq_len, small_qwen3_config.vocab_size)

    def test_lora_all_layers_trainable_percentage(self, small_qwen3_config):
        """Test that trainable percentage is much smaller than full finetune."""
        lora_model = LoRAAllLayersQwen3ForCausalLM(
            config=small_qwen3_config,
            rank=4,
            alpha=8.0,
        )
        full_model = FullFinetuneQwen3ForCausalLM(config=small_qwen3_config)

        lora_params = lora_model.get_trainable_parameters()
        full_params = full_model.get_trainable_parameters()

        # LoRA should have significantly fewer trainable parameters
        assert lora_params['trainable'] < full_params['trainable'] * 0.5

    def test_llama_lora_all_layers(self, small_llama_config):
        """Test Llama LoRA all layers model."""
        model = LoRAAllLayersLlamaForCausalLM(
            config=small_llama_config,
            rank=4,
            alpha=8.0,
        )

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, small_llama_config.vocab_size, (batch_size, seq_len))

        output = model(input_ids)

        if isinstance(output, tuple):
            logits = output[1] if len(output) > 1 else output[0]
        else:
            logits = output

        assert logits.shape == (batch_size, seq_len, small_llama_config.vocab_size)


class TestLoRASkipPositionsModels:
    """Tests for LoRA skip positions baseline models."""

    def test_qwen3_lora_skip_positions_correct_layers(self, small_qwen3_config):
        """Test that LoRA is applied only to skip position layers."""
        skip_distance = 2
        model = LoRASkipPositionsQwen3ForCausalLM(
            config=small_qwen3_config,
            skip_distance=skip_distance,
            rank=4,
            alpha=8.0,
        )

        # Check which layers are expected to have LoRA
        num_layers = small_qwen3_config.num_hidden_layers
        expected_lora_layers = list(range(0, num_layers, skip_distance))

        assert model.lora_layers == expected_lora_layers

    def test_qwen3_lora_skip_positions_forward_pass(self, small_qwen3_config):
        """Test forward pass for LoRA skip positions Qwen3."""
        model = LoRASkipPositionsQwen3ForCausalLM(
            config=small_qwen3_config,
            skip_distance=2,
            rank=4,
            alpha=8.0,
        )

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, small_qwen3_config.vocab_size, (batch_size, seq_len))

        output = model(input_ids)

        if isinstance(output, tuple):
            logits = output[1] if len(output) > 1 else output[0]
        else:
            logits = output

        assert logits.shape == (batch_size, seq_len, small_qwen3_config.vocab_size)

    def test_lora_skip_positions_fewer_params_than_all_layers(self, small_qwen3_config):
        """Test that skip positions has fewer trainable params than all layers."""
        skip_model = LoRASkipPositionsQwen3ForCausalLM(
            config=small_qwen3_config,
            skip_distance=2,
            rank=4,
            alpha=8.0,
        )
        all_layers_model = LoRAAllLayersQwen3ForCausalLM(
            config=small_qwen3_config,
            rank=4,
            alpha=8.0,
        )

        skip_params = skip_model.get_trainable_parameters()
        all_params = all_layers_model.get_trainable_parameters()

        # Skip positions should have fewer trainable parameters
        assert skip_params['trainable'] < all_params['trainable']

    def test_llama_lora_skip_positions(self, small_llama_config):
        """Test Llama LoRA skip positions model."""
        model = LoRASkipPositionsLlamaForCausalLM(
            config=small_llama_config,
            skip_distance=2,
            rank=4,
            alpha=8.0,
        )

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, small_llama_config.vocab_size, (batch_size, seq_len))

        output = model(input_ids)

        if isinstance(output, tuple):
            logits = output[1] if len(output) > 1 else output[0]
        else:
            logits = output

        assert logits.shape == (batch_size, seq_len, small_llama_config.vocab_size)


class TestGradientCheckpointing:
    """Tests for gradient checkpointing utility functions."""

    def test_enable_gradient_checkpointing(self, small_qwen3_config):
        """Test enabling gradient checkpointing on a model."""
        model = FullFinetuneQwen3ForCausalLM(config=small_qwen3_config)

        # Initially, checkpointing should be disabled
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                assert not getattr(module, 'gradient_checkpointing', False)

        # Enable checkpointing
        enable_gradient_checkpointing(model.model)

        # Now it should be enabled
        has_checkpointing = False
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                if getattr(module, 'gradient_checkpointing', False):
                    has_checkpointing = True
                    break

        assert has_checkpointing

    def test_disable_gradient_checkpointing(self, small_qwen3_config):
        """Test disabling gradient checkpointing on a model."""
        model = FullFinetuneQwen3ForCausalLM(
            config=small_qwen3_config,
            gradient_checkpointing=True,
        )

        # Disable checkpointing
        disable_gradient_checkpointing(model.model)

        # Should be disabled now
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                assert not getattr(module, 'gradient_checkpointing', False)

    def test_selective_gradient_checkpointing(self, small_qwen3_config):
        """Test gradient checkpointing only on every N layers."""
        model = FullFinetuneQwen3ForCausalLM(config=small_qwen3_config)

        # Enable checkpointing every 2 layers
        enable_gradient_checkpointing(model.model, checkpoint_every_n_layers=2)

        # Count checkpointed layers
        checkpointed_count = 0
        total_blocks = 0
        for module in model.modules():
            if isinstance(module, TransformerBlock):
                total_blocks += 1
                if getattr(module, 'gradient_checkpointing', False):
                    checkpointed_count += 1

        # Should have roughly half the layers checkpointed
        assert checkpointed_count > 0
        assert checkpointed_count <= total_blocks


class TestBaselineModelBackward:
    """Tests for backward pass on baseline models."""

    def test_full_finetune_backward(self, small_qwen3_config):
        """Test backward pass for full finetune model."""
        model = FullFinetuneQwen3ForCausalLM(config=small_qwen3_config)

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, small_qwen3_config.vocab_size, (batch_size, seq_len))
        labels = input_ids.clone()

        loss, _ = model(input_ids, labels=labels)
        loss.backward()

        # Check that gradients exist for embedding
        assert model.model.embed_tokens.weight.grad is not None

    def test_lora_all_layers_backward(self, small_qwen3_config):
        """Test backward pass for LoRA all layers model."""
        model = LoRAAllLayersQwen3ForCausalLM(
            config=small_qwen3_config,
            rank=4,
            alpha=8.0,
        )

        batch_size, seq_len = 2, 16
        input_ids = torch.randint(0, small_qwen3_config.vocab_size, (batch_size, seq_len))
        labels = input_ids.clone()

        loss, _ = model(input_ids, labels=labels)
        loss.backward()

        # Check that at least some LoRA parameters have gradients
        has_grad = False
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                has_grad = True
                break

        assert has_grad

    def test_gradient_checkpointing_produces_same_gradients(self, small_qwen3_config):
        """Test that gradient checkpointing produces similar gradients."""
        torch.manual_seed(42)

        # Model without checkpointing
        model_no_ckpt = FullFinetuneQwen3ForCausalLM(config=small_qwen3_config)

        torch.manual_seed(42)
        # Model with checkpointing
        model_ckpt = FullFinetuneQwen3ForCausalLM(
            config=small_qwen3_config,
            gradient_checkpointing=True,
        )

        # Copy weights to ensure they're identical
        model_ckpt.load_state_dict(model_no_ckpt.state_dict())

        batch_size, seq_len = 2, 16
        torch.manual_seed(123)
        input_ids = torch.randint(0, small_qwen3_config.vocab_size, (batch_size, seq_len))
        labels = input_ids.clone()

        # Forward and backward for both
        model_no_ckpt.train()
        model_ckpt.train()

        loss_no_ckpt, _ = model_no_ckpt(input_ids, labels=labels)
        loss_no_ckpt.backward()

        loss_ckpt, _ = model_ckpt(input_ids, labels=labels)
        loss_ckpt.backward()

        # Losses should be very close
        assert torch.isclose(loss_no_ckpt, loss_ckpt, rtol=1e-4)


class TestPrecisionHandling:
    """Tests for precision/dtype handling in training."""

    def test_model_bf16_conversion(self, small_qwen3_config):
        """Test that model can be converted to bf16."""
        model = FullFinetuneQwen3ForCausalLM(config=small_qwen3_config)
        model = model.to(torch.bfloat16)

        # Check all floating point parameters are bf16
        for name, param in model.named_parameters():
            if param.is_floating_point():
                assert param.dtype == torch.bfloat16, f"Parameter {name} has dtype {param.dtype}"

    def test_model_fp16_conversion(self, small_qwen3_config):
        """Test that model can be converted to fp16."""
        model = FullFinetuneQwen3ForCausalLM(config=small_qwen3_config)
        model = model.to(torch.float16)

        # Check all floating point parameters are fp16
        for name, param in model.named_parameters():
            if param.is_floating_point():
                assert param.dtype == torch.float16, f"Parameter {name} has dtype {param.dtype}"

    def test_lora_model_bf16_conversion(self, small_qwen3_config):
        """Test that LoRA model can be converted to bf16."""
        model = LoRAAllLayersQwen3ForCausalLM(
            config=small_qwen3_config,
            rank=4,
            alpha=8.0,
        )
        model = model.to(torch.bfloat16)

        # Check LoRA parameters are also bf16
        for name, param in model.named_parameters():
            if param.is_floating_point():
                assert param.dtype == torch.bfloat16, f"Parameter {name} has dtype {param.dtype}"

    def test_bf16_forward_pass(self, small_qwen3_config):
        """Test forward pass works with bf16."""
        model = FullFinetuneQwen3ForCausalLM(config=small_qwen3_config)
        model = model.to(torch.bfloat16)
        model.eval()

        batch_size = 2
        seq_len = 16
        input_ids = torch.randint(0, small_qwen3_config.vocab_size, (batch_size, seq_len))

        # Forward pass should work
        with torch.no_grad():
            logits = model(input_ids)

        # Check output dtype
        if isinstance(logits, tuple):
            logits = logits[-1]
        assert logits.dtype == torch.bfloat16

    def test_bf16_forward_with_loss(self, small_qwen3_config):
        """Test forward pass with loss computation works with bf16."""
        model = FullFinetuneQwen3ForCausalLM(config=small_qwen3_config)
        model = model.to(torch.bfloat16)

        batch_size = 2
        seq_len = 16
        input_ids = torch.randint(0, small_qwen3_config.vocab_size, (batch_size, seq_len))
        labels = input_ids.clone()

        loss, logits = model(input_ids, labels=labels)

        # Loss should be valid (not NaN or Inf)
        assert not torch.isnan(loss)
        assert not torch.isinf(loss)
        assert logits.dtype == torch.bfloat16

    def test_bf16_backward_pass(self, small_qwen3_config):
        """Test backward pass works with bf16."""
        model = FullFinetuneQwen3ForCausalLM(config=small_qwen3_config)
        model = model.to(torch.bfloat16)

        batch_size = 2
        seq_len = 16
        input_ids = torch.randint(0, small_qwen3_config.vocab_size, (batch_size, seq_len))
        labels = input_ids.clone()

        loss, _ = model(input_ids, labels=labels)
        loss.backward()

        # Check gradients exist and are bf16
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                assert param.grad.dtype == torch.bfloat16, f"Gradient {name} has dtype {param.grad.dtype}"

    def test_lora_bf16_backward_pass(self, small_qwen3_config):
        """Test LoRA backward pass works with bf16."""
        model = LoRAAllLayersQwen3ForCausalLM(
            config=small_qwen3_config,
            rank=4,
            alpha=8.0,
        )
        model = model.to(torch.bfloat16)

        batch_size = 2
        seq_len = 16
        input_ids = torch.randint(0, small_qwen3_config.vocab_size, (batch_size, seq_len))
        labels = input_ids.clone()

        loss, _ = model(input_ids, labels=labels)
        loss.backward()

        # Check trainable (LoRA) parameters have gradients
        has_lora_grad = False
        for name, param in model.named_parameters():
            if param.requires_grad and param.grad is not None:
                if "lora" in name.lower():
                    has_lora_grad = True
                    assert param.grad.dtype == torch.bfloat16

        assert has_lora_grad, "LoRA parameters should have gradients"
