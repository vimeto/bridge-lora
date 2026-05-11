"""Tests for LoRA embedding and LM head adapters."""

import pytest
import torch
import torch.nn as nn

from src.connectors.lora_layers import (
    LoRAEmbedding,
    LoRALinear,
    wrap_embedding_with_lora,
    wrap_linear_with_lora,
)
from src.connectors.config import LoRAConfig
from src.config.schema import EmbeddingLoRAConfig
from src.models.skip_qwen3 import SkipQwen3ForCausalLM
from src.models.skip_llama import SkipLlamaForCausalLM
from src.models.config import TinyQwen3Config, TinyLlamaConfig


class TestLoRAEmbedding:
    """Tests for LoRAEmbedding class."""

    @pytest.fixture
    def embedding_config(self):
        """Create test LoRA config."""
        return LoRAConfig(rank=4, alpha=8.0, dropout=0.0)

    @pytest.fixture
    def small_embedding(self):
        """Create small embedding for testing."""
        return nn.Embedding(100, 32)

    def test_lora_embedding_initialization(self, small_embedding, embedding_config):
        """Test LoRAEmbedding initializes correctly."""
        lora_embed = LoRAEmbedding(small_embedding, embedding_config, trainable=True)

        assert lora_embed.num_embeddings == 100
        assert lora_embed.embedding_dim == 32
        assert lora_embed.rank == 4
        assert lora_embed.trainable is True

    def test_lora_embedding_forward_shape(self, small_embedding, embedding_config):
        """Test LoRAEmbedding produces correct output shape."""
        lora_embed = LoRAEmbedding(small_embedding, embedding_config)
        input_ids = torch.randint(0, 100, (2, 10))

        output = lora_embed(input_ids)

        assert output.shape == (2, 10, 32)

    def test_lora_embedding_frozen_base(self, small_embedding, embedding_config):
        """Test that frozen embedding parameters are not trainable."""
        lora_embed = LoRAEmbedding(small_embedding, embedding_config)

        # Check frozen embedding is not trainable
        for param in lora_embed.frozen_embedding.parameters():
            assert param.requires_grad is False

    def test_lora_embedding_trainable_lora(self, small_embedding, embedding_config):
        """Test that LoRA parameters are trainable when trainable=True."""
        lora_embed = LoRAEmbedding(small_embedding, embedding_config, trainable=True)

        # Check LoRA params are trainable
        for param in lora_embed.lora_A.parameters():
            assert param.requires_grad is True
        for param in lora_embed.lora_B.parameters():
            assert param.requires_grad is True

    def test_lora_embedding_frozen_lora(self, small_embedding, embedding_config):
        """Test that LoRA parameters are frozen when trainable=False."""
        lora_embed = LoRAEmbedding(small_embedding, embedding_config, trainable=False)

        # Check LoRA params are frozen
        for param in lora_embed.lora_A.parameters():
            assert param.requires_grad is False
        for param in lora_embed.lora_B.parameters():
            assert param.requires_grad is False

    def test_lora_embedding_weight_property(self, small_embedding, embedding_config):
        """Test that weight property returns frozen embedding weight."""
        lora_embed = LoRAEmbedding(small_embedding, embedding_config)

        # Weight should be the frozen embedding's weight
        assert torch.equal(lora_embed.weight, lora_embed.frozen_embedding.weight)

    def test_lora_embedding_initial_output_close_to_frozen(
        self, small_embedding, embedding_config
    ):
        """Test that initial output is close to frozen embedding (B initialized to 0)."""
        lora_embed = LoRAEmbedding(small_embedding, embedding_config)
        input_ids = torch.randint(0, 100, (2, 10))

        # At initialization, lora_B.weight is zeros, so output should be close to frozen
        with torch.no_grad():
            lora_output = lora_embed(input_ids)
            frozen_output = lora_embed.frozen_embedding(input_ids)

        # Should be exactly equal at initialization
        assert torch.allclose(lora_output, frozen_output)

    def test_lora_embedding_gradient_flow(self, small_embedding, embedding_config):
        """Test that gradients flow through trainable LoRA parameters."""
        lora_embed = LoRAEmbedding(small_embedding, embedding_config, trainable=True)
        input_ids = torch.randint(0, 100, (2, 10))

        output = lora_embed(input_ids)
        loss = output.sum()
        loss.backward()

        # Check gradients exist for LoRA params
        assert lora_embed.lora_A.weight.grad is not None
        assert lora_embed.lora_B.weight.grad is not None


class TestLoRALinear:
    """Tests for LoRALinear class."""

    @pytest.fixture
    def lora_config(self):
        """Create test LoRA config."""
        return LoRAConfig(rank=4, alpha=8.0, dropout=0.0)

    @pytest.fixture
    def small_linear(self):
        """Create small linear layer for testing."""
        return nn.Linear(32, 100, bias=False)

    def test_lora_linear_initialization(self, small_linear, lora_config):
        """Test LoRALinear initializes correctly."""
        lora_linear = LoRALinear(small_linear, lora_config, trainable=True)

        assert lora_linear.in_features == 32
        assert lora_linear.out_features == 100
        assert lora_linear.rank == 4
        assert lora_linear.trainable is True

    def test_lora_linear_forward_shape(self, small_linear, lora_config):
        """Test LoRALinear produces correct output shape."""
        lora_linear = LoRALinear(small_linear, lora_config)
        hidden_states = torch.randn(2, 10, 32)

        output = lora_linear(hidden_states)

        assert output.shape == (2, 10, 100)

    def test_lora_linear_frozen_base(self, small_linear, lora_config):
        """Test that frozen linear parameters are not trainable."""
        lora_linear = LoRALinear(small_linear, lora_config)

        for param in lora_linear.frozen_linear.parameters():
            assert param.requires_grad is False

    def test_lora_linear_trainable_lora(self, small_linear, lora_config):
        """Test that LoRA parameters are trainable when trainable=True."""
        lora_linear = LoRALinear(small_linear, lora_config, trainable=True)

        for param in lora_linear.lora_A.parameters():
            assert param.requires_grad is True
        for param in lora_linear.lora_B.parameters():
            assert param.requires_grad is True

    def test_lora_linear_frozen_lora(self, small_linear, lora_config):
        """Test that LoRA parameters are frozen when trainable=False."""
        lora_linear = LoRALinear(small_linear, lora_config, trainable=False)

        for param in lora_linear.lora_A.parameters():
            assert param.requires_grad is False
        for param in lora_linear.lora_B.parameters():
            assert param.requires_grad is False

    def test_lora_linear_initial_output_close_to_frozen(
        self, small_linear, lora_config
    ):
        """Test that initial output is close to frozen linear (B initialized to 0)."""
        lora_linear = LoRALinear(small_linear, lora_config)
        hidden_states = torch.randn(2, 10, 32)

        with torch.no_grad():
            lora_output = lora_linear(hidden_states)
            frozen_output = lora_linear.frozen_linear(hidden_states)

        # Should be exactly equal at initialization
        assert torch.allclose(lora_output, frozen_output)

    def test_lora_linear_gradient_flow(self, small_linear, lora_config):
        """Test that gradients flow through trainable LoRA parameters."""
        lora_linear = LoRALinear(small_linear, lora_config, trainable=True)
        hidden_states = torch.randn(2, 10, 32)

        output = lora_linear(hidden_states)
        loss = output.sum()
        loss.backward()

        assert lora_linear.lora_A.weight.grad is not None
        assert lora_linear.lora_B.weight.grad is not None


class TestWrapperFunctions:
    """Tests for wrapper functions."""

    @pytest.fixture
    def lora_config(self):
        return LoRAConfig(rank=4, alpha=8.0, dropout=0.0)

    def test_wrap_embedding_with_lora_trainable(self, lora_config):
        """Test wrap_embedding_with_lora with trainable=True."""
        embedding = nn.Embedding(100, 32)
        lora_embed = wrap_embedding_with_lora(embedding, lora_config, trainable=True)

        assert isinstance(lora_embed, LoRAEmbedding)
        assert lora_embed.trainable is True

    def test_wrap_embedding_with_lora_frozen(self, lora_config):
        """Test wrap_embedding_with_lora with trainable=False."""
        embedding = nn.Embedding(100, 32)
        lora_embed = wrap_embedding_with_lora(embedding, lora_config, trainable=False)

        assert isinstance(lora_embed, LoRAEmbedding)
        assert lora_embed.trainable is False

    def test_wrap_linear_with_lora_trainable(self, lora_config):
        """Test wrap_linear_with_lora with trainable=True."""
        linear = nn.Linear(32, 100, bias=False)
        lora_linear = wrap_linear_with_lora(linear, lora_config, trainable=True)

        assert isinstance(lora_linear, LoRALinear)
        assert lora_linear.trainable is True

    def test_wrap_linear_with_lora_frozen(self, lora_config):
        """Test wrap_linear_with_lora with trainable=False."""
        linear = nn.Linear(32, 100, bias=False)
        lora_linear = wrap_linear_with_lora(linear, lora_config, trainable=False)

        assert isinstance(lora_linear, LoRALinear)
        assert lora_linear.trainable is False


class TestEmbeddingLoRAConfig:
    """Tests for EmbeddingLoRAConfig dataclass."""

    def test_default_config(self):
        """Test default EmbeddingLoRAConfig values."""
        config = EmbeddingLoRAConfig()

        assert config.enabled is False
        assert config.rank == 8
        assert config.alpha == 16.0
        assert config.dropout == 0.0
        assert config.apply_to_embedding is True
        assert config.apply_to_lm_head is True
        assert config.trainable is True

    def test_config_scaling(self):
        """Test EmbeddingLoRAConfig scaling calculation."""
        config = EmbeddingLoRAConfig(rank=4, alpha=8.0)

        assert config.get_scaling() == 2.0

    def test_edge_deployment_config(self):
        """Test edge deployment configuration (frozen LoRA)."""
        config = EmbeddingLoRAConfig(
            enabled=True,
            rank=8,
            alpha=16.0,
            trainable=False,  # Frozen for edge deployment
        )

        assert config.enabled is True
        assert config.trainable is False


class TestSkipQwen3WithEmbeddingLoRA:
    """Tests for SkipQwen3ForCausalLM with embedding LoRA."""

    @pytest.fixture
    def small_qwen3_config(self):
        """Create a small Qwen3 config for testing."""
        return TinyQwen3Config()

    @pytest.fixture
    def embedding_lora_config(self):
        """Create embedding LoRA config for testing."""
        return EmbeddingLoRAConfig(
            enabled=True,
            rank=4,
            alpha=8.0,
            trainable=True,
        )

    def test_qwen3_without_embedding_lora(self, small_qwen3_config):
        """Test SkipQwen3 without embedding LoRA."""
        model = SkipQwen3ForCausalLM(config=small_qwen3_config)

        # Embedding should be regular nn.Embedding
        assert isinstance(model.model.embed_tokens, nn.Embedding)
        assert not isinstance(model.model.embed_tokens, LoRAEmbedding)
        assert model.has_embedding_lora() is False

    def test_qwen3_with_embedding_lora(
        self, small_qwen3_config, embedding_lora_config
    ):
        """Test SkipQwen3 with embedding LoRA enabled."""
        model = SkipQwen3ForCausalLM(
            config=small_qwen3_config,
            embedding_lora_config=embedding_lora_config,
        )

        # Embedding should be LoRAEmbedding
        assert isinstance(model.model.embed_tokens, LoRAEmbedding)
        # LM head should be LoRALinear
        assert isinstance(model.lm_head, LoRALinear)
        assert model.has_embedding_lora() is True

    def test_qwen3_embedding_lora_trainable(
        self, small_qwen3_config, embedding_lora_config
    ):
        """Test that embedding LoRA parameters are trainable."""
        model = SkipQwen3ForCausalLM(
            config=small_qwen3_config,
            embedding_lora_config=embedding_lora_config,
        )

        # Check LoRA params are trainable
        for param in model.model.embed_tokens.lora_A.parameters():
            assert param.requires_grad is True
        for param in model.lm_head.lora_A.parameters():
            assert param.requires_grad is True

    def test_qwen3_embedding_lora_frozen(self, small_qwen3_config):
        """Test that embedding LoRA parameters are frozen for edge deployment."""
        frozen_config = EmbeddingLoRAConfig(
            enabled=True,
            rank=4,
            alpha=8.0,
            trainable=False,
        )
        model = SkipQwen3ForCausalLM(
            config=small_qwen3_config,
            embedding_lora_config=frozen_config,
        )

        # Check LoRA params are frozen
        for param in model.model.embed_tokens.lora_A.parameters():
            assert param.requires_grad is False
        for param in model.lm_head.lora_A.parameters():
            assert param.requires_grad is False

    def test_qwen3_embedding_lora_forward(
        self, small_qwen3_config, embedding_lora_config
    ):
        """Test forward pass with embedding LoRA."""
        model = SkipQwen3ForCausalLM(
            config=small_qwen3_config,
            embedding_lora_config=embedding_lora_config,
        )
        model.eval()

        vocab_size = small_qwen3_config.vocab_size
        input_ids = torch.randint(0, vocab_size, (2, 10))
        attention_mask = torch.ones(2, 10, dtype=torch.long)

        with torch.no_grad():
            logits = model(input_ids, attention_mask)

        assert logits.shape == (2, 10, vocab_size)

    def test_qwen3_embedding_only(self, small_qwen3_config):
        """Test applying LoRA to embedding only."""
        config = EmbeddingLoRAConfig(
            enabled=True,
            rank=4,
            alpha=8.0,
            apply_to_embedding=True,
            apply_to_lm_head=False,
        )
        model = SkipQwen3ForCausalLM(
            config=small_qwen3_config,
            embedding_lora_config=config,
        )

        assert isinstance(model.model.embed_tokens, LoRAEmbedding)
        assert isinstance(model.lm_head, nn.Linear)
        assert not isinstance(model.lm_head, LoRALinear)

    def test_qwen3_lm_head_only(self, small_qwen3_config):
        """Test applying LoRA to LM head only."""
        config = EmbeddingLoRAConfig(
            enabled=True,
            rank=4,
            alpha=8.0,
            apply_to_embedding=False,
            apply_to_lm_head=True,
        )
        model = SkipQwen3ForCausalLM(
            config=small_qwen3_config,
            embedding_lora_config=config,
        )

        assert isinstance(model.model.embed_tokens, nn.Embedding)
        assert not isinstance(model.model.embed_tokens, LoRAEmbedding)
        assert isinstance(model.lm_head, LoRALinear)


class TestSkipLlamaWithEmbeddingLoRA:
    """Tests for SkipLlamaForCausalLM with embedding LoRA."""

    @pytest.fixture
    def small_llama_config(self):
        """Create a small Llama config for testing."""
        return TinyLlamaConfig()

    @pytest.fixture
    def embedding_lora_config(self):
        """Create embedding LoRA config for testing."""
        return EmbeddingLoRAConfig(
            enabled=True,
            rank=4,
            alpha=8.0,
            trainable=True,
        )

    def test_llama_without_embedding_lora(self, small_llama_config):
        """Test SkipLlama without embedding LoRA."""
        model = SkipLlamaForCausalLM(config=small_llama_config)

        assert isinstance(model.model.embed_tokens, nn.Embedding)
        assert not isinstance(model.model.embed_tokens, LoRAEmbedding)
        assert model.has_embedding_lora() is False

    def test_llama_with_embedding_lora(
        self, small_llama_config, embedding_lora_config
    ):
        """Test SkipLlama with embedding LoRA enabled."""
        model = SkipLlamaForCausalLM(
            config=small_llama_config,
            embedding_lora_config=embedding_lora_config,
        )

        assert isinstance(model.model.embed_tokens, LoRAEmbedding)
        assert isinstance(model.lm_head, LoRALinear)
        assert model.has_embedding_lora() is True

    def test_llama_embedding_lora_forward(
        self, small_llama_config, embedding_lora_config
    ):
        """Test forward pass with embedding LoRA."""
        model = SkipLlamaForCausalLM(
            config=small_llama_config,
            embedding_lora_config=embedding_lora_config,
        )
        model.eval()

        vocab_size = small_llama_config.vocab_size
        input_ids = torch.randint(0, vocab_size, (2, 10))
        attention_mask = torch.ones(2, 10, dtype=torch.long)

        with torch.no_grad():
            logits = model(input_ids, attention_mask)

        assert logits.shape == (2, 10, vocab_size)


class TestParameterCounts:
    """Tests for parameter counting with embedding LoRA."""

    def test_embedding_lora_parameter_reduction(self):
        """Test that embedding LoRA significantly reduces parameter count."""
        # Small example: vocab_size=1000, hidden_size=64, rank=4
        vocab_size = 1000
        hidden_size = 64
        rank = 4

        # Full embedding parameters
        full_embed_params = vocab_size * hidden_size  # 64,000

        # LoRA embedding parameters
        # lora_A: vocab_size * rank = 1000 * 4 = 4,000
        # lora_B: rank * hidden_size = 4 * 64 = 256
        lora_embed_params = (vocab_size * rank) + (rank * hidden_size)  # 4,256

        # LoRA should be much smaller
        assert lora_embed_params < full_embed_params
        reduction_ratio = full_embed_params / lora_embed_params
        assert reduction_ratio > 10  # At least 10x reduction

    def test_lm_head_lora_parameter_reduction(self):
        """Test that LM head LoRA significantly reduces parameter count."""
        hidden_size = 64
        vocab_size = 1000
        rank = 4

        # Full LM head parameters
        full_lm_head_params = hidden_size * vocab_size  # 64,000

        # LoRA LM head parameters
        # lora_A: hidden_size * rank = 64 * 4 = 256
        # lora_B: rank * vocab_size = 4 * 1000 = 4,000
        lora_lm_head_params = (hidden_size * rank) + (rank * vocab_size)  # 4,256

        assert lora_lm_head_params < full_lm_head_params
        reduction_ratio = full_lm_head_params / lora_lm_head_params
        assert reduction_ratio > 10


class TestSVDInitialization:
    """Tests for SVD initialization of LoRA layers."""

    def test_lora_embedding_svd_full_rank_reconstruction(self):
        """Test that full-rank SVD perfectly reconstructs the embedding."""
        vocab_size, embed_dim = 100, 64
        rank = 64  # Full rank

        embed = nn.Embedding(vocab_size, embed_dim)
        nn.init.normal_(embed.weight, std=0.02)

        config = LoRAConfig(rank=rank, alpha=float(rank * 2))
        lora_embed = LoRAEmbedding(embed, config, trainable=False, init_mode="svd")

        input_ids = torch.randint(0, vocab_size, (2, 10))
        with torch.no_grad():
            original_out = embed(input_ids)
            lora_only = lora_embed.lora_B(lora_embed.lora_A(input_ids)) * lora_embed.scaling

        # Full rank should give perfect reconstruction
        reconstruction_error = (lora_only - original_out).abs().max()
        assert reconstruction_error < 1e-4, f"Full-rank SVD should reconstruct perfectly, got error {reconstruction_error}"

    def test_lora_embedding_svd_low_rank_approximation(self):
        """Test that SVD gives progressively better approximation with higher rank."""
        vocab_size, embed_dim = 100, 64

        embed = nn.Embedding(vocab_size, embed_dim)
        nn.init.normal_(embed.weight, std=0.02)

        input_ids = torch.randint(0, vocab_size, (2, 10))
        original_out = embed(input_ids)

        errors = []
        for rank in [4, 8, 16, 32]:
            config = LoRAConfig(rank=rank, alpha=float(rank * 2))
            lora_embed = LoRAEmbedding(embed, config, trainable=False, init_mode="svd")

            with torch.no_grad():
                lora_only = lora_embed.lora_B(lora_embed.lora_A(input_ids)) * lora_embed.scaling

            error = (lora_only - original_out).abs().mean().item()
            errors.append(error)

        # Error should decrease with higher rank
        for i in range(len(errors) - 1):
            assert errors[i] > errors[i + 1], f"Error should decrease: {errors}"

    def test_lora_linear_svd_full_rank_reconstruction(self):
        """Test that full-rank SVD perfectly reconstructs the linear layer."""
        in_features, out_features = 64, 100
        rank = 64  # Full rank (min dimension)

        linear = nn.Linear(in_features, out_features, bias=False)
        nn.init.normal_(linear.weight, std=0.02)

        config = LoRAConfig(rank=rank, alpha=float(rank * 2))
        lora_linear = LoRALinear(linear, config, trainable=False, init_mode="svd")

        input_tensor = torch.randn(2, 10, in_features)
        with torch.no_grad():
            original_out = linear(input_tensor)
            lora_only = lora_linear.lora_B(lora_linear.lora_A(input_tensor)) * lora_linear.scaling

        # Full rank should give perfect reconstruction
        reconstruction_error = (lora_only - original_out).abs().max()
        assert reconstruction_error < 1e-4, f"Full-rank SVD should reconstruct perfectly, got error {reconstruction_error}"

    def test_lora_linear_svd_low_rank_approximation(self):
        """Test that SVD gives progressively better approximation with higher rank."""
        in_features, out_features = 64, 100

        linear = nn.Linear(in_features, out_features, bias=False)
        nn.init.normal_(linear.weight, std=0.02)

        input_tensor = torch.randn(2, 10, in_features)
        original_out = linear(input_tensor)

        errors = []
        for rank in [4, 8, 16, 32]:
            config = LoRAConfig(rank=rank, alpha=float(rank * 2))
            lora_linear = LoRALinear(linear, config, trainable=False, init_mode="svd")

            with torch.no_grad():
                lora_only = lora_linear.lora_B(lora_linear.lora_A(input_tensor)) * lora_linear.scaling

            error = (lora_only - original_out).abs().mean().item()
            errors.append(error)

        # Error should decrease with higher rank
        for i in range(len(errors) - 1):
            assert errors[i] > errors[i + 1], f"Error should decrease: {errors}"

    def test_wrapper_functions_with_svd_init(self):
        """Test wrapper functions support init_mode parameter."""
        vocab_size, embed_dim = 100, 64
        in_features, out_features = 64, 100
        config = LoRAConfig(rank=8, alpha=16.0)

        # Test embedding wrapper with SVD
        embed = nn.Embedding(vocab_size, embed_dim)
        lora_embed = wrap_embedding_with_lora(embed, config, trainable=False, init_mode="svd")
        assert lora_embed.init_mode == "svd"

        # Test linear wrapper with SVD
        linear = nn.Linear(in_features, out_features, bias=False)
        lora_linear = wrap_linear_with_lora(linear, config, trainable=False, init_mode="svd")
        assert lora_linear.init_mode == "svd"

    def test_config_init_mode_validation(self):
        """Test that EmbeddingLoRAConfig validates init_mode."""
        # Valid modes
        config_zeros = EmbeddingLoRAConfig(enabled=True, init_mode="zeros")
        assert config_zeros.init_mode == "zeros"

        config_svd = EmbeddingLoRAConfig(enabled=True, init_mode="svd")
        assert config_svd.init_mode == "svd"

        # Invalid mode should raise
        with pytest.raises(ValueError):
            EmbeddingLoRAConfig(enabled=True, init_mode="invalid")

    def test_svd_init_preserves_dtype(self):
        """Test that SVD initialization preserves the original dtype."""
        vocab_size, embed_dim = 100, 64

        # Test with float32
        embed_f32 = nn.Embedding(vocab_size, embed_dim)
        config = LoRAConfig(rank=8, alpha=16.0)
        lora_f32 = LoRAEmbedding(embed_f32, config, init_mode="svd")

        assert lora_f32.lora_A.weight.dtype == torch.float32
        assert lora_f32.lora_B.weight.dtype == torch.float32

    def test_model_integration_with_svd_init(self):
        """Test that models work with SVD initialization."""
        config = TinyQwen3Config()
        embedding_config = EmbeddingLoRAConfig(
            enabled=True,
            rank=4,
            alpha=8.0,
            init_mode="svd",
            trainable=False,
        )

        model = SkipQwen3ForCausalLM(
            config=config,
            embedding_lora_config=embedding_config,
        )
        model.eval()

        # Verify init_mode was applied
        assert hasattr(model.model.embed_tokens, "init_mode")
        assert model.model.embed_tokens.init_mode == "svd"
        assert hasattr(model.lm_head, "init_mode")
        assert model.lm_head.init_mode == "svd"

        # Run forward pass
        vocab_size = config.vocab_size
        input_ids = torch.randint(0, vocab_size, (2, 10))
        attention_mask = torch.ones(2, 10, dtype=torch.long)

        with torch.no_grad():
            output = model(input_ids, attention_mask)

        assert output.shape == (2, 10, vocab_size)
