"""Model verification tests - ensure custom models match HuggingFace outputs."""

import pytest
import torch
from transformers import AutoModelForCausalLM

from src.models import Qwen3ForCausalLM, LlamaForCausalLM, Qwen3Config, LlamaConfig
from src.models.config import TinyQwen3Config, TinyLlamaConfig


class TestQwen3Model:
    """Test Qwen3 model implementation."""

    def test_qwen3_forward_pass(self, device, batch_size, seq_len, tiny_qwen3_config):
        """Test that Qwen3 model can perform forward pass."""
        # Create model with tiny config for speed
        model = Qwen3ForCausalLM(tiny_qwen3_config).to(device)

        # Create random input
        input_ids = torch.randint(0, tiny_qwen3_config.vocab_size, (batch_size, seq_len), device=device)
        attention_mask = torch.ones(batch_size, seq_len, device=device)

        # Forward pass
        outputs = model(input_ids, attention_mask=attention_mask)

        # Check outputs
        assert "logits" in outputs
        assert outputs["logits"].shape == (batch_size, seq_len, tiny_qwen3_config.vocab_size)

    def test_qwen3_model_structure(self, tiny_qwen3_config):
        """Test Qwen3 model has correct structure."""
        model = Qwen3ForCausalLM(tiny_qwen3_config)

        # Check number of layers
        assert len(model.model.layers) == tiny_qwen3_config.num_hidden_layers

        # Check embedding size
        assert model.model.embed_tokens.num_embeddings == tiny_qwen3_config.vocab_size
        assert model.model.embed_tokens.embedding_dim == tiny_qwen3_config.hidden_size

        # Check tied embeddings
        if tiny_qwen3_config.tie_word_embeddings:
            assert model.lm_head.weight is model.model.embed_tokens.weight

    @pytest.mark.slow
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Test requires CUDA")
    def test_qwen3_matches_huggingface(self, device):
        """
        Test that our Qwen3 implementation matches HuggingFace output.

        Note: This test uses Qwen2.5-4B as a proxy since Qwen3 architecture is similar.
        This test is marked as slow and may be skipped in CI.
        """
        pytest.skip("Skipping HuggingFace comparison - requires model download")

        # Load HuggingFace model
        hf_model_name = "Qwen/Qwen2.5-4B"
        hf_model = AutoModelForCausalLM.from_pretrained(
            hf_model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device)
        hf_model.eval()

        # Create our model and load weights
        config = Qwen3Config()
        model = Qwen3ForCausalLM(config).to(device)
        model.eval()

        # Load HuggingFace weights into our model
        # Note: This requires implementing weight mapping
        state_dict = hf_model.state_dict()
        # Remove 'model.' prefix if present
        new_state_dict = {}
        for k, v in state_dict.items():
            new_k = k[6:] if k.startswith("model.") else k
            new_state_dict[new_k] = v

        model.load_state_dict(new_state_dict, strict=False)

        # Create test input
        batch_size = 2
        seq_len = 32
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)

        # Forward pass
        with torch.no_grad():
            our_output = model(input_ids)["logits"]
            hf_output = hf_model(input_ids).logits

        # Compare outputs
        assert torch.allclose(our_output, hf_output, rtol=1e-3, atol=1e-3)


class TestLlamaModel:
    """Test Llama model implementation."""

    def test_llama_forward_pass(self, device, batch_size, seq_len, tiny_llama_config):
        """Test that Llama model can perform forward pass."""
        # Create model with tiny config for speed
        model = LlamaForCausalLM(tiny_llama_config).to(device)

        # Create random input
        input_ids = torch.randint(0, tiny_llama_config.vocab_size, (batch_size, seq_len), device=device)
        attention_mask = torch.ones(batch_size, seq_len, device=device)

        # Forward pass
        outputs = model(input_ids, attention_mask=attention_mask)

        # Check outputs
        assert "logits" in outputs
        assert outputs["logits"].shape == (batch_size, seq_len, tiny_llama_config.vocab_size)

    def test_llama_model_structure(self, tiny_llama_config):
        """Test Llama model has correct structure."""
        model = LlamaForCausalLM(tiny_llama_config)

        # Check number of layers
        assert len(model.model.layers) == tiny_llama_config.num_hidden_layers

        # Check embedding size
        assert model.model.embed_tokens.num_embeddings == tiny_llama_config.vocab_size
        assert model.model.embed_tokens.embedding_dim == tiny_llama_config.hidden_size

        # Check tied embeddings
        if tiny_llama_config.tie_word_embeddings:
            assert model.lm_head.weight is model.model.embed_tokens.weight

    @pytest.mark.slow
    @pytest.mark.skipif(not torch.cuda.is_available(), reason="Test requires CUDA")
    def test_llama_matches_huggingface(self, device):
        """
        Test that our Llama implementation matches HuggingFace output.

        This test is marked as slow and may be skipped in CI.
        """
        pytest.skip("Skipping HuggingFace comparison - requires model download")

        # Load HuggingFace model
        hf_model_name = "meta-llama/Llama-3.1-8B"
        hf_model = AutoModelForCausalLM.from_pretrained(
            hf_model_name,
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
        ).to(device)
        hf_model.eval()

        # Create our model and load weights
        config = LlamaConfig()
        model = LlamaForCausalLM(config).to(device)
        model.eval()

        # Load HuggingFace weights into our model
        state_dict = hf_model.state_dict()
        # Remove 'model.' prefix if present
        new_state_dict = {}
        for k, v in state_dict.items():
            new_k = k[6:] if k.startswith("model.") else k
            new_state_dict[new_k] = v

        model.load_state_dict(new_state_dict, strict=False)

        # Create test input
        batch_size = 2
        seq_len = 32
        input_ids = torch.randint(0, config.vocab_size, (batch_size, seq_len), device=device)

        # Forward pass
        with torch.no_grad():
            our_output = model(input_ids)["logits"]
            hf_output = hf_model(input_ids).logits

        # Compare outputs
        assert torch.allclose(our_output, hf_output, rtol=1e-3, atol=1e-3)


class TestModelGeneration:
    """Test model generation capabilities."""

    def test_qwen3_generation(self, device, tiny_qwen3_config):
        """Test Qwen3 can generate tokens."""
        model = Qwen3ForCausalLM(tiny_qwen3_config).to(device)
        model.eval()

        # Create prompt
        batch_size = 1
        seq_len = 10
        input_ids = torch.randint(0, tiny_qwen3_config.vocab_size, (batch_size, seq_len), device=device)

        # Generate
        with torch.no_grad():
            output_ids = model.generate(input_ids, max_new_tokens=20)

        # Check output shape
        assert output_ids.shape == (batch_size, seq_len + 20)

    def test_llama_generation(self, device, tiny_llama_config):
        """Test Llama can generate tokens."""
        model = LlamaForCausalLM(tiny_llama_config).to(device)
        model.eval()

        # Create prompt
        batch_size = 1
        seq_len = 10
        input_ids = torch.randint(0, tiny_llama_config.vocab_size, (batch_size, seq_len), device=device)

        # Generate
        with torch.no_grad():
            output_ids = model.generate(input_ids, max_new_tokens=20)

        # Check output shape
        assert output_ids.shape == (batch_size, seq_len + 20)


class TestKVCache:
    """Test KV cache functionality for efficient generation."""

    def test_qwen3_kv_cache_forward(self, device, tiny_qwen3_config):
        """Test Qwen3 forward pass with KV cache returns cache."""
        model = Qwen3ForCausalLM(tiny_qwen3_config).to(device)
        model.eval()

        batch_size = 1
        seq_len = 10
        input_ids = torch.randint(0, tiny_qwen3_config.vocab_size, (batch_size, seq_len), device=device)

        with torch.no_grad():
            outputs = model(input_ids, use_cache=True)

        # Check that cache is returned
        assert "past_key_values" in outputs
        assert outputs["past_key_values"] is not None
        assert len(outputs["past_key_values"]) == tiny_qwen3_config.num_hidden_layers

        # Check cache shape: (key, value) tuples per layer
        for layer_cache in outputs["past_key_values"]:
            key, value = layer_cache
            # Shape: (batch, num_kv_heads, seq_len, head_dim)
            assert key.shape[0] == batch_size
            assert key.shape[2] == seq_len
            assert value.shape == key.shape

    def test_qwen3_incremental_decoding(self, device, tiny_qwen3_config):
        """Test Qwen3 incremental decoding with KV cache produces same results."""
        model = Qwen3ForCausalLM(tiny_qwen3_config).to(device)
        model.eval()

        batch_size = 1
        seq_len = 8
        input_ids = torch.randint(0, tiny_qwen3_config.vocab_size, (batch_size, seq_len), device=device)

        with torch.no_grad():
            # Full forward pass (no cache)
            full_outputs = model(input_ids, use_cache=False)
            full_logits = full_outputs["logits"]

            # First pass with cache
            first_outputs = model(input_ids[:, :4], use_cache=True)
            past_key_values = first_outputs["past_key_values"]

            # Incremental pass with the remaining tokens
            attention_mask = torch.ones(batch_size, seq_len, device=device)
            second_outputs = model(
                input_ids[:, 4:],
                attention_mask=attention_mask,
                past_key_values=past_key_values,
                use_cache=True,
            )

            # The logits for positions 4-7 should match
            incremental_logits = second_outputs["logits"]

        # Check that incremental decoding produces same logits for later positions
        assert torch.allclose(
            full_logits[:, 4:, :],
            incremental_logits,
            atol=1e-4
        ), "Incremental decoding should produce same logits as full forward"

    def test_llama_kv_cache_forward(self, device, tiny_llama_config):
        """Test Llama forward pass with KV cache returns cache."""
        model = LlamaForCausalLM(tiny_llama_config).to(device)
        model.eval()

        batch_size = 1
        seq_len = 10
        input_ids = torch.randint(0, tiny_llama_config.vocab_size, (batch_size, seq_len), device=device)

        with torch.no_grad():
            outputs = model(input_ids, use_cache=True)

        # Check that cache is returned
        assert "past_key_values" in outputs
        assert outputs["past_key_values"] is not None
        assert len(outputs["past_key_values"]) == tiny_llama_config.num_hidden_layers

    def test_qwen3_generation_with_cache(self, device, tiny_qwen3_config):
        """Test that generation with cache produces same results as without."""
        torch.manual_seed(42)
        model = Qwen3ForCausalLM(tiny_qwen3_config).to(device)
        model.eval()

        batch_size = 1
        seq_len = 5
        input_ids = torch.randint(0, tiny_qwen3_config.vocab_size, (batch_size, seq_len), device=device)

        with torch.no_grad():
            # Generate with cache (default)
            torch.manual_seed(123)
            output_with_cache = model.generate(input_ids, max_new_tokens=10, use_cache=True)

            # Generate without cache
            torch.manual_seed(123)
            output_without_cache = model.generate(input_ids, max_new_tokens=10, use_cache=False)

        # Results should be identical
        assert torch.equal(output_with_cache, output_without_cache), \
            "Generation with and without cache should produce identical results"
