"""Tests for top-k gradient compression."""

import pytest
import torch
import tempfile
from pathlib import Path

from src.collaborative.quantization import (
    TopKConfig,
    topk_compress_tensor,
    topk_decompress_tensor,
    serialize_topk_tensor,
    deserialize_topk_tensor,
    serialize_tensor_with_topk,
    get_topk_compression_ratio,
    ResidualAccumulator,
)
from src.config.schema import TopKCompressionConfig, DistributedConfig
from src.config import load_config


class TestTopKConfig:
    """Test TopKConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = TopKConfig()
        assert config.enabled is False
        assert config.k == 0.01
        assert config.residual_accumulation is True

    def test_fraction_k(self):
        """Test k as fraction."""
        config = TopKConfig(k=0.05)
        assert config.get_k_for_tensor(10000) == 500  # 5% of 10000

    def test_absolute_k(self):
        """Test k as absolute count."""
        config = TopKConfig(k=100)
        assert config.get_k_for_tensor(10000) == 100

    def test_k_larger_than_tensor(self):
        """Test k larger than tensor size."""
        config = TopKConfig(k=500)
        assert config.get_k_for_tensor(100) == 100  # Capped at tensor size

    def test_minimum_k(self):
        """Test minimum k is always at least 1."""
        config = TopKConfig(k=0.0001)
        assert config.get_k_for_tensor(100) >= 1

    def test_invalid_k_raises(self):
        """Test that k <= 0 raises ValueError."""
        with pytest.raises(ValueError, match="k must be positive"):
            TopKConfig(k=0)
        with pytest.raises(ValueError, match="k must be positive"):
            TopKConfig(k=-0.5)


class TestTopKCompression:
    """Test top-k compression and decompression."""

    def test_basic_compression(self):
        """Test basic compression preserves top values."""
        tensor = torch.tensor([1.0, 5.0, 2.0, 8.0, 3.0])
        indices, values, metadata, residual = topk_compress_tensor(tensor, k=2)

        assert len(indices) == 2
        assert len(values) == 2
        # Should keep indices 1 and 3 (values 5.0 and 8.0)
        assert set(indices.tolist()) == {1, 3}
        assert set(values.tolist()) == {5.0, 8.0}

    def test_compression_with_fraction_k(self):
        """Test compression with k as fraction."""
        tensor = torch.randn(100)
        indices, values, metadata, residual = topk_compress_tensor(tensor, k=0.1)

        assert len(indices) == 10  # 10% of 100

    def test_decompression_reconstructs_shape(self):
        """Test decompression produces correct shape."""
        tensor = torch.randn(4, 8, 16)
        indices, values, metadata, residual = topk_compress_tensor(tensor, k=0.1)

        reconstructed = topk_decompress_tensor(indices, values, metadata)
        assert reconstructed.shape == tensor.shape

    def test_decompression_zeros_non_top(self):
        """Test non-top-k values are zeroed."""
        tensor = torch.tensor([1.0, 5.0, 2.0, 8.0, 3.0])
        indices, values, metadata, residual = topk_compress_tensor(tensor, k=2)
        reconstructed = topk_decompress_tensor(indices, values, metadata)

        # Values at indices 1 and 3 should be preserved
        # Values at indices 0, 2, 4 should be 0
        assert reconstructed[0].item() == 0.0
        assert reconstructed[2].item() == 0.0
        assert reconstructed[4].item() == 0.0
        # Top values preserved (note: we're comparing to original flat_tensor which was float)
        assert reconstructed[1].item() == 5.0
        assert reconstructed[3].item() == 8.0

    def test_residual_computation(self):
        """Test residual contains non-top-k values."""
        tensor = torch.tensor([1.0, 5.0, 2.0, 8.0, 3.0])
        indices, values, metadata, residual = topk_compress_tensor(tensor, k=2)

        assert residual is not None
        # Residual should contain values not sent (at indices 0, 2, 4)
        # and zeros at sent indices
        assert residual[1].item() == 0.0
        assert residual[3].item() == 0.0
        assert residual[0].item() == 1.0
        assert residual[2].item() == 2.0
        assert residual[4].item() == 3.0

    def test_no_residual_when_k_equals_size(self):
        """Test no residual when k >= tensor size."""
        tensor = torch.randn(100)
        indices, values, metadata, residual = topk_compress_tensor(tensor, k=100)

        assert residual is None

    def test_residual_accumulation(self):
        """Test error feedback with residual accumulation."""
        tensor1 = torch.tensor([1.0, 5.0, 2.0, 8.0, 3.0])
        indices1, values1, metadata1, residual1 = topk_compress_tensor(tensor1, k=2)

        # Second tensor plus accumulated residual
        tensor2 = torch.tensor([0.5, 0.5, 0.5, 0.5, 0.5])
        indices2, values2, metadata2, residual2 = topk_compress_tensor(
            tensor2, k=2, residual=residual1
        )

        # With residual, effective tensor is [1.5, 0.5, 2.5, 0.5, 3.5]
        # Top 2 should be indices 2 and 4 (values 2.5 and 3.5)
        assert set(indices2.tolist()) == {2, 4}

    def test_different_dtypes(self):
        """Test compression works with different dtypes."""
        for dtype in [torch.float32, torch.float16, torch.bfloat16]:
            tensor = torch.randn(100, dtype=dtype)
            indices, values, metadata, residual = topk_compress_tensor(tensor, k=0.1)
            reconstructed = topk_decompress_tensor(indices, values, metadata)

            assert reconstructed.dtype == dtype
            assert reconstructed.shape == tensor.shape

    def test_multidimensional_tensor(self):
        """Test compression works with multidimensional tensors."""
        tensor = torch.randn(2, 4, 8, 16)
        indices, values, metadata, residual = topk_compress_tensor(tensor, k=0.05)
        reconstructed = topk_decompress_tensor(indices, values, metadata)

        assert reconstructed.shape == tensor.shape
        # Check that correct number of elements are non-zero
        nonzero_count = (reconstructed != 0).sum().item()
        expected_k = int(0.05 * tensor.numel())
        assert nonzero_count == expected_k


class TestTopKSerialization:
    """Test top-k serialization and deserialization."""

    def test_round_trip(self):
        """Test serialize -> deserialize round trip."""
        tensor = torch.randn(100)
        indices, values, metadata, _ = topk_compress_tensor(tensor, k=0.1)

        serialized = serialize_topk_tensor(indices, values, metadata)
        deserialized = deserialize_topk_tensor(serialized)

        # Compare with direct decompression
        direct = topk_decompress_tensor(indices, values, metadata)
        assert torch.allclose(deserialized, direct)

    def test_serialization_size(self):
        """Test that serialized size is smaller than original."""
        tensor = torch.randn(10000)  # 40KB as float32
        indices, values, metadata, _ = topk_compress_tensor(tensor, k=0.01)  # 1%

        serialized = serialize_topk_tensor(indices, values, metadata)

        original_size = tensor.numel() * 4  # float32 = 4 bytes
        # With k=1%, we send 100 values + 100 indices + metadata
        # Should be much smaller than 40KB
        assert len(serialized) < original_size / 5  # At least 5x compression

    def test_serialize_tensor_with_topk_convenience(self):
        """Test convenience function for serialize with topk."""
        tensor = torch.randn(100)
        serialized, residual = serialize_tensor_with_topk(tensor, k=0.1)

        # Should be deserializable
        deserialized = deserialize_topk_tensor(serialized)
        assert deserialized.shape == tensor.shape

    def test_serialize_different_dtypes(self):
        """Test serialization preserves dtype."""
        for dtype in [torch.float32, torch.float16, torch.bfloat16]:
            tensor = torch.randn(100, dtype=dtype)
            indices, values, metadata, _ = topk_compress_tensor(tensor, k=0.1)

            serialized = serialize_topk_tensor(indices, values, metadata)
            deserialized = deserialize_topk_tensor(serialized)

            assert deserialized.dtype == dtype

    def test_serialize_with_device(self):
        """Test deserialization to specific device."""
        tensor = torch.randn(100)
        indices, values, metadata, _ = topk_compress_tensor(tensor, k=0.1)
        serialized = serialize_topk_tensor(indices, values, metadata)

        # Deserialize to CPU (always available)
        deserialized = deserialize_topk_tensor(serialized, device=torch.device("cpu"))
        assert deserialized.device.type == "cpu"


class TestCompressionRatio:
    """Test compression ratio calculations."""

    def test_high_compression_ratio(self):
        """Test 1% k gives high compression ratio."""
        ratio = get_topk_compression_ratio(torch.float32, 10000, k=0.01)
        # Should be roughly 100x / overhead
        assert ratio > 5  # Conservative estimate due to overhead

    def test_low_compression_ratio(self):
        """Test 50% k gives lower compression ratio."""
        ratio = get_topk_compression_ratio(torch.float32, 10000, k=0.5)
        # With 50% k, compression is much lower
        assert ratio < 3

    def test_compression_ratio_different_dtypes(self):
        """Test compression ratio varies by dtype."""
        ratio_fp32 = get_topk_compression_ratio(torch.float32, 10000, k=0.01)
        ratio_fp16 = get_topk_compression_ratio(torch.float16, 10000, k=0.01)

        # fp32 should have higher ratio (more bytes saved)
        assert ratio_fp32 > ratio_fp16


class TestResidualAccumulator:
    """Test ResidualAccumulator class."""

    def test_initial_state(self):
        """Test accumulator starts empty."""
        acc = ResidualAccumulator()
        assert acc.get((10, 10)) is None

    def test_update_and_get(self):
        """Test updating and retrieving residuals."""
        acc = ResidualAccumulator()
        residual = torch.randn(10, 10)

        acc.update((10, 10), residual)
        retrieved = acc.get((10, 10))

        assert retrieved is not None
        assert torch.equal(retrieved, residual)

    def test_update_with_none_clears(self):
        """Test updating with None clears residual."""
        acc = ResidualAccumulator()
        acc.update((10, 10), torch.randn(10, 10))
        acc.update((10, 10), None)

        assert acc.get((10, 10)) is None

    def test_multiple_shapes(self):
        """Test accumulator handles multiple shapes."""
        acc = ResidualAccumulator()

        r1 = torch.randn(10, 10)
        r2 = torch.randn(20, 5)

        acc.update((10, 10), r1)
        acc.update((20, 5), r2)

        assert torch.equal(acc.get((10, 10)), r1)
        assert torch.equal(acc.get((20, 5)), r2)

    def test_clear(self):
        """Test clear removes all residuals."""
        acc = ResidualAccumulator()
        acc.update((10, 10), torch.randn(10, 10))
        acc.update((20, 5), torch.randn(20, 5))

        acc.clear()

        assert acc.get((10, 10)) is None
        assert acc.get((20, 5)) is None


class TestTopKConfigSchema:
    """Test TopKCompressionConfig in config schema."""

    def test_schema_defaults(self):
        """Test TopKCompressionConfig default values."""
        config = TopKCompressionConfig()
        assert config.enabled is False
        assert config.k == 0.01
        assert config.residual_accumulation is True
        assert config.apply_to_activations is False
        assert config.apply_to_gradients is True

    def test_schema_custom_values(self):
        """Test TopKCompressionConfig with custom values."""
        config = TopKCompressionConfig(
            enabled=True,
            k=0.05,
            residual_accumulation=False,
            apply_to_activations=True,
            apply_to_gradients=True,
        )
        assert config.enabled is True
        assert config.k == 0.05
        assert config.residual_accumulation is False
        assert config.apply_to_activations is True

    def test_schema_validation(self):
        """Test TopKCompressionConfig validation."""
        with pytest.raises(ValueError, match="k must be positive"):
            TopKCompressionConfig(k=0)
        with pytest.raises(ValueError, match="k must be positive"):
            TopKCompressionConfig(k=-0.1)

    def test_distributed_config_integration(self):
        """Test TopKCompressionConfig integration with DistributedConfig."""
        config = DistributedConfig(
            enabled=True,
            topk=TopKCompressionConfig(enabled=True, k=0.05),
        )
        assert config.topk.enabled is True
        assert config.topk.k == 0.05

    def test_distributed_config_from_dict(self):
        """Test parsing TopKCompressionConfig from dict."""
        config = DistributedConfig(
            enabled=True,
            topk={
                "enabled": True,
                "k": 0.1,
                "residual_accumulation": False,
            },
        )
        assert isinstance(config.topk, TopKCompressionConfig)
        assert config.topk.enabled is True
        assert config.topk.k == 0.1
        assert config.topk.residual_accumulation is False

    def test_topk_from_yaml(self):
        """Test loading TopKCompressionConfig from YAML."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("""
model:
  name: qwen3

collaborative:
  enabled: true
  distributed:
    enabled: true
    host: localhost
    base_port: 50000
    topk:
      enabled: true
      k: 0.05
      residual_accumulation: true
      apply_to_gradients: true
""")
            config_path = f.name

        try:
            config = load_config(config_path)
            topk = config.collaborative.distributed.topk
            assert topk.enabled is True
            assert topk.k == 0.05
            assert topk.residual_accumulation is True
            assert topk.apply_to_gradients is True
        finally:
            Path(config_path).unlink()


class TestTCPSerializationIntegration:
    """Test top-k integration with TCP serialization layer."""

    def test_tcp_serialize_deserialize_topk(self):
        """Test serialize/deserialize through TCP layer."""
        from src.collaborative.tcp_communication import (
            _serialize_tensor_topk,
            _deserialize_tensor_quantized,
            COMPRESSION_TOPK,
        )

        tensor = torch.randn(1000)
        serialized, residual = _serialize_tensor_topk(tensor, k=0.1)

        # Check header byte
        import struct
        flag = struct.unpack("B", serialized[:1])[0]
        assert flag == COMPRESSION_TOPK

        # Deserialize
        decompressed = _deserialize_tensor_quantized(serialized)
        assert decompressed.shape == tensor.shape
        assert (decompressed != 0).sum().item() == 100  # 10% of 1000

    def test_tcp_backward_compatibility(self):
        """Test that INT8 and no-compression still work."""
        from src.collaborative.tcp_communication import (
            _serialize_tensor_quantized,
            _deserialize_tensor_quantized,
            COMPRESSION_NONE,
            COMPRESSION_INT8,
        )

        tensor = torch.randn(100)

        # No compression
        serialized_none = _serialize_tensor_quantized(tensor, quantize=False)
        import struct
        flag = struct.unpack("B", serialized_none[:1])[0]
        assert flag == COMPRESSION_NONE
        decompressed = _deserialize_tensor_quantized(serialized_none)
        assert torch.allclose(decompressed, tensor.cpu(), rtol=1e-5)

        # INT8 compression
        serialized_int8 = _serialize_tensor_quantized(tensor, quantize=True)
        flag = struct.unpack("B", serialized_int8[:1])[0]
        assert flag == COMPRESSION_INT8
        decompressed = _deserialize_tensor_quantized(serialized_int8)
        assert decompressed.shape == tensor.shape

    def test_tcp_topk_with_residual(self):
        """Test top-k serialization with residual feedback."""
        from src.collaborative.tcp_communication import (
            _serialize_tensor_topk,
            _deserialize_tensor_quantized,
        )

        tensor1 = torch.randn(100)
        serialized1, residual1 = _serialize_tensor_topk(tensor1, k=0.1, residual=None)

        assert residual1 is not None
        assert residual1.numel() == 100

        # Second tensor with residual
        tensor2 = torch.randn(100)
        serialized2, residual2 = _serialize_tensor_topk(tensor2, k=0.1, residual=residual1)

        # Both should deserialize
        decompressed1 = _deserialize_tensor_quantized(serialized1)
        decompressed2 = _deserialize_tensor_quantized(serialized2)
        assert decompressed1.shape == tensor1.shape
        assert decompressed2.shape == tensor2.shape

    def test_tcp_topk_large_tensor_compression(self):
        """Test that top-k provides good compression on large tensors."""
        from src.collaborative.tcp_communication import _serialize_tensor_topk

        # 1M elements, 4MB as float32
        tensor = torch.randn(1000000)
        serialized, _ = _serialize_tensor_topk(tensor, k=0.01)

        original_size = tensor.numel() * 4
        compressed_size = len(serialized)
        ratio = original_size / compressed_size

        # With 1% k, should get significant compression
        assert ratio > 10  # At least 10x compression


class TestTopKGradientIntegration:
    """Test top-k compression with gradient-like tensors."""

    def test_gradient_sparsity_pattern(self):
        """Test compression of gradient-like tensors."""
        # Create gradient-like tensor (some large, many small values)
        gradient = torch.randn(1000) * 0.01
        gradient[::100] = torch.randn(10) * 10  # Sparse large values

        indices, values, metadata, residual = topk_compress_tensor(gradient, k=0.01)

        # Should capture the large values
        assert len(indices) == 10

    def test_multiple_compression_steps(self):
        """Test error feedback improves over multiple steps."""
        torch.manual_seed(42)

        # Simulate gradient accumulation over steps
        acc = ResidualAccumulator()
        total_reconstructed = torch.zeros(100)

        for _ in range(10):
            gradient = torch.randn(100)
            indices, values, metadata, residual = topk_compress_tensor(
                gradient, k=0.1, residual=acc.get((100,))
            )
            acc.update((100,), residual)

            reconstructed = topk_decompress_tensor(indices, values, metadata)
            total_reconstructed += reconstructed

        # With error feedback, more of the gradient should be captured over time
        # The residual should be smaller after many steps
        final_residual = acc.get((100,))
        if final_residual is not None:
            # Residual should exist but be small compared to accumulated gradients
            assert final_residual.abs().max() < 5.0  # Reasonable bound

    def test_bf16_gradient_compression(self):
        """Test compression works with bf16 gradients (common in training)."""
        gradient = torch.randn(1000, dtype=torch.bfloat16)

        indices, values, metadata, residual = topk_compress_tensor(gradient, k=0.05)
        reconstructed = topk_decompress_tensor(indices, values, metadata)

        assert reconstructed.dtype == torch.bfloat16
        assert reconstructed.shape == gradient.shape
        # Non-zero count should match k
        assert (reconstructed != 0).sum().item() == 50
