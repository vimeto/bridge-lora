"""Tests for INT8 quantization utilities."""

import pytest
import torch
import numpy as np

from src.collaborative.quantization import (
    QuantizationConfig,
    quantize_tensor_int8,
    dequantize_tensor_int8,
    serialize_quantized_tensor,
    deserialize_quantized_tensor,
    get_compression_ratio,
)
from src.collaborative.tcp_communication import (
    _serialize_tensor_quantized,
    _deserialize_tensor_quantized,
)


class TestQuantizationConfig:
    """Tests for QuantizationConfig."""

    def test_default_config(self):
        """Test default config has quantization disabled."""
        config = QuantizationConfig()
        assert config.enabled is False
        # Note: quantize_activations/gradients are True by default, but only used when enabled=True

    def test_enabled_config(self):
        """Test enabled config."""
        config = QuantizationConfig(enabled=True)
        assert config.enabled is True
        assert config.quantize_activations is True
        assert config.quantize_gradients is True

    def test_partial_config(self):
        """Test partial quantization config."""
        config = QuantizationConfig(
            enabled=True,
            quantize_activations=True,
            quantize_gradients=False,
        )
        assert config.enabled is True
        assert config.quantize_activations is True
        assert config.quantize_gradients is False


class TestQuantizeTensorInt8:
    """Tests for quantize_tensor_int8 function."""

    def test_basic_quantization(self):
        """Test basic tensor quantization."""
        tensor = torch.randn(4, 128)
        q_data, scale, dtype, shape = quantize_tensor_int8(tensor)

        assert q_data.dtype == torch.int8
        assert q_data.shape == tensor.shape
        assert scale > 0
        assert dtype == tensor.dtype
        assert shape == tensor.shape

    def test_bf16_quantization(self):
        """Test bfloat16 tensor quantization."""
        tensor = torch.randn(4, 128).bfloat16()
        q_data, scale, dtype, shape = quantize_tensor_int8(tensor)

        assert q_data.dtype == torch.int8
        assert dtype == torch.bfloat16

    def test_fp16_quantization(self):
        """Test float16 tensor quantization."""
        tensor = torch.randn(4, 128).half()
        q_data, scale, dtype, shape = quantize_tensor_int8(tensor)

        assert q_data.dtype == torch.int8
        assert dtype == torch.float16

    def test_zero_tensor(self):
        """Test quantization of all-zero tensor."""
        tensor = torch.zeros(4, 128)
        q_data, scale, dtype, shape = quantize_tensor_int8(tensor)

        assert q_data.dtype == torch.int8
        assert (q_data == 0).all()
        # Scale should be 1.0 to avoid division by zero
        assert scale == 1.0

    def test_3d_tensor(self):
        """Test quantization of 3D tensor (batch, seq, hidden)."""
        tensor = torch.randn(2, 512, 2560)  # Typical activation shape
        q_data, scale, dtype, shape = quantize_tensor_int8(tensor)

        assert q_data.dtype == torch.int8
        assert q_data.shape == tensor.shape
        assert shape == torch.Size([2, 512, 2560])


class TestDequantizeTensorInt8:
    """Tests for dequantize_tensor_int8 function."""

    def test_roundtrip(self):
        """Test quantize -> dequantize roundtrip."""
        tensor = torch.randn(4, 128)
        q_data, scale, dtype, shape = quantize_tensor_int8(tensor)
        result = dequantize_tensor_int8(q_data, scale, dtype, shape)

        assert result.dtype == tensor.dtype
        assert result.shape == tensor.shape
        # Check values are close (within quantization error)
        # Error should be at most scale (one quantization step)
        assert torch.allclose(result, tensor, atol=scale * 2)

    def test_roundtrip_bf16(self):
        """Test roundtrip for bfloat16 tensors."""
        tensor = torch.randn(4, 128).bfloat16()
        q_data, scale, dtype, shape = quantize_tensor_int8(tensor)
        result = dequantize_tensor_int8(q_data, scale, dtype, shape)

        assert result.dtype == torch.bfloat16
        assert result.shape == tensor.shape

    def test_device_placement(self):
        """Test device placement in dequantization."""
        tensor = torch.randn(4, 128)
        q_data, scale, dtype, shape = quantize_tensor_int8(tensor)
        result = dequantize_tensor_int8(q_data, scale, dtype, shape, device=torch.device("cpu"))

        assert result.device == torch.device("cpu")


class TestSerializeQuantizedTensor:
    """Tests for serialize/deserialize quantized tensor."""

    def test_serialize_deserialize(self):
        """Test serialization roundtrip."""
        tensor = torch.randn(4, 128)
        q_data, scale, dtype, shape = quantize_tensor_int8(tensor)
        data = serialize_quantized_tensor(q_data, scale, dtype, shape)

        assert isinstance(data, bytes)
        # Check data is smaller than original (for larger tensors)
        # For 4x128 float32 = 2048 bytes, quantized ~512 bytes
        original_size = 4 * 128 * 4  # float32
        assert len(data) < original_size

        # Deserialize and check
        result = deserialize_quantized_tensor(data)
        assert result.dtype == tensor.dtype
        assert result.shape == tensor.shape

    def test_large_tensor_serialization(self):
        """Test serialization of large tensor."""
        tensor = torch.randn(2, 512, 2560).bfloat16()  # ~2.5MB
        q_data, scale, dtype, shape = quantize_tensor_int8(tensor)
        data = serialize_quantized_tensor(q_data, scale, dtype, shape)

        # Check compression ratio
        original_size = 2 * 512 * 2560 * 2  # bf16
        quantized_size = len(data)
        ratio = original_size / quantized_size
        # Should be close to 2x compression for bf16
        assert ratio > 1.5

        result = deserialize_quantized_tensor(data)
        assert result.shape == tensor.shape
        assert result.dtype == torch.bfloat16


class TestSerializeTensorQuantized:
    """Tests for _serialize_tensor_quantized with flag header."""

    def test_quantized_serialization(self):
        """Test quantized serialization with flag."""
        tensor = torch.randn(4, 128)
        data = _serialize_tensor_quantized(tensor, quantize=True)

        assert isinstance(data, bytes)
        # First byte should be 1 (quantized)
        assert data[0] == 1

        result = _deserialize_tensor_quantized(data)
        assert result.shape == tensor.shape
        assert result.dtype == tensor.dtype

    def test_non_quantized_serialization(self):
        """Test non-quantized serialization with flag."""
        tensor = torch.randn(4, 128)
        data = _serialize_tensor_quantized(tensor, quantize=False)

        assert isinstance(data, bytes)
        # First byte should be 0 (not quantized)
        assert data[0] == 0

        result = _deserialize_tensor_quantized(data)
        assert result.shape == tensor.shape
        # Non-quantized should be exact
        assert torch.allclose(result, tensor)

    def test_mixed_quantization(self):
        """Test mixing quantized and non-quantized tensors."""
        tensor1 = torch.randn(4, 128)
        tensor2 = torch.randn(4, 128)

        data1 = _serialize_tensor_quantized(tensor1, quantize=True)
        data2 = _serialize_tensor_quantized(tensor2, quantize=False)

        result1 = _deserialize_tensor_quantized(data1)
        result2 = _deserialize_tensor_quantized(data2)

        assert result1.shape == tensor1.shape
        assert result2.shape == tensor2.shape


class TestCompressionRatio:
    """Tests for get_compression_ratio function."""

    def test_fp32_compression(self):
        """Test compression ratio for float32."""
        ratio = get_compression_ratio(torch.float32, 1000000)
        # 4 bytes -> 1 byte, should be ~4x
        assert ratio > 3.5
        assert ratio < 4.5

    def test_bf16_compression(self):
        """Test compression ratio for bfloat16."""
        ratio = get_compression_ratio(torch.bfloat16, 1000000)
        # 2 bytes -> 1 byte, should be ~2x
        assert ratio > 1.5
        assert ratio < 2.5

    def test_small_tensor_compression(self):
        """Test that small tensors have worse compression due to overhead."""
        # 100 elements - overhead is relatively larger
        ratio_small = get_compression_ratio(torch.float32, 100)
        ratio_large = get_compression_ratio(torch.float32, 1000000)
        # Larger tensors should have better compression
        assert ratio_large > ratio_small


class TestQuantizationAccuracy:
    """Tests for quantization accuracy and error bounds."""

    def test_error_bounds(self):
        """Test that quantization error is within expected bounds."""
        # For symmetric INT8 quantization, max error is scale
        for _ in range(10):
            tensor = torch.randn(100, 256)
            q_data, scale, dtype, shape = quantize_tensor_int8(tensor)
            result = dequantize_tensor_int8(q_data, scale, dtype, shape)

            error = (tensor - result).abs()
            # Max error should be approximately 1 quantization step
            # (scale for symmetric quantization)
            assert error.max().item() <= scale * 1.5

    def test_gradient_like_tensors(self):
        """Test quantization on gradient-like tensors (often small values)."""
        # Gradients often have small values with occasional larger values
        tensor = torch.randn(256, 256) * 0.01
        q_data, scale, dtype, shape = quantize_tensor_int8(tensor)
        result = dequantize_tensor_int8(q_data, scale, dtype, shape)

        # Relative error should be reasonable
        relative_error = (tensor - result).abs() / (tensor.abs() + 1e-8)
        # Some relative error is expected with quantization
        assert relative_error.mean().item() < 0.2  # Less than 20% average relative error

    def test_activation_like_tensors(self):
        """Test quantization on activation-like tensors."""
        # Activations from ReLU or similar - some sparsity
        tensor = torch.randn(16, 512, 256).clamp(min=0)
        q_data, scale, dtype, shape = quantize_tensor_int8(tensor)
        result = dequantize_tensor_int8(q_data, scale, dtype, shape)

        # Check zeros are preserved
        zero_mask = tensor == 0
        # Most zeros should still be close to zero
        assert (result[zero_mask].abs() < scale * 2).sum() / zero_mask.sum() > 0.95
