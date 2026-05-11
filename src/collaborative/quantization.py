"""INT8 quantization utilities for communication compression.

This module provides symmetric per-tensor INT8 quantization for reducing
communication bandwidth in distributed training.

The quantization scheme:
- Uses symmetric quantization (zero_point = 0)
- Per-tensor scale factor: scale = max(abs(tensor)) / 127
- Quantized values: q = round(tensor / scale).clamp(-128, 127)
- Dequantized values: tensor = q * scale

Memory savings:
- Original: bfloat16/float32 = 2-4 bytes per element
- Quantized: int8 + scale (1 byte per element + 4 bytes for scale)
- ~50% reduction for bf16, ~75% reduction for fp32

Usage:
    # Quantize before sending
    q_data, scale, original_dtype, original_shape = quantize_tensor_int8(tensor)

    # Dequantize after receiving
    tensor = dequantize_tensor_int8(q_data, scale, original_dtype, original_shape)
"""

import io
from dataclasses import dataclass
from typing import Tuple, Optional

import torch


@dataclass
class QuantizationConfig:
    """Configuration for quantization.

    Attributes:
        quantize_activations: Whether to quantize activation tensors (forward pass)
        quantize_gradients: Whether to quantize gradient tensors (backward pass)
        enabled: Master switch to enable/disable all quantization
    """

    enabled: bool = False
    quantize_activations: bool = True
    quantize_gradients: bool = True

    def __post_init__(self):
        # If not enabled, disable all quantization
        if not self.enabled:
            self.quantize_activations = False
            self.quantize_gradients = False


def quantize_tensor_int8(
    tensor: torch.Tensor,
) -> Tuple[torch.Tensor, float, torch.dtype, torch.Size]:
    """Quantize a tensor to INT8 using symmetric per-tensor quantization.

    Args:
        tensor: Input tensor to quantize (any dtype)

    Returns:
        Tuple of:
        - q_data: Quantized INT8 tensor (on CPU)
        - scale: Scale factor for dequantization
        - original_dtype: Original tensor dtype
        - original_shape: Original tensor shape
    """
    original_dtype = tensor.dtype
    original_shape = tensor.shape

    # Move to CPU and convert to float32 for quantization math
    tensor_cpu = tensor.detach().float().cpu()

    # Compute scale using max absolute value
    max_abs = tensor_cpu.abs().max().item()
    if max_abs == 0:
        # All zeros - avoid division by zero
        scale = 1.0
    else:
        scale = max_abs / 127.0

    # Quantize: q = round(tensor / scale).clamp(-128, 127)
    q_data = torch.clamp(
        torch.round(tensor_cpu / scale),
        -128,
        127,
    ).to(torch.int8)

    return q_data, scale, original_dtype, original_shape


def dequantize_tensor_int8(
    q_data: torch.Tensor,
    scale: float,
    original_dtype: torch.dtype,
    original_shape: torch.Size,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Dequantize an INT8 tensor back to original dtype.

    Args:
        q_data: Quantized INT8 tensor
        scale: Scale factor from quantization
        original_dtype: Target dtype for output
        original_shape: Target shape for output
        device: Target device (default: CPU)

    Returns:
        Dequantized tensor in original dtype
    """
    # Dequantize: tensor = q * scale
    tensor = q_data.float() * scale

    # Reshape and convert to original dtype
    tensor = tensor.view(original_shape).to(original_dtype)

    # Move to target device
    if device is not None:
        tensor = tensor.to(device)

    return tensor


def serialize_quantized_tensor(
    q_data: torch.Tensor,
    scale: float,
    original_dtype: torch.dtype,
    original_shape: torch.Size,
) -> bytes:
    """Serialize a quantized tensor to bytes.

    Format:
    - 4 bytes: scale (float32)
    - 1 byte: dtype code
    - 4 bytes: number of dimensions
    - N*4 bytes: shape dimensions
    - M bytes: quantized data

    Args:
        q_data: Quantized INT8 tensor
        scale: Scale factor
        original_dtype: Original dtype
        original_shape: Original shape

    Returns:
        Serialized bytes
    """
    import struct

    buffer = io.BytesIO()

    # Write scale as float32
    buffer.write(struct.pack("f", scale))

    # Write dtype code (1 byte)
    dtype_map = {
        torch.float32: 0,
        torch.float16: 1,
        torch.bfloat16: 2,
        torch.float64: 3,
    }
    dtype_code = dtype_map.get(original_dtype, 0)
    buffer.write(struct.pack("B", dtype_code))

    # Write number of dimensions
    ndim = len(original_shape)
    buffer.write(struct.pack("I", ndim))

    # Write shape dimensions
    for dim in original_shape:
        buffer.write(struct.pack("I", dim))

    # Write quantized data (contiguous int8 bytes)
    q_data_contiguous = q_data.contiguous()
    buffer.write(q_data_contiguous.numpy().tobytes())

    return buffer.getvalue()


def deserialize_quantized_tensor(
    data: bytes,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Deserialize bytes back to a dequantized tensor.

    Args:
        data: Serialized bytes from serialize_quantized_tensor
        device: Target device for output tensor

    Returns:
        Dequantized tensor
    """
    import struct
    import numpy as np

    buffer = io.BytesIO(data)

    # Read scale
    scale = struct.unpack("f", buffer.read(4))[0]

    # Read dtype code
    dtype_code = struct.unpack("B", buffer.read(1))[0]
    dtype_map = {
        0: torch.float32,
        1: torch.float16,
        2: torch.bfloat16,
        3: torch.float64,
    }
    original_dtype = dtype_map.get(dtype_code, torch.float32)

    # Read number of dimensions
    ndim = struct.unpack("I", buffer.read(4))[0]

    # Read shape dimensions
    shape = []
    for _ in range(ndim):
        dim = struct.unpack("I", buffer.read(4))[0]
        shape.append(dim)
    original_shape = torch.Size(shape)

    # Read quantized data
    q_bytes = buffer.read()
    q_array = np.frombuffer(q_bytes, dtype=np.int8)
    q_data = torch.from_numpy(q_array.copy())

    # Dequantize
    tensor = dequantize_tensor_int8(
        q_data, scale, original_dtype, original_shape, device
    )

    return tensor


def serialize_tensor_with_quantization(
    tensor: torch.Tensor,
    quantize: bool = True,
) -> Tuple[bytes, bool]:
    """Serialize a tensor with optional INT8 quantization.

    This is a convenience function that handles both quantized and
    unquantized serialization.

    Args:
        tensor: Tensor to serialize
        quantize: Whether to use INT8 quantization

    Returns:
        Tuple of (serialized_bytes, was_quantized)
    """
    if quantize:
        q_data, scale, dtype, shape = quantize_tensor_int8(tensor)
        data = serialize_quantized_tensor(q_data, scale, dtype, shape)
        return data, True
    else:
        # Use standard torch.save serialization
        buffer = io.BytesIO()
        torch.save(tensor.cpu(), buffer)
        return buffer.getvalue(), False


def deserialize_tensor_with_quantization(
    data: bytes,
    was_quantized: bool,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Deserialize a tensor that may have been quantized.

    Args:
        data: Serialized bytes
        was_quantized: Whether the tensor was quantized
        device: Target device for output

    Returns:
        Deserialized tensor
    """
    if was_quantized:
        tensor = deserialize_quantized_tensor(data, device)
    else:
        buffer = io.BytesIO(data)
        # Note: weights_only=False is safe here since this is internal tensor communication
        # between processes we control, not external model loading
        tensor = torch.load(buffer, weights_only=False)
        if device is not None:
            tensor = tensor.to(device)
    return tensor


def get_compression_ratio(
    original_dtype: torch.dtype,
    num_elements: int,
) -> float:
    """Calculate the compression ratio for INT8 quantization.

    Args:
        original_dtype: Original tensor dtype
        num_elements: Number of elements in tensor

    Returns:
        Compression ratio (original_size / quantized_size)
    """
    dtype_bytes = {
        torch.float32: 4,
        torch.float16: 2,
        torch.bfloat16: 2,
        torch.float64: 8,
    }

    original_bytes = dtype_bytes.get(original_dtype, 4) * num_elements

    # Quantized size: 1 byte per element + ~13 bytes overhead (scale, dtype, shape)
    quantized_bytes = num_elements + 13

    return original_bytes / quantized_bytes


# =============================================================================
# Top-K Gradient Compression
# =============================================================================
#
# Top-k compression keeps only the k largest magnitude gradients, transmitting
# a sparse representation. This provides significant bandwidth reduction while
# preserving the most important gradient information.
#
# Two modes:
#   - k as integer: Keep exactly k elements
#   - k as float (0.0-1.0): Keep top k% of elements
#
# Format:
#   - indices: Positions of kept values (int32 or int64)
#   - values: The kept gradient values (original dtype)
#   - metadata: Original shape, dtype, total elements
#


@dataclass
class TopKConfig:
    """Configuration for top-k gradient compression.

    Attributes:
        enabled: Whether to use top-k compression
        k: Number of elements to keep. If float in (0, 1), treated as fraction.
        residual_accumulation: Whether to accumulate residuals for error feedback
        combine_with_int8: Whether to also quantize values to INT8 after Top-K selection.
            This provides additional bandwidth reduction on the values portion.
    """

    enabled: bool = False
    k: float = 0.01  # Keep top 1% by default
    residual_accumulation: bool = True
    combine_with_int8: bool = False  # NEW: Enable Top-K + INT8 combined compression

    def __post_init__(self):
        if self.k <= 0:
            raise ValueError("k must be positive")
        if isinstance(self.k, float) and self.k > 1.0:
            # If k > 1.0, treat as integer count
            self.k = int(self.k)

    def get_k_for_tensor(self, num_elements: int) -> int:
        """Get the actual k value for a tensor with given number of elements.

        Args:
            num_elements: Total number of elements in tensor

        Returns:
            Number of elements to keep
        """
        if isinstance(self.k, float) and self.k <= 1.0:
            # k is a fraction
            k_int = max(1, int(self.k * num_elements))
        else:
            # k is an absolute count
            k_int = min(int(self.k), num_elements)
        return k_int


def topk_compress_tensor(
    tensor: torch.Tensor,
    k: int | float,
    residual: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Compress a tensor using top-k selection.

    Keeps only the k largest magnitude values. Optionally accumulates
    residuals (values that were not sent) for error feedback.

    Args:
        tensor: Input tensor to compress
        k: Number of elements to keep. If float in (0, 1), treated as fraction.
        residual: Previous residual to add before compression (for error feedback)

    Returns:
        Tuple of:
        - indices: Flat indices of kept values (int64)
        - values: The kept values (original dtype)
        - metadata: Tensor containing [num_elements, ndim, *shape]
        - new_residual: Updated residual (values not sent), or None if k >= num_elements
    """
    original_shape = tensor.shape
    original_dtype = tensor.dtype
    num_elements = tensor.numel()

    # Compute effective k
    if isinstance(k, float) and k <= 1.0:
        k_int = max(1, int(k * num_elements))
    else:
        k_int = min(int(k), num_elements)

    # Flatten tensor
    flat_tensor = tensor.detach().flatten().float()

    # Add residual if provided (error feedback)
    if residual is not None:
        flat_tensor = flat_tensor + residual.flatten().float()

    # Get top-k indices by magnitude
    _, indices = torch.topk(flat_tensor.abs(), k_int, sorted=False)

    # Get values at those indices
    values = flat_tensor[indices].to(original_dtype)

    # Compute new residual (what we didn't send)
    if k_int < num_elements:
        new_residual = flat_tensor.clone()
        new_residual[indices] = 0.0
        new_residual = new_residual.to(original_dtype)
    else:
        new_residual = None

    # Create metadata tensor: [num_elements, dtype_code, ndim, *shape]
    dtype_map = {
        torch.float32: 0,
        torch.float16: 1,
        torch.bfloat16: 2,
        torch.float64: 3,
    }
    dtype_code = dtype_map.get(original_dtype, 0)
    metadata = torch.tensor(
        [num_elements, dtype_code, len(original_shape)] + list(original_shape),
        dtype=torch.int64,
    )

    return indices.cpu(), values.cpu(), metadata.cpu(), new_residual


def topk_decompress_tensor(
    indices: torch.Tensor,
    values: torch.Tensor,
    metadata: torch.Tensor,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Decompress a top-k compressed tensor.

    Reconstructs the full tensor from sparse representation, filling
    non-selected positions with zeros.

    Args:
        indices: Flat indices of kept values
        values: The kept values
        metadata: Tensor containing [num_elements, dtype_code, ndim, *shape]
        device: Target device for output

    Returns:
        Reconstructed tensor (with zeros where values were not kept)
    """
    # Parse metadata
    num_elements = int(metadata[0].item())
    dtype_code = int(metadata[1].item())
    ndim = int(metadata[2].item())
    shape = [int(metadata[3 + i].item()) for i in range(ndim)]

    dtype_map = {
        0: torch.float32,
        1: torch.float16,
        2: torch.bfloat16,
        3: torch.float64,
    }
    original_dtype = dtype_map.get(dtype_code, torch.float32)

    # Create output tensor filled with zeros
    output = torch.zeros(num_elements, dtype=original_dtype)

    # Fill in the kept values
    output[indices.long()] = values.to(original_dtype)

    # Reshape to original shape
    output = output.view(shape)

    if device is not None:
        output = output.to(device)

    return output


def serialize_topk_tensor(
    indices: torch.Tensor,
    values: torch.Tensor,
    metadata: torch.Tensor,
) -> bytes:
    """Serialize a top-k compressed tensor to bytes.

    Format:
    - 4 bytes: Number of kept values (k)
    - 4 bytes: Metadata length
    - N bytes: Metadata as int64
    - k*8 bytes: Indices as int64
    - k*dtype_size bytes: Values

    Args:
        indices: Flat indices of kept values
        values: The kept values
        metadata: Tensor containing [num_elements, dtype_code, ndim, *shape]

    Returns:
        Serialized bytes
    """
    import struct

    buffer = io.BytesIO()

    k = len(indices)
    metadata_len = len(metadata)

    # Write k and metadata length
    buffer.write(struct.pack("I", k))
    buffer.write(struct.pack("I", metadata_len))

    # Write metadata
    metadata_np = metadata.numpy().astype("int64")
    buffer.write(metadata_np.tobytes())

    # Write indices
    indices_np = indices.numpy().astype("int64")
    buffer.write(indices_np.tobytes())

    # Write values using torch.save for dtype preservation
    values_buffer = io.BytesIO()
    torch.save(values, values_buffer)
    values_bytes = values_buffer.getvalue()
    buffer.write(struct.pack("I", len(values_bytes)))
    buffer.write(values_bytes)

    return buffer.getvalue()


def deserialize_topk_tensor(
    data: bytes,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Deserialize bytes back to a decompressed tensor.

    Args:
        data: Serialized bytes from serialize_topk_tensor
        device: Target device for output tensor

    Returns:
        Decompressed tensor
    """
    import struct
    import numpy as np

    buffer = io.BytesIO(data)

    # Read k and metadata length
    k = struct.unpack("I", buffer.read(4))[0]
    metadata_len = struct.unpack("I", buffer.read(4))[0]

    # Read metadata
    metadata_bytes = buffer.read(metadata_len * 8)  # int64 = 8 bytes
    metadata_np = np.frombuffer(metadata_bytes, dtype=np.int64)
    metadata = torch.from_numpy(metadata_np.copy())

    # Read indices
    indices_bytes = buffer.read(k * 8)  # int64 = 8 bytes
    indices_np = np.frombuffer(indices_bytes, dtype=np.int64)
    indices = torch.from_numpy(indices_np.copy())

    # Read values
    values_len = struct.unpack("I", buffer.read(4))[0]
    values_bytes = buffer.read(values_len)
    values_buffer = io.BytesIO(values_bytes)
    values = torch.load(values_buffer, weights_only=False)

    # Decompress
    return topk_decompress_tensor(indices, values, metadata, device)


def serialize_tensor_with_topk(
    tensor: torch.Tensor,
    k: int | float,
    residual: Optional[torch.Tensor] = None,
) -> Tuple[bytes, Optional[torch.Tensor]]:
    """Serialize a tensor with top-k compression.

    Convenience function that compresses and serializes in one call.

    Args:
        tensor: Tensor to serialize
        k: Number of elements to keep (or fraction if < 1.0)
        residual: Previous residual for error feedback

    Returns:
        Tuple of (serialized_bytes, new_residual)
    """
    indices, values, metadata, new_residual = topk_compress_tensor(tensor, k, residual)
    data = serialize_topk_tensor(indices, values, metadata)
    return data, new_residual


def get_topk_compression_ratio(
    original_dtype: torch.dtype,
    num_elements: int,
    k: int | float,
) -> float:
    """Calculate the compression ratio for top-k compression.

    Args:
        original_dtype: Original tensor dtype
        num_elements: Number of elements in tensor
        k: Number of elements to keep (or fraction if < 1.0)

    Returns:
        Compression ratio (original_size / compressed_size)
    """
    dtype_bytes = {
        torch.float32: 4,
        torch.float16: 2,
        torch.bfloat16: 2,
        torch.float64: 8,
    }

    # Compute effective k
    if isinstance(k, float) and k <= 1.0:
        k_int = max(1, int(k * num_elements))
    else:
        k_int = min(int(k), num_elements)

    original_bytes = dtype_bytes.get(original_dtype, 4) * num_elements

    # Compressed size:
    # - 4 bytes: k
    # - 4 bytes: metadata length
    # - metadata_len * 8 bytes: metadata (int64)
    # - k * 8 bytes: indices (int64)
    # - k * dtype_bytes: values + some overhead for torch.save
    metadata_len = 3 + len([])  # Approximate, depends on shape
    value_bytes = dtype_bytes.get(original_dtype, 4)
    compressed_bytes = 8 + metadata_len * 8 + k_int * 8 + k_int * value_bytes + 100  # +100 for torch.save overhead

    return original_bytes / compressed_bytes


class ResidualAccumulator:
    """Manages residual accumulation for top-k compression with error feedback.

    Error feedback helps recover information lost during compression by
    accumulating the residual (values not sent) and adding it to the next
    gradient before compression.

    Usage:
        accumulator = ResidualAccumulator()
        for batch in data:
            gradient = compute_gradient(batch)
            compressed, residual = topk_compress_tensor(
                gradient, k=0.01, residual=accumulator.get(gradient.shape)
            )
            accumulator.update(gradient.shape, residual)
            send(compressed)
    """

    def __init__(self):
        self._residuals: dict[tuple, torch.Tensor] = {}

    def get(self, shape: torch.Size | tuple) -> Optional[torch.Tensor]:
        """Get residual for a given shape.

        Args:
            shape: Shape of the tensor to get residual for

        Returns:
            Residual tensor if exists, None otherwise
        """
        return self._residuals.get(tuple(shape))

    def update(self, shape: torch.Size | tuple, residual: Optional[torch.Tensor]):
        """Update residual for a given shape.

        Args:
            shape: Shape of the tensor
            residual: New residual, or None to clear
        """
        key = tuple(shape)
        if residual is not None:
            self._residuals[key] = residual
        elif key in self._residuals:
            del self._residuals[key]

    def clear(self):
        """Clear all residuals."""
        self._residuals.clear()


# =============================================================================
# Combined INT8 + Top-K Compression
# =============================================================================
#
# This combines the benefits of both compression methods:
# 1. Top-K first: Select only the k largest magnitude gradients
# 2. INT8 second: Quantize the selected values to 8-bit integers
#
# This provides multiplicative bandwidth reduction:
# - Top-K 5%: ~20x reduction (before index overhead)
# - INT8: ~2x reduction on values
# - Combined: Significant additional reduction on the values portion
#
# Note: Indices are still stored as int32/int64, so the main benefit
# is on the values portion of the serialization.


def topk_int8_compress_tensor(
    tensor: torch.Tensor,
    k: int | float,
    residual: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, float, torch.Tensor, Optional[torch.Tensor]]:
    """Compress a tensor using Top-K selection followed by INT8 quantization.

    This combines the sparsity of Top-K with the precision reduction of INT8
    for maximum bandwidth efficiency.

    Args:
        tensor: Input tensor to compress
        k: Number of elements to keep. If float in (0, 1), treated as fraction.
        residual: Previous residual to add before compression (for error feedback)

    Returns:
        Tuple of:
        - indices: Flat indices of kept values (int64)
        - q_values: Quantized INT8 values
        - scale: Scale factor for dequantization
        - metadata: Tensor containing [num_elements, dtype_code, ndim, *shape]
        - new_residual: Updated residual (values not sent), or None if k >= num_elements
    """
    original_shape = tensor.shape
    original_dtype = tensor.dtype
    num_elements = tensor.numel()

    # Compute effective k
    if isinstance(k, float) and k <= 1.0:
        k_int = max(1, int(k * num_elements))
    else:
        k_int = min(int(k), num_elements)

    # Flatten tensor
    flat_tensor = tensor.detach().flatten().float()

    # Add residual if provided (error feedback)
    if residual is not None:
        flat_tensor = flat_tensor + residual.flatten().float()

    # Get top-k indices by magnitude
    _, indices = torch.topk(flat_tensor.abs(), k_int, sorted=False)

    # Get values at those indices
    values = flat_tensor[indices]

    # Quantize the selected values to INT8
    max_abs = values.abs().max().item()
    if max_abs == 0:
        scale = 1.0
    else:
        scale = max_abs / 127.0

    q_values = torch.clamp(
        torch.round(values / scale),
        -128,
        127,
    ).to(torch.int8)

    # Compute new residual (what we didn't send)
    if k_int < num_elements:
        new_residual = flat_tensor.clone()
        new_residual[indices] = 0.0
        new_residual = new_residual.to(original_dtype)
    else:
        new_residual = None

    # Create metadata tensor: [num_elements, dtype_code, ndim, *shape]
    dtype_map = {
        torch.float32: 0,
        torch.float16: 1,
        torch.bfloat16: 2,
        torch.float64: 3,
    }
    dtype_code = dtype_map.get(original_dtype, 0)
    metadata = torch.tensor(
        [num_elements, dtype_code, len(original_shape)] + list(original_shape),
        dtype=torch.int64,
    )

    return indices.cpu(), q_values.cpu(), scale, metadata.cpu(), new_residual


def topk_int8_decompress_tensor(
    indices: torch.Tensor,
    q_values: torch.Tensor,
    scale: float,
    metadata: torch.Tensor,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Decompress a Top-K + INT8 compressed tensor.

    First dequantizes the INT8 values, then reconstructs the sparse tensor.

    Args:
        indices: Flat indices of kept values
        q_values: Quantized INT8 values
        scale: Scale factor from quantization
        metadata: Tensor containing [num_elements, dtype_code, ndim, *shape]
        device: Target device for output

    Returns:
        Reconstructed tensor (with zeros where values were not kept)
    """
    # Parse metadata
    num_elements = int(metadata[0].item())
    dtype_code = int(metadata[1].item())
    ndim = int(metadata[2].item())
    shape = [int(metadata[3 + i].item()) for i in range(ndim)]

    dtype_map = {
        0: torch.float32,
        1: torch.float16,
        2: torch.bfloat16,
        3: torch.float64,
    }
    original_dtype = dtype_map.get(dtype_code, torch.float32)

    # Dequantize values
    values = q_values.float() * scale

    # Create output tensor filled with zeros
    output = torch.zeros(num_elements, dtype=original_dtype)

    # Fill in the kept values
    output[indices.long()] = values.to(original_dtype)

    # Reshape to original shape
    output = output.view(shape)

    if device is not None:
        output = output.to(device)

    return output


def serialize_topk_int8_tensor(
    indices: torch.Tensor,
    q_values: torch.Tensor,
    scale: float,
    metadata: torch.Tensor,
) -> bytes:
    """Serialize a Top-K + INT8 compressed tensor to bytes.

    Format:
    - 4 bytes: Number of kept values (k)
    - 4 bytes: Scale (float32)
    - 4 bytes: Metadata length
    - N bytes: Metadata as int64
    - k*8 bytes: Indices as int64
    - k bytes: Quantized values as int8

    This is more compact than regular Top-K because values are int8 instead
    of the original dtype (typically bf16 = 2 bytes or fp32 = 4 bytes).

    Args:
        indices: Flat indices of kept values
        q_values: Quantized INT8 values
        scale: Scale factor
        metadata: Tensor containing [num_elements, dtype_code, ndim, *shape]

    Returns:
        Serialized bytes
    """
    import struct

    buffer = io.BytesIO()

    k = len(indices)
    metadata_len = len(metadata)

    # Write k
    buffer.write(struct.pack("I", k))

    # Write scale
    buffer.write(struct.pack("f", scale))

    # Write metadata length
    buffer.write(struct.pack("I", metadata_len))

    # Write metadata
    metadata_np = metadata.numpy().astype("int64")
    buffer.write(metadata_np.tobytes())

    # Write indices
    indices_np = indices.numpy().astype("int64")
    buffer.write(indices_np.tobytes())

    # Write quantized values (int8 = 1 byte each)
    q_values_np = q_values.numpy().astype("int8")
    buffer.write(q_values_np.tobytes())

    return buffer.getvalue()


def deserialize_topk_int8_tensor(
    data: bytes,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Deserialize bytes back to a decompressed tensor (Top-K + INT8).

    Args:
        data: Serialized bytes from serialize_topk_int8_tensor
        device: Target device for output tensor

    Returns:
        Decompressed tensor
    """
    import struct
    import numpy as np

    buffer = io.BytesIO(data)

    # Read k
    k = struct.unpack("I", buffer.read(4))[0]

    # Read scale
    scale = struct.unpack("f", buffer.read(4))[0]

    # Read metadata length
    metadata_len = struct.unpack("I", buffer.read(4))[0]

    # Read metadata
    metadata_bytes = buffer.read(metadata_len * 8)  # int64 = 8 bytes
    metadata_np = np.frombuffer(metadata_bytes, dtype=np.int64)
    metadata = torch.from_numpy(metadata_np.copy())

    # Read indices
    indices_bytes = buffer.read(k * 8)  # int64 = 8 bytes
    indices_np = np.frombuffer(indices_bytes, dtype=np.int64)
    indices = torch.from_numpy(indices_np.copy())

    # Read quantized values
    q_values_bytes = buffer.read(k)  # int8 = 1 byte each
    q_values_np = np.frombuffer(q_values_bytes, dtype=np.int8)
    q_values = torch.from_numpy(q_values_np.copy())

    # Decompress
    return topk_int8_decompress_tensor(indices, q_values, scale, metadata, device)


def serialize_tensor_with_topk_int8(
    tensor: torch.Tensor,
    k: int | float,
    residual: Optional[torch.Tensor] = None,
) -> Tuple[bytes, Optional[torch.Tensor]]:
    """Serialize a tensor with combined Top-K + INT8 compression.

    Convenience function that compresses and serializes in one call.

    Args:
        tensor: Tensor to serialize
        k: Number of elements to keep (or fraction if < 1.0)
        residual: Previous residual for error feedback

    Returns:
        Tuple of (serialized_bytes, new_residual)
    """
    indices, q_values, scale, metadata, new_residual = topk_int8_compress_tensor(
        tensor, k, residual
    )
    data = serialize_topk_int8_tensor(indices, q_values, scale, metadata)
    return data, new_residual


def get_topk_int8_compression_ratio(
    original_dtype: torch.dtype,
    num_elements: int,
    k: int | float,
) -> float:
    """Calculate the compression ratio for combined Top-K + INT8 compression.

    Args:
        original_dtype: Original tensor dtype
        num_elements: Number of elements in tensor
        k: Number of elements to keep (or fraction if < 1.0)

    Returns:
        Compression ratio (original_size / compressed_size)
    """
    dtype_bytes = {
        torch.float32: 4,
        torch.float16: 2,
        torch.bfloat16: 2,
        torch.float64: 8,
    }

    # Compute effective k
    if isinstance(k, float) and k <= 1.0:
        k_int = max(1, int(k * num_elements))
    else:
        k_int = min(int(k), num_elements)

    original_bytes = dtype_bytes.get(original_dtype, 4) * num_elements

    # Compressed size:
    # - 4 bytes: k
    # - 4 bytes: scale
    # - 4 bytes: metadata length
    # - metadata_len * 8 bytes: metadata (int64)
    # - k * 8 bytes: indices (int64)
    # - k * 1 bytes: values (int8) <-- This is the key difference from regular Top-K
    metadata_len = 3 + 3  # Approximate for 3D tensor
    compressed_bytes = 12 + metadata_len * 8 + k_int * 8 + k_int * 1

    return original_bytes / compressed_bytes
