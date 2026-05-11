"""Async distributed training components for overlapped computation.

This module provides async versions of the distributed training components
that enable overlapping backbone computation with edge connector computation.
"""

import socket
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn

from .tcp_communication import (
    TCPConfig,
    _serialize_tensor,
    _deserialize_tensor,
    _serialize_tensor_quantized,
    _deserialize_tensor_quantized,
)
from .distributed_training import (
    MessageType,
    TrainingMetrics,
    _send_message,
    _recv_message,
)
from .quantization import QuantizationConfig


class AsyncTrainingEdgeClient:
    """
    Async version of TrainingEdgeClient that supports non-blocking sends.

    Key differences from TrainingEdgeClient:
    - send_forward_async() returns immediately with a Future
    - get_forward_result() blocks only when result is needed
    - Maintains thread pool for background communication
    """

    def __init__(
        self,
        config: TCPConfig,
        source_layer: int,
        target_layer: int,
        max_workers: int = 2,
    ):
        self.config = config
        self.source_layer = source_layer
        self.target_layer = target_layer

        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._socket: Optional[socket.socket] = None
        self._socket_lock = threading.Lock()
        self._connected = False

        self._pending_forward: Optional[Future] = None

    def connect(self) -> None:
        """Connect to edge server."""
        if self._connected:
            return

        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if self.config.tcp_nodelay:
            self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._socket.settimeout(self.config.timeout)
        self._socket.connect((self.config.host, self.config.port))
        self._connected = True

    def disconnect(self) -> None:
        """Disconnect from edge server."""
        if self._pending_forward is not None:
            try:
                self._pending_forward.result(timeout=5.0)
            except Exception:
                pass
            self._pending_forward = None

        if self._socket:
            try:
                self._socket.close()
            except Exception:
                pass
            self._socket = None
        self._connected = False

    def shutdown(self) -> None:
        """Gracefully shutdown async client."""
        self.disconnect()
        self._executor.shutdown(wait=True)

    def send_forward_async(self, activations: torch.Tensor) -> Future:
        """
        Send activations to edge server asynchronously.

        Returns immediately with a Future containing (output, step_counter).
        """
        if not self._connected:
            self.connect()

        activations_copy = activations.detach().clone()
        self._pending_forward = self._executor.submit(
            self._send_forward_sync, activations_copy
        )
        return self._pending_forward

    def get_forward_result(
        self, timeout: Optional[float] = None
    ) -> Tuple[torch.Tensor, int]:
        """
        Get the result of the async forward pass.

        Blocks until the result is ready or timeout is reached.
        """
        if self._pending_forward is None:
            raise RuntimeError("No pending forward request")

        timeout = timeout or self.config.timeout
        result = self._pending_forward.result(timeout=timeout)
        self._pending_forward = None
        return result

    def has_pending_forward(self) -> bool:
        """Check if there's a pending forward request."""
        return self._pending_forward is not None

    def _send_forward_sync(
        self, activations: torch.Tensor
    ) -> Tuple[torch.Tensor, int]:
        """Internal synchronous send (runs in thread pool)."""
        with self._socket_lock:
            if self.config.added_latency_ms > 0:
                time.sleep(self.config.added_latency_ms / 2000.0)

            tensor_data = _serialize_tensor_quantized(activations)
            _send_message(self._socket, MessageType.FORWARD_ACTIVATIONS, tensor_data)

            msg_type, response_data = _recv_message(
                self._socket, self.config.buffer_size
            )

            if self.config.added_latency_ms > 0:
                time.sleep(self.config.added_latency_ms / 2000.0)

            if msg_type == MessageType.ERROR:
                error_msg = response_data.decode() if response_data else "Unknown error"
                raise RuntimeError(f"Edge server error: {error_msg}")

            if msg_type != MessageType.FORWARD_OUTPUT:
                raise RuntimeError(f"Unexpected message type: {msg_type}")

            import pickle
            output_data, step_counter = pickle.loads(response_data)
            output = _deserialize_tensor_quantized(output_data, device=None)

            return output, step_counter

    def send_backward(
        self, grad_output: torch.Tensor, step_counter: int
    ) -> torch.Tensor:
        """Send backward pass (synchronous - backward is inherently sequential)."""
        if not self._connected:
            raise RuntimeError("Not connected to edge server")

        with self._socket_lock:
            if self.config.added_latency_ms > 0:
                time.sleep(self.config.added_latency_ms / 2000.0)

            import pickle
            grad_data = _serialize_tensor_quantized(grad_output)
            request_data = pickle.dumps((grad_data, step_counter))
            _send_message(self._socket, MessageType.BACKWARD_GRAD_OUTPUT, request_data)

            msg_type, response_data = _recv_message(
                self._socket, self.config.buffer_size
            )

            if self.config.added_latency_ms > 0:
                time.sleep(self.config.added_latency_ms / 2000.0)

            if msg_type == MessageType.ERROR:
                error_msg = response_data.decode() if response_data else "Unknown error"
                raise RuntimeError(f"Edge server error: {error_msg}")

            if msg_type != MessageType.BACKWARD_GRAD_INPUT:
                raise RuntimeError(f"Unexpected message type: {msg_type}")

            grad_input = _deserialize_tensor_quantized(response_data, device=None)
            return grad_input

    def send_optimizer_step(self) -> None:
        """Trigger optimizer step on edge server."""
        if not self._connected:
            raise RuntimeError("Not connected to edge server")

        with self._socket_lock:
            _send_message(self._socket, MessageType.OPTIMIZER_STEP)
            msg_type, _ = _recv_message(self._socket, self.config.buffer_size)

            if msg_type == MessageType.ERROR:
                raise RuntimeError("Optimizer step failed on edge server")

    def reset_cache(self) -> None:
        """Reset forward cache on edge server."""
        if not self._connected:
            raise RuntimeError("Not connected to edge server")

        with self._socket_lock:
            _send_message(self._socket, MessageType.RESET_CACHE)
            _recv_message(self._socket, self.config.buffer_size)

    def send_forward(self, activations: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Synchronous forward for compatibility."""
        future = self.send_forward_async(activations)
        return self.get_forward_result()


class AsyncDistributedConnector(nn.Module):
    """
    Async version of DistributedConnector with two-phase operation.

    Provides:
    1. start_forward() - initiates async send, returns immediately
    2. finish_forward() - blocks until result ready, returns output
    """

    def __init__(self, tcp_client: AsyncTrainingEdgeClient, source_layer: int):
        super().__init__()
        self.tcp_client = tcp_client
        self.source_layer = source_layer
        self._step_counter: Optional[int] = None
        self._cached_output: Optional[torch.Tensor] = None

    def start_forward(self, activations: torch.Tensor) -> None:
        """Start async forward pass. Returns immediately."""
        self.tcp_client.send_forward_async(activations)

    def finish_forward(self, timeout: Optional[float] = None) -> torch.Tensor:
        """Wait for and return forward pass result."""
        if not self.tcp_client.has_pending_forward():
            raise RuntimeError("Must call start_forward() first")

        output, self._step_counter = self.tcp_client.get_forward_result(timeout)
        self._cached_output = output
        return output

    def forward(self, activations: torch.Tensor) -> torch.Tensor:
        """Synchronous forward (for compatibility)."""
        self.start_forward(activations)
        return self.finish_forward()

    def get_step_counter(self) -> int:
        """Get step counter from last forward pass."""
        if self._step_counter is None:
            raise RuntimeError("No forward pass completed yet")
        return self._step_counter


class AsyncDistributedConnectorFunction(torch.autograd.Function):
    """Autograd function for async distributed connector."""

    @staticmethod
    def forward(
        ctx,
        activations: torch.Tensor,
        tcp_client: AsyncTrainingEdgeClient,
        precomputed_output: torch.Tensor,
        step_counter: int,
    ) -> torch.Tensor:
        ctx.tcp_client = tcp_client
        ctx.step_counter = step_counter
        ctx.device = activations.device
        ctx.dtype = activations.dtype
        ctx.save_for_backward(activations)
        return precomputed_output.clone()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        grad_input = ctx.tcp_client.send_backward(grad_output, ctx.step_counter)
        # Move grad_input to same device/dtype as original activations
        grad_input = grad_input.to(device=ctx.device, dtype=ctx.dtype)
        return grad_input, None, None, None


class AsyncEdgeModeBackboneClient:
    """
    Async client for edge mode communication with backbone server.

    In edge mode, this client:
    1. Sends embeddings to backbone server asynchronously
    2. Handles incremental SKIP_ACTIVATION messages during forward pass
    3. Applies connectors and sends back SKIP_CONNECTOR_OUTPUT
    4. Receives final hidden states when forward is complete
    5. Allows edge to prepare next batch while backbone computes

    Key difference from server mode:
    - Server mode: multiple connectors, each with own TCP connection
    - Edge mode: single TCP connection for all backbone communication

    Quantization:
    - When enabled, activations and gradients are quantized to INT8 for transfer
    - This reduces bandwidth by ~50% for bf16/fp16 tensors
    """

    def __init__(
        self,
        config: TCPConfig,
        connectors: Optional[Dict[int, nn.Module]] = None,
        device: str = "cpu",
        max_workers: int = 2,
        quantization_config: Optional[QuantizationConfig] = None,
    ):
        self.config = config
        self.connectors = connectors or {}
        self.device = device
        self._executor = ThreadPoolExecutor(max_workers=max_workers)
        self._socket: Optional[socket.socket] = None
        self._socket_lock = threading.Lock()
        self._connected = False
        self._step_counter = 0
        self._pending_forward: Optional[Future] = None
        # Cache for connector inputs (for gradient flow)
        self._connector_inputs: Dict[int, torch.Tensor] = {}
        # Cache for connector outputs (for gradient flow during backward)
        self._connector_outputs: Dict[int, torch.Tensor] = {}
        # Quantization configuration
        self._quant_config = quantization_config or QuantizationConfig()
        self._quantize_activations = (
            self._quant_config.enabled and self._quant_config.quantize_activations
        )
        self._quantize_gradients = (
            self._quant_config.enabled and self._quant_config.quantize_gradients
        )

    def connect(self) -> None:
        """Connect to backbone server."""
        import sys
        if self._connected:
            return

        print(f"[AsyncEdgeModeBackboneClient] Creating socket...")
        sys.stdout.flush()
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if self.config.tcp_nodelay:
            self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._socket.settimeout(self.config.timeout)
        print(f"[AsyncEdgeModeBackboneClient] Connecting to {self.config.host}:{self.config.port}...")
        sys.stdout.flush()
        self._socket.connect((self.config.host, self.config.port))
        self._connected = True
        # Get local and remote socket info
        local_addr = self._socket.getsockname()
        remote_addr = self._socket.getpeername()
        print(f"[AsyncEdgeModeBackboneClient] Connected successfully, socket={self._socket.fileno()}")
        print(f"[AsyncEdgeModeBackboneClient] Local: {local_addr}, Remote: {remote_addr}")
        sys.stdout.flush()

    def disconnect(self) -> None:
        """Disconnect from backbone server."""
        if self._pending_forward is not None:
            try:
                self._pending_forward.result(timeout=5.0)
            except Exception:
                pass
            self._pending_forward = None

        if self._socket:
            try:
                self._socket.close()
            except Exception:
                pass
            self._socket = None
        self._connected = False

    def shutdown(self) -> None:
        """Gracefully shutdown async client."""
        self.disconnect()
        self._executor.shutdown(wait=True)

    def reset_cache(self) -> None:
        """Reset forward cache on backbone server.

        Call this before validation to clear accumulated computation graphs
        that would otherwise cause OOM during validation (no backward pass).
        """
        import sys
        if not self._connected:
            raise RuntimeError("Not connected to backbone server")

        with self._socket_lock:
            print("[AsyncEdgeModeBackboneClient] Sending RESET_CACHE to server...")
            sys.stdout.flush()
            _send_message(self._socket, MessageType.RESET_CACHE)
            msg_type, _ = _recv_message(self._socket, self.config.buffer_size)
            if msg_type != MessageType.RESET_CACHE:
                raise RuntimeError(f"Expected RESET_CACHE response, got {msg_type}")
            print("[AsyncEdgeModeBackboneClient] Server cache reset")
            sys.stdout.flush()

        # Also clear local caches
        self._connector_inputs.clear()
        self._connector_outputs.clear()
        self._step_counter = 0

    def set_validation_mode(self, enabled: bool) -> None:
        """Set validation mode on backbone server.

        When validation mode is enabled, the backbone server skips building
        computation graphs (no requires_grad=True on connector outputs).
        This prevents OOM during validation where no backward pass is called.

        Args:
            enabled: True to enable validation mode, False to disable
        """
        import struct
        import sys

        if not self._connected:
            raise RuntimeError("Not connected to backbone server")

        with self._socket_lock:
            mode_byte = struct.pack("B", 1 if enabled else 0)
            print(f"[AsyncEdgeModeBackboneClient] Setting validation mode to {enabled}...")
            sys.stdout.flush()
            _send_message(self._socket, MessageType.SET_VALIDATION_MODE, mode_byte)
            msg_type, _ = _recv_message(self._socket, self.config.buffer_size)
            if msg_type != MessageType.VALIDATION_MODE_ACK:
                raise RuntimeError(f"Expected VALIDATION_MODE_ACK, got {msg_type}")
            print(f"[AsyncEdgeModeBackboneClient] Validation mode set to {enabled}")
            sys.stdout.flush()

    def send_embeddings_async(
        self,
        embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Future:
        """
        Send embeddings to backbone server asynchronously.

        Returns immediately with a Future containing:
        (hidden_states, skip_activations_dict, step_counter)
        """
        import sys
        if not self._connected:
            self.connect()

        # Verify socket is still valid
        try:
            fd = self._socket.fileno()
            print(f"[AsyncEdgeModeBackboneClient] send_embeddings_async: socket fd={fd}")
            sys.stdout.flush()
        except Exception as e:
            print(f"[AsyncEdgeModeBackboneClient] Socket error in send_embeddings_async: {e}")
            sys.stdout.flush()
            raise

        embeddings_copy = embeddings.detach().clone()
        attention_mask_copy = attention_mask.detach().clone()
        step_counter = self._step_counter
        self._step_counter += 1
        print(f"[AsyncEdgeModeBackboneClient] Submitting async forward for step {step_counter}")
        sys.stdout.flush()

        self._pending_forward = self._executor.submit(
            self._send_embeddings_sync,
            embeddings_copy,
            attention_mask_copy,
            step_counter,
        )
        return self._pending_forward

    def get_backbone_result(
        self, timeout: Optional[float] = None
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], int]:
        """
        Get the result of the async backbone forward pass.

        Returns:
            hidden_states: Final hidden states from backbone (after norm)
            skip_activations: Dict mapping source_layer -> skip activations
            step_counter: Step counter for this forward pass
        """
        if self._pending_forward is None:
            raise RuntimeError("No pending forward request")

        timeout = timeout or self.config.timeout
        result = self._pending_forward.result(timeout=timeout)
        self._pending_forward = None
        return result

    def has_pending_forward(self) -> bool:
        """Check if there's a pending forward request."""
        return self._pending_forward is not None

    def _send_embeddings_sync(
        self,
        embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
        step_counter: int,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], int]:
        """Internal synchronous send (runs in thread pool).

        This method now handles incremental connector communication:
        1. Send embeddings to backbone
        2. For each source layer, backbone sends SKIP_ACTIVATION
        3. We apply connector and send back SKIP_CONNECTOR_OUTPUT
        4. Backbone sends final BACKBONE_HIDDEN_STATES when done
        """
        import pickle
        import sys

        print(f"[AsyncEdgeModeBackboneClient] _send_embeddings_sync called for step {step_counter}")
        sys.stdout.flush()

        # Clear caches for this forward pass
        self._connector_inputs.clear()
        self._connector_outputs.clear()

        with self._socket_lock:
            if self.config.added_latency_ms > 0:
                time.sleep(self.config.added_latency_ms / 2000.0)

            # Check socket is still valid
            try:
                fd = self._socket.fileno()
                print(f"[AsyncEdgeModeBackboneClient] Socket fd={fd} before send")
                sys.stdout.flush()
            except Exception as e:
                print(f"[AsyncEdgeModeBackboneClient] Socket error: {e}")
                sys.stdout.flush()
                raise

            # Serialize and send embeddings (with optional INT8 quantization)
            print(f"[AsyncEdgeModeBackboneClient] Serializing embeddings shape={embeddings.shape}, quantize={self._quantize_activations}")
            sys.stdout.flush()
            backbone_data = pickle.dumps((
                _serialize_tensor_quantized(embeddings, quantize=self._quantize_activations),
                _serialize_tensor_quantized(attention_mask),  # Attention mask is int64, don't quantize
                step_counter,
            ))
            print(f"[AsyncEdgeModeBackboneClient] Sending EDGE_EMBEDDINGS message ({len(backbone_data)} bytes)...")
            sys.stdout.flush()
            _send_message(self._socket, MessageType.EDGE_EMBEDDINGS, backbone_data)
            print(f"[AsyncEdgeModeBackboneClient] Message sent, waiting for response...")
            sys.stdout.flush()

            # Handle incremental connector communication until we get final hidden states
            while True:
                msg_type, response_data = _recv_message(
                    self._socket, self.config.buffer_size
                )

                if msg_type == MessageType.ERROR:
                    error_msg = response_data.decode() if response_data else "Unknown error"
                    raise RuntimeError(f"Backbone server error: {error_msg}")

                if msg_type == MessageType.SKIP_ACTIVATION:
                    # Backbone is requesting connector output for a source layer
                    layer_idx, activation_data = pickle.loads(response_data)
                    activation = _deserialize_tensor_quantized(activation_data, device=torch.device(self.device))

                    print(f"[AsyncEdgeModeBackboneClient] Received SKIP_ACTIVATION for layer {layer_idx}")
                    sys.stdout.flush()

                    # Cache the input for gradient computation later
                    self._connector_inputs[layer_idx] = activation.detach().clone()

                    # Apply connector (this runs WITH gradients for training)
                    if layer_idx in self.connectors:
                        connector = self.connectors[layer_idx]
                        # Get connector dtype
                        connector_dtype = next(connector.parameters()).dtype
                        activation = activation.to(dtype=connector_dtype)
                        # Forward through connector
                        connector_output = connector(activation)
                        # Cache output for gradient flow
                        self._connector_outputs[layer_idx] = connector_output.detach().clone()
                    else:
                        # No connector for this layer, return zeros
                        connector_output = torch.zeros_like(activation)
                        print(f"[AsyncEdgeModeBackboneClient] WARNING: No connector for layer {layer_idx}")
                        sys.stdout.flush()

                    # Send connector output back to backbone (with optional INT8 quantization)
                    output_data = pickle.dumps((
                        layer_idx,
                        _serialize_tensor_quantized(connector_output.detach(), quantize=self._quantize_activations),
                    ))
                    _send_message(self._socket, MessageType.SKIP_CONNECTOR_OUTPUT, output_data)
                    print(f"[AsyncEdgeModeBackboneClient] Sent SKIP_CONNECTOR_OUTPUT for layer {layer_idx}")
                    sys.stdout.flush()

                elif msg_type == MessageType.BACKBONE_HIDDEN_STATES:
                    # Forward pass complete
                    if self.config.added_latency_ms > 0:
                        time.sleep(self.config.added_latency_ms / 2000.0)

                    hidden_states_data, skip_activations_data, recv_step = pickle.loads(response_data)
                    hidden_states = _deserialize_tensor_quantized(hidden_states_data, device=torch.device(self.device))

                    # skip_activations_data should be empty now (processed incrementally)
                    # But for backwards compatibility, still deserialize if present
                    skip_activations = {}
                    for layer_idx, skip_data in skip_activations_data.items():
                        skip_activations[layer_idx] = _deserialize_tensor_quantized(skip_data, device=torch.device(self.device))

                    print(f"[AsyncEdgeModeBackboneClient] Received final BACKBONE_HIDDEN_STATES")
                    sys.stdout.flush()

                    return hidden_states, skip_activations, recv_step

                else:
                    raise RuntimeError(f"Unexpected message type during forward: {msg_type}")

    def send_embeddings(
        self,
        embeddings: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[int, torch.Tensor], int]:
        """Synchronous send for compatibility."""
        future = self.send_embeddings_async(embeddings, attention_mask)
        return self.get_backbone_result()

    def send_backward(
        self,
        grad_hidden: torch.Tensor,
        step_counter: int,
    ) -> None:
        """
        Send backward pass request to backbone and apply connector gradients.

        SPLIT LEARNING BACKWARD:
        1. Send ∂L/∂hidden_states to backbone
        2. Backbone computes ∂L/∂(connector_output) for each connector
        3. Receive connector gradients from backbone
        4. Re-run connectors with gradient tracking and apply gradients

        Args:
            grad_hidden: Gradient w.r.t. final hidden states from backbone
            step_counter: Step counter from forward pass
        """
        import pickle
        import sys

        print(f"[AsyncEdgeModeBackboneClient] send_backward: step={step_counter}")
        sys.stdout.flush()

        with self._socket_lock:
            # Send backward request to backbone (with optional INT8 quantization for gradients)
            backward_data = pickle.dumps((
                _serialize_tensor_quantized(grad_hidden.detach(), quantize=self._quantize_gradients),
                step_counter,
            ))
            _send_message(self._socket, MessageType.BACKWARD_REQUEST, backward_data)

            # Receive connector gradients from backbone
            msg_type, response_data = _recv_message(
                self._socket, self.config.buffer_size
            )

            if msg_type == MessageType.ERROR:
                error_msg = response_data.decode() if response_data else "Unknown error"
                raise RuntimeError(f"Backbone error during backward: {error_msg}")

            if msg_type != MessageType.CONNECTOR_GRADIENTS:
                raise RuntimeError(f"Expected CONNECTOR_GRADIENTS, got {msg_type}")

            connector_grads_data, recv_step = pickle.loads(response_data)
            connector_grads = {
                layer_idx: _deserialize_tensor_quantized(grad_data, device=torch.device(self.device))
                for layer_idx, grad_data in connector_grads_data.items()
            }

            print(f"[AsyncEdgeModeBackboneClient] Received gradients for {len(connector_grads)} connectors")
            sys.stdout.flush()

        # Apply gradients to connector parameters using chain rule
        # For each connector: ∂L/∂params = ∂L/∂(conn_out) @ ∂(conn_out)/∂params
        for layer_idx, grad_output in connector_grads.items():
            if layer_idx not in self.connectors:
                continue

            connector = self.connectors[layer_idx]
            input_activation = self._connector_inputs.get(layer_idx)

            if input_activation is None:
                print(f"[AsyncEdgeModeBackboneClient] WARNING: No cached input for layer {layer_idx}")
                sys.stdout.flush()
                continue

            # Get connector dtype
            connector_dtype = next(connector.parameters()).dtype
            input_activation = input_activation.to(dtype=connector_dtype)

            # Re-run forward with gradient tracking
            input_activation = input_activation.detach().requires_grad_(True)
            connector_output = connector(input_activation)

            # Backprop the gradient we received from backbone
            connector_output.backward(gradient=grad_output.to(dtype=connector_dtype))

            print(f"[AsyncEdgeModeBackboneClient] Applied gradient for layer {layer_idx}, "
                  f"grad norm={grad_output.norm().item():.6f}")
            sys.stdout.flush()

        # Clear caches
        self._connector_inputs.clear()
        self._connector_outputs.clear()

        print(f"[AsyncEdgeModeBackboneClient] Backward complete")
        sys.stdout.flush()
