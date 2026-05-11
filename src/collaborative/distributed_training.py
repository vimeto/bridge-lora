"""Distributed training support with TCP communication for gradient exchange.

This module extends the TCP communication layer to support training (backward pass).
It provides:
1. Message protocol for forward/backward passes
2. Training-aware edge server that handles gradient computation
3. Custom autograd function for seamless gradient flow through TCP

Architecture:
    Server Process (GPU 0): Runs frozen backbone, sends activations/receives outputs
    Edge Process (GPU 7): Runs trainable connectors, computes forward and backward

Communication Flow (per connector, per step):
    Forward:
        1. Server sends activations → Edge
        2. Edge computes connector(activations)
        3. Edge caches activations for backward
        4. Edge sends output → Server

    Backward:
        5. Server sends grad_output → Edge
        6. Edge computes gradients w.r.t. connector parameters
        7. Edge computes grad_input using autograd
        8. Edge sends grad_input → Server

    Optimizer step (after full batch):
        9. Server signals optimizer step
        10. Edge runs optimizer.step() and clears caches
"""

import io
import pickle
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum
from queue import Queue
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .tcp_communication import (
    TCPConfig,
    TransferMetrics,
    _serialize_tensor,
    _deserialize_tensor,
    _serialize_tensor_quantized,
    _deserialize_tensor_quantized,
    _send_data,
    _recv_data,
    _serialize_tensor_topk,
    _serialize_tensor_topk_int8,
)
from .quantization import QuantizationConfig, TopKConfig, ResidualAccumulator


class MessageType(IntEnum):
    """Message types for distributed training protocol."""

    # Forward pass (server mode)
    FORWARD_ACTIVATIONS = 1  # Server → Edge: input activations
    FORWARD_OUTPUT = 2  # Edge → Server: connector output

    # Backward pass (server mode)
    BACKWARD_GRAD_OUTPUT = 3  # Server → Edge: gradient w.r.t. output
    BACKWARD_GRAD_INPUT = 4  # Edge → Server: gradient w.r.t. input

    # Control messages
    OPTIMIZER_STEP = 5  # Server → Edge: run optimizer step
    OPTIMIZER_DONE = 6  # Edge → Server: optimizer step complete
    RESET_CACHE = 7  # Server → Edge: clear forward cache
    SHUTDOWN = 8  # Server → Edge: graceful shutdown

    # Edge mode messages (embedding/lm_head/loss on edge)
    # Forward: Edge sends embedded input_ids, receives hidden states after backbone
    EDGE_INPUT_IDS = 10  # Edge → Server: input_ids for backbone processing
    EDGE_LABELS = 11  # Edge → Server: labels (sent with input_ids)
    EDGE_EMBEDDINGS = 12  # Edge → Server: embedded tokens (edge computed embedding)
    BACKBONE_HIDDEN_STATES = 13  # Server → Edge: hidden states after backbone layers
    EDGE_LOSS = 14  # Edge → Server: computed loss value (for logging only)

    # Edge mode backward: Edge sends grad w.r.t. backbone output
    EDGE_GRAD_HIDDEN = 15  # Edge → Server: gradient w.r.t. backbone output
    BACKBONE_GRAD_EMBEDDINGS = 16  # Server → Edge: gradient w.r.t. embeddings

    # Incremental connector communication (during backbone forward)
    SKIP_ACTIVATION = 17  # Server → Edge: source layer activation for connector
    SKIP_CONNECTOR_OUTPUT = 18  # Edge → Server: connector output to inject at target

    # Split learning backward pass (backbone → edge connector gradients)
    CONNECTOR_GRADIENTS = 19  # Server → Edge: gradients w.r.t. connector outputs
    BACKWARD_REQUEST = 20  # Edge → Server: request backward pass with grad_output

    # Validation mode control (prevents computation graph buildup)
    SET_VALIDATION_MODE = 21  # Edge → Server: set validation mode (1=on, 0=off)
    VALIDATION_MODE_ACK = 22  # Server → Edge: acknowledge validation mode change

    # Error handling
    ERROR = 99  # Either direction: error occurred


@dataclass
class TrainingMetrics:
    """Metrics for a training communication round."""

    forward_send_ms: float = 0.0
    forward_recv_ms: float = 0.0
    forward_compute_ms: float = 0.0
    backward_send_ms: float = 0.0
    backward_recv_ms: float = 0.0
    backward_compute_ms: float = 0.0
    tensor_bytes_forward: int = 0
    tensor_bytes_backward: int = 0
    timestamp: float = field(default_factory=time.time)

    @property
    def total_network_ms(self) -> float:
        """Total network time for round trip."""
        return (
            self.forward_send_ms
            + self.forward_recv_ms
            + self.backward_send_ms
            + self.backward_recv_ms
        )

    @property
    def total_compute_ms(self) -> float:
        """Total compute time on edge."""
        return self.forward_compute_ms + self.backward_compute_ms


def _send_message(
    sock: socket.socket, msg_type: MessageType, data: Optional[bytes] = None
) -> None:
    """Send a typed message over socket.

    Message format:
        - 1 byte: message type
        - 8 bytes: data length (0 if no data)
        - N bytes: data (if any)
    """
    import sys
    data_len = len(data) if data else 0
    print(f"[_send_message] Sending message: type={msg_type}, data_len={data_len} bytes ({data_len/1024/1024:.2f} MB)")
    sys.stdout.flush()

    # Send message type
    sock.sendall(struct.pack("B", msg_type.value))
    print(f"[_send_message] Sent message type")
    sys.stdout.flush()

    if data is not None:
        # Send data with length prefix
        sock.sendall(struct.pack(">Q", len(data)))
        print(f"[_send_message] Sent length prefix, sending data...")
        sys.stdout.flush()
        sock.sendall(data)
        print(f"[_send_message] Sent all data ({data_len} bytes)")
        sys.stdout.flush()
    else:
        # Send zero length
        sock.sendall(struct.pack(">Q", 0))
        print(f"[_send_message] Sent zero length (no data)")
        sys.stdout.flush()


def _recv_message(
    sock: socket.socket, buffer_size: int = 65536
) -> Tuple[MessageType, Optional[bytes]]:
    """Receive a typed message from socket.

    Returns:
        Tuple of (message_type, data) where data may be None
    """
    import sys
    # Receive message type (1 byte)
    try:
        print(f"[_recv_message] About to recv(1) from socket fd={sock.fileno()}...")
        sys.stdout.flush()
        type_data = sock.recv(1)
        print(f"[_recv_message] recv(1) returned {len(type_data) if type_data else 0} bytes")
        sys.stdout.flush()
    except socket.timeout:
        print(f"[_recv_message] Socket timeout on recv(1)")
        sys.stdout.flush()
        raise  # Re-raise timeout for caller to handle
    except Exception as e:
        print(f"[_recv_message] Exception on recv(1): {e}")
        sys.stdout.flush()
        raise ConnectionError(f"Error receiving message type: {e}") from e
    if not type_data:
        print(f"[_recv_message] recv(1) returned empty - connection closed by peer")
        sys.stdout.flush()
        raise ConnectionError("Connection closed while receiving message type (recv returned empty)")
    msg_type = MessageType(struct.unpack("B", type_data)[0])
    print(f"[_recv_message] Parsed message type: {msg_type}")
    sys.stdout.flush()

    # Receive length (8 bytes)
    print(f"[_recv_message] Receiving length (8 bytes)...")
    sys.stdout.flush()
    length_data = b""
    while len(length_data) < 8:
        chunk = sock.recv(8 - len(length_data))
        if not chunk:
            raise ConnectionError("Connection closed while receiving length")
        length_data += chunk

    length = struct.unpack(">Q", length_data)[0]
    print(f"[_recv_message] Length: {length} bytes ({length/1024/1024:.2f} MB)")
    sys.stdout.flush()

    if length == 0:
        return msg_type, None

    # Receive data with progress reporting for large payloads
    data = b""
    last_progress = 0
    while len(data) < length:
        chunk = sock.recv(min(buffer_size, length - len(data)))
        if not chunk:
            raise ConnectionError("Connection closed while receiving data")
        data += chunk
        # Report progress for large payloads (every 10%)
        if length > 1024 * 1024:  # Only for payloads > 1MB
            progress = int(len(data) * 100 / length)
            if progress >= last_progress + 10:
                print(f"[_recv_message] Receiving data: {progress}% ({len(data)/1024/1024:.1f}/{length/1024/1024:.1f} MB)")
                sys.stdout.flush()
                last_progress = progress

    print(f"[_recv_message] Received complete message: type={msg_type}, {length} bytes")
    sys.stdout.flush()
    return msg_type, data


class TrainingEdgeServer:
    """
    TCP server for edge device that supports training (forward + backward).

    Unlike TCPEdgeServer which only handles inference, this server:
    1. Caches forward activations for backward pass
    2. Computes gradients during backward pass
    3. Accumulates gradients and runs optimizer on command

    The server maintains a persistent connection with the client for
    the duration of training to avoid connection overhead.
    """

    def __init__(
        self,
        connector: nn.Module,
        config: TCPConfig,
        device: str = "cuda:0",
        optimizer: Optional[torch.optim.Optimizer] = None,
    ):
        """
        Initialize the training edge server.

        Args:
            connector: The connector module to train
            config: TCP configuration
            device: Device to run computations on
            optimizer: Optimizer for connector parameters (created if None)
        """
        self.connector = connector
        self.config = config
        self.device = torch.device(device)
        self.connector = self.connector.to(self.device)

        # Ensure connector is in training mode
        self.connector.train()

        # Create optimizer if not provided
        if optimizer is None:
            self.optimizer = torch.optim.AdamW(
                self.connector.parameters(), lr=1e-4
            )
        else:
            self.optimizer = optimizer

        self._socket: Optional[socket.socket] = None
        self._conn: Optional[socket.socket] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Forward cache: stores activations for backward pass
        self._forward_cache: Dict[int, Tuple[torch.Tensor, torch.Tensor]] = {}
        self._step_counter = 0

        # Metrics tracking
        self._metrics: List[TrainingMetrics] = []
        self._current_metrics: Optional[TrainingMetrics] = None

    def start(self, blocking: bool = True) -> None:
        """
        Start the server.

        Args:
            blocking: If True, block until server is stopped.
                     If False, run in background thread.
        """
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if self.config.tcp_nodelay:
            self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._socket.settimeout(self.config.timeout)
        self._socket.bind((self.config.host, self.config.port))
        self._socket.listen(1)  # Only one client (the server process)

        self._running = True
        print(
            f"[TrainingEdgeServer] Listening on {self.config.host}:{self.config.port}"
        )

        if blocking:
            self._serve_loop()
        else:
            self._thread = threading.Thread(target=self._serve_loop, daemon=True)
            self._thread.start()

    def _serve_loop(self) -> None:
        """Main server loop - handles persistent connection."""
        # Hard cap for waiting for client connection (10 minutes)
        max_wait_seconds = 600.0
        start_time = time.time()

        try:
            # Retry accept() until connection or hard cap reached
            while self._running:
                try:
                    self._conn, addr = self._socket.accept()
                    if self.config.tcp_nodelay:
                        self._conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    print(f"[TrainingEdgeServer] Client connected from {addr}")
                    break  # Successfully connected
                except socket.timeout:
                    elapsed = time.time() - start_time
                    if elapsed > max_wait_seconds:
                        raise TimeoutError(
                            f"[TrainingEdgeServer] No client connected after "
                            f"{max_wait_seconds:.0f}s (hard cap reached)"
                        )
                    # Log progress and continue waiting
                    print(
                        f"[TrainingEdgeServer] Waiting for client connection... "
                        f"({elapsed:.0f}s / {max_wait_seconds:.0f}s)"
                    )
                    continue

            # Handle messages until shutdown
            while self._running:
                try:
                    self._handle_message()
                except socket.timeout:
                    continue
                except ConnectionError:
                    print("[TrainingEdgeServer] Client disconnected")
                    break

        except TimeoutError as e:
            print(str(e))
        except Exception as e:
            if self._running:
                print(f"[TrainingEdgeServer] Error: {e}")
        finally:
            if self._conn:
                self._conn.close()

    def _handle_message(self) -> None:
        """Handle a single message from the client."""
        msg_type, data = _recv_message(self._conn, self.config.buffer_size)

        if msg_type == MessageType.FORWARD_ACTIVATIONS:
            self._handle_forward(data)
        elif msg_type == MessageType.BACKWARD_GRAD_OUTPUT:
            self._handle_backward(data)
        elif msg_type == MessageType.OPTIMIZER_STEP:
            self._handle_optimizer_step()
        elif msg_type == MessageType.RESET_CACHE:
            self._handle_reset_cache()
        elif msg_type == MessageType.SHUTDOWN:
            self._running = False
            _send_message(self._conn, MessageType.SHUTDOWN)
        else:
            print(f"[TrainingEdgeServer] Unknown message type: {msg_type}")
            _send_message(self._conn, MessageType.ERROR, b"Unknown message type")

    def _handle_forward(self, data: bytes) -> None:
        """Handle forward pass request."""
        recv_time = time.perf_counter()

        # Deserialize activations
        activations = _deserialize_tensor_quantized(data, device=self.device)

        # Enable gradient tracking for backward pass
        activations = activations.detach().requires_grad_(True)

        # Run forward pass
        compute_start = time.perf_counter()
        output = self.connector(activations)
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        compute_time_ms = (time.perf_counter() - compute_start) * 1000

        # Cache for backward pass
        self._forward_cache[self._step_counter] = (activations, output)

        # Serialize output (detach to avoid sending computation graph)
        output_data = _serialize_tensor_quantized(output.detach())

        # Start new metrics record
        self._current_metrics = TrainingMetrics(
            forward_recv_ms=(time.perf_counter() - recv_time) * 1000 - compute_time_ms,
            forward_compute_ms=compute_time_ms,
            tensor_bytes_forward=len(data),
        )

        # Send output and step counter
        send_start = time.perf_counter()
        response_data = pickle.dumps((output_data, self._step_counter))
        _send_message(self._conn, MessageType.FORWARD_OUTPUT, response_data)
        self._current_metrics.forward_send_ms = (
            time.perf_counter() - send_start
        ) * 1000

    def _handle_backward(self, data: bytes) -> None:
        """Handle backward pass request."""
        recv_time = time.perf_counter()

        # Deserialize gradient and step counter
        grad_output_data, step_counter = pickle.loads(data)
        grad_output = _deserialize_tensor_quantized(grad_output_data, device=self.device)

        # Get cached forward tensors
        if step_counter not in self._forward_cache:
            _send_message(
                self._conn,
                MessageType.ERROR,
                f"No forward cache for step {step_counter}".encode(),
            )
            return

        activations, output = self._forward_cache[step_counter]

        # Compute backward pass
        compute_start = time.perf_counter()

        # Use backward() to accumulate gradients on connector parameters
        # and compute grad w.r.t. activations
        # retain_graph=False (default) to free memory after backward
        output.backward(gradient=grad_output, retain_graph=False)

        # Get the gradient w.r.t. input activations
        grad_input = activations.grad

        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        compute_time_ms = (time.perf_counter() - compute_start) * 1000

        # Serialize grad_input
        grad_input_data = _serialize_tensor_quantized(grad_input.detach())

        # Update metrics
        if self._current_metrics:
            self._current_metrics.backward_recv_ms = (
                (time.perf_counter() - recv_time) * 1000 - compute_time_ms
            )
            self._current_metrics.backward_compute_ms = compute_time_ms
            self._current_metrics.tensor_bytes_backward = len(grad_input_data)

        # Send grad_input back
        send_start = time.perf_counter()
        _send_message(self._conn, MessageType.BACKWARD_GRAD_INPUT, grad_input_data)

        if self._current_metrics:
            self._current_metrics.backward_send_ms = (
                time.perf_counter() - send_start
            ) * 1000
            self._metrics.append(self._current_metrics)
            self._current_metrics = None

        # Clear this step from cache
        del self._forward_cache[step_counter]
        self._step_counter += 1

    def _handle_optimizer_step(self) -> None:
        """Handle optimizer step request."""
        self.optimizer.step()
        self.optimizer.zero_grad()
        _send_message(self._conn, MessageType.OPTIMIZER_DONE)

    def _handle_reset_cache(self) -> None:
        """Handle cache reset request."""
        self._forward_cache.clear()
        self._step_counter = 0
        _send_message(self._conn, MessageType.RESET_CACHE)

    def stop(self) -> None:
        """Stop the server."""
        self._running = False
        if self._conn:
            try:
                _send_message(self._conn, MessageType.SHUTDOWN)
            except Exception:
                pass
            self._conn.close()
        if self._socket:
            self._socket.close()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def get_metrics(self) -> List[TrainingMetrics]:
        """Get accumulated metrics."""
        return self._metrics.copy()

    def reset_metrics(self) -> None:
        """Reset accumulated metrics."""
        self._metrics.clear()


class TrainingEdgeClient:
    """
    TCP client for server process to communicate with training edge server.

    Maintains a persistent connection for the duration of training.
    Handles forward and backward pass communication.
    """

    def __init__(
        self,
        config: TCPConfig,
        source_layer: int,
        target_layer: int,
    ):
        """
        Initialize the training edge client.

        Args:
            config: TCP configuration
            source_layer: The layer index this connector reads from
            target_layer: The layer index this connector writes to
        """
        self.config = config
        self.source_layer = source_layer
        self.target_layer = target_layer

        self._socket: Optional[socket.socket] = None
        self._connected = False
        self._metrics: List[TrainingMetrics] = []

    def connect(self) -> None:
        """Establish persistent connection to edge server."""
        if self._connected:
            return

        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if self.config.tcp_nodelay:
            self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._socket.settimeout(self.config.timeout)
        self._socket.connect((self.config.host, self.config.port))
        self._connected = True

    def disconnect(self) -> None:
        """Close connection to edge server."""
        if self._socket and self._connected:
            try:
                _send_message(self._socket, MessageType.SHUTDOWN)
                # Wait for acknowledgement
                _recv_message(self._socket, self.config.buffer_size)
            except Exception:
                pass
            self._socket.close()
            self._connected = False

    def send_forward(
        self, activations: torch.Tensor
    ) -> Tuple[torch.Tensor, int]:
        """
        Send activations for forward pass.

        Args:
            activations: Input activations tensor

        Returns:
            Tuple of (output tensor, step_counter for backward)
        """
        if not self._connected:
            self.connect()

        original_device = activations.device

        # Add simulated latency (before send)
        if self.config.added_latency_ms > 0:
            time.sleep(self.config.added_latency_ms / 2000.0)  # Half before

        # Serialize and send activations
        send_start = time.perf_counter()
        data = _serialize_tensor_quantized(activations.detach())
        _send_message(self._socket, MessageType.FORWARD_ACTIVATIONS, data)
        send_time_ms = (time.perf_counter() - send_start) * 1000

        # Receive output
        recv_start = time.perf_counter()
        msg_type, response_data = _recv_message(
            self._socket, self.config.buffer_size
        )

        if msg_type == MessageType.ERROR:
            raise RuntimeError(f"Edge server error: {response_data.decode()}")

        if msg_type != MessageType.FORWARD_OUTPUT:
            raise RuntimeError(f"Unexpected message type: {msg_type}")

        output_data, step_counter = pickle.loads(response_data)
        output = _deserialize_tensor_quantized(output_data, device=None)
        recv_time_ms = (time.perf_counter() - recv_start) * 1000

        # Add simulated latency (after receive)
        if self.config.added_latency_ms > 0:
            time.sleep(self.config.added_latency_ms / 2000.0)  # Half after

        # Move to original device
        output = output.to(original_device)

        return output, step_counter

    def send_backward(
        self, grad_output: torch.Tensor, step_counter: int
    ) -> torch.Tensor:
        """
        Send gradient for backward pass.

        Args:
            grad_output: Gradient w.r.t. connector output
            step_counter: Step counter from forward pass

        Returns:
            Gradient w.r.t. input activations
        """
        if not self._connected:
            raise RuntimeError("Not connected to edge server")

        original_device = grad_output.device

        # Add simulated latency (before send)
        if self.config.added_latency_ms > 0:
            time.sleep(self.config.added_latency_ms / 2000.0)  # Half before

        # Serialize and send gradient with step counter
        send_start = time.perf_counter()
        grad_data = _serialize_tensor_quantized(grad_output.detach())
        data = pickle.dumps((grad_data, step_counter))
        _send_message(self._socket, MessageType.BACKWARD_GRAD_OUTPUT, data)
        send_time_ms = (time.perf_counter() - send_start) * 1000

        # Receive grad_input
        recv_start = time.perf_counter()
        msg_type, response_data = _recv_message(
            self._socket, self.config.buffer_size
        )

        if msg_type == MessageType.ERROR:
            raise RuntimeError(f"Edge server error: {response_data.decode()}")

        if msg_type != MessageType.BACKWARD_GRAD_INPUT:
            raise RuntimeError(f"Unexpected message type: {msg_type}")

        grad_input = _deserialize_tensor_quantized(response_data, device=None)
        recv_time_ms = (time.perf_counter() - recv_start) * 1000

        # Add simulated latency (after receive)
        if self.config.added_latency_ms > 0:
            time.sleep(self.config.added_latency_ms / 2000.0)  # Half after

        # Move to original device
        grad_input = grad_input.to(original_device)

        return grad_input

    def send_optimizer_step(self) -> None:
        """Signal edge server to run optimizer step."""
        if not self._connected:
            raise RuntimeError("Not connected to edge server")

        _send_message(self._socket, MessageType.OPTIMIZER_STEP)
        msg_type, _ = _recv_message(self._socket, self.config.buffer_size)

        if msg_type != MessageType.OPTIMIZER_DONE:
            raise RuntimeError(f"Unexpected message type: {msg_type}")

    def reset_cache(self) -> None:
        """Signal edge server to reset forward cache."""
        if not self._connected:
            raise RuntimeError("Not connected to edge server")

        _send_message(self._socket, MessageType.RESET_CACHE)
        msg_type, _ = _recv_message(self._socket, self.config.buffer_size)

        if msg_type != MessageType.RESET_CACHE:
            raise RuntimeError(f"Unexpected message type: {msg_type}")

    def get_metrics(self) -> List[TrainingMetrics]:
        """Get accumulated metrics."""
        return self._metrics.copy()

    def reset_metrics(self) -> None:
        """Reset accumulated metrics."""
        self._metrics.clear()


class DistributedConnectorFunction(torch.autograd.Function):
    """
    Custom autograd function that routes forward/backward through TCP.

    This allows seamless integration with PyTorch's autograd system.
    When loss.backward() is called, gradients automatically flow
    through TCP to the edge server.

    Usage:
        output = DistributedConnectorFunction.apply(
            activations, tcp_client, source_layer
        )
        # Later...
        loss.backward()  # Gradients flow through TCP automatically
    """

    @staticmethod
    def forward(
        ctx,
        activations: torch.Tensor,
        tcp_client: TrainingEdgeClient,
        source_layer: int,
    ) -> torch.Tensor:
        """
        Forward pass: send activations to edge, receive output.

        Args:
            ctx: Autograd context for saving tensors
            activations: Input activations
            tcp_client: Client for TCP communication
            source_layer: Source layer index (for debugging)

        Returns:
            Connector output from edge server
        """
        # Send to edge server
        output, step_counter = tcp_client.send_forward(activations)

        # Save for backward
        ctx.tcp_client = tcp_client
        ctx.step_counter = step_counter
        ctx.source_layer = source_layer

        return output

    @staticmethod
    def backward(
        ctx, grad_output: torch.Tensor
    ) -> Tuple[torch.Tensor, None, None]:
        """
        Backward pass: send gradient to edge, receive grad_input.

        Args:
            ctx: Autograd context with saved tensors
            grad_output: Gradient w.r.t. output

        Returns:
            Tuple of (grad_input, None, None) - None for non-tensor args
        """
        # Send gradient to edge server
        grad_input = ctx.tcp_client.send_backward(grad_output, ctx.step_counter)

        # Return gradients for each input (None for non-tensor inputs)
        return grad_input, None, None


class DistributedConnector(nn.Module):
    """
    Module wrapper that makes a remote connector look like a local module.

    This wraps a TrainingEdgeClient and uses DistributedConnectorFunction
    to enable automatic gradient flow through TCP.

    Usage:
        client = TrainingEdgeClient(config, source_layer=0, target_layer=2)
        client.connect()
        connector = DistributedConnector(client, source_layer=0)

        # Use like a normal module
        output = connector(activations)
        loss.backward()  # Gradients flow through TCP
    """

    def __init__(
        self,
        tcp_client: TrainingEdgeClient,
        source_layer: int,
    ):
        """
        Initialize distributed connector.

        Args:
            tcp_client: Client for TCP communication (must be connected)
            source_layer: Source layer index
        """
        super().__init__()
        self.tcp_client = tcp_client
        self.source_layer = source_layer

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through remote connector."""
        return DistributedConnectorFunction.apply(
            x, self.tcp_client, self.source_layer
        )


class MultiConnectorTrainingServer:
    """
    Training server that handles multiple connectors on the edge device.

    Each connector is assigned a unique port. The server manages all
    connectors in a single process with a shared optimizer.
    """

    def __init__(
        self,
        connectors: Dict[int, nn.Module],  # source_layer -> connector
        base_port: int = 50000,
        host: str = "localhost",
        device: str = "cuda:0",
        optimizer_class: type = torch.optim.AdamW,
        optimizer_kwargs: Optional[Dict[str, Any]] = None,
    ):
        """
        Initialize multi-connector training server.

        Args:
            connectors: Dict mapping source layer index to connector module
            base_port: Base port number (each connector gets base_port + source_layer)
            host: Host address to bind to
            device: Device to run computations on
            optimizer_class: Optimizer class to use
            optimizer_kwargs: Kwargs for optimizer (default: lr=1e-4)
        """
        self.connectors = connectors
        self.base_port = base_port
        self.host = host
        self.device = device

        # Move all connectors to device
        for connector in self.connectors.values():
            connector.to(device)

        # Create shared optimizer for all connector parameters
        all_params = []
        for connector in self.connectors.values():
            all_params.extend(connector.parameters())

        if optimizer_kwargs is None:
            optimizer_kwargs = {"lr": 1e-4}

        self.optimizer = optimizer_class(all_params, **optimizer_kwargs)

        self._servers: Dict[int, TrainingEdgeServer] = {}
        self._running = False

    def start(self, blocking: bool = True) -> None:
        """Start all connector servers."""
        self._running = True

        for source_layer, connector in self.connectors.items():
            port = self.base_port + source_layer
            config = TCPConfig(host=self.host, port=port)
            server = TrainingEdgeServer(
                connector, config, self.device, self.optimizer
            )
            self._servers[source_layer] = server
            # Start each server in non-blocking mode
            server.start(blocking=False)
            print(
                f"[MultiTrainingServer] Started connector for layer {source_layer} "
                f"on port {port}"
            )

        if blocking:
            try:
                while self._running:
                    time.sleep(1.0)
            except KeyboardInterrupt:
                pass
            finally:
                self.stop()

    def stop(self) -> None:
        """Stop all servers."""
        self._running = False
        for server in self._servers.values():
            server.stop()
        print("[MultiTrainingServer] All servers stopped")

    def get_all_metrics(self) -> Dict[int, List[TrainingMetrics]]:
        """Get metrics from all servers."""
        return {
            source_layer: server.get_metrics()
            for source_layer, server in self._servers.items()
        }

    def save_checkpoint(self, path: str) -> None:
        """Save connector weights to checkpoint."""
        state_dict = {}
        for source_layer, connector in self.connectors.items():
            state_dict[source_layer] = connector.state_dict()
        torch.save(
            {
                "connectors": state_dict,
                "optimizer": self.optimizer.state_dict(),
            },
            path,
        )

    def load_checkpoint(self, path: str) -> None:
        """Load connector weights from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        for source_layer, state_dict in checkpoint["connectors"].items():
            if source_layer in self.connectors:
                self.connectors[source_layer].load_state_dict(state_dict)
        if "optimizer" in checkpoint:
            self.optimizer.load_state_dict(checkpoint["optimizer"])


# =============================================================================
# Edge Mode Classes
# =============================================================================
# These classes implement the "edge mode" where embedding, LM head, and loss
# computation run on the edge device instead of the server.
#
# Architecture (edge mode):
#   Edge Process: embedding → [send to server] → connectors → norm → lm_head → loss
#   Server Process: [receive embeddings] → backbone layers → [send hidden states]
#
# Communication Flow (edge mode, per step):
#   Forward:
#     1. Edge embeds input_ids
#     2. Edge sends embeddings → Server
#     3. Server runs backbone layers (applying skip connections from edge)
#     4. Server sends final hidden states → Edge
#     5. Edge applies norm, lm_head, computes loss
#
#   Backward:
#     6. Edge computes grad w.r.t. backbone output
#     7. Edge sends grad → Server
#     8. Server computes backbone backward (no grad accumulation, frozen)
#     9. Server sends grad w.r.t. embeddings → Edge
#     10. Edge accumulates grad on embedding (if trainable)
#
#   Optimizer step:
#     11. Server signals optimizer step
#     12. Edge runs optimizer.step() on connectors + embedding + lm_head
# =============================================================================


class EdgeModeBackboneServer:
    """
    Server-side handler for edge mode: runs only backbone transformer layers.

    In edge mode, this server:
    1. Receives embeddings from edge
    2. Runs backbone transformer layers (frozen)
    3. Handles skip connection requests from edge (connector forward/backward)
    4. Sends final hidden states back to edge
    5. Handles backward pass (gradient propagation through backbone)

    The server does NOT have embedding, LM head, or loss computation.
    """

    def __init__(
        self,
        backbone_layers: nn.ModuleList,
        norm: nn.Module,
        skip_mappings: List[Tuple[int, int]],
        config: TCPConfig,
        device: str = "cuda:0",
        quantization_config: Optional[QuantizationConfig] = None,
        topk_config: Optional[TopKConfig] = None,
    ):
        """
        Initialize edge mode backbone server.

        Args:
            backbone_layers: The transformer layers (frozen)
            norm: Final layer norm (frozen)
            skip_mappings: List of (source_layer, target_layer) tuples
            config: TCP configuration for main communication channel
            device: Device for backbone computations
            quantization_config: Optional INT8 quantization config for communication
            topk_config: Optional Top-K compression config for gradients
        """
        self.backbone_layers = backbone_layers
        self.norm = norm
        self.skip_mappings = skip_mappings
        self.config = config
        self.device = torch.device(device)

        # Quantization configuration
        self._quant_config = quantization_config or QuantizationConfig()
        self._quantize_activations = (
            self._quant_config.enabled and self._quant_config.quantize_activations
        )
        self._quantize_gradients = (
            self._quant_config.enabled and self._quant_config.quantize_gradients
        )

        # Top-K compression configuration
        self._topk_config = topk_config or TopKConfig()
        self._topk_enabled = self._topk_config.enabled
        self._topk_k = self._topk_config.k if self._topk_enabled else None
        # Residual accumulator for error feedback (one per connector layer)
        self._residual_accumulators: Dict[int, ResidualAccumulator] = {}
        if self._topk_enabled and self._topk_config.residual_accumulation:
            for src, _ in skip_mappings:
                self._residual_accumulators[src] = ResidualAccumulator()

        # Move to device and freeze
        for layer in self.backbone_layers:
            layer.to(self.device)
            layer.eval()
            for param in layer.parameters():
                param.requires_grad = False
        self.norm.to(self.device)
        self.norm.eval()
        for param in self.norm.parameters():
            param.requires_grad = False

        # Build skip layer lookup
        self.skip_layers = sorted({src for src, _ in skip_mappings})
        self.skip_targets: Dict[int, List[int]] = {}
        for source_idx, target_idx in skip_mappings:
            self.skip_targets.setdefault(target_idx, []).append(source_idx)

        self._socket: Optional[socket.socket] = None
        self._conn: Optional[socket.socket] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Forward cache for backward pass
        self._forward_cache: Dict[str, torch.Tensor] = {}
        self._step_counter = 0
        # Validation mode - when True, skip computation graph building
        self._validation_mode = False

    def start(self, blocking: bool = True) -> None:
        """Start the backbone server."""
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if self.config.tcp_nodelay:
            self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._socket.settimeout(self.config.timeout)
        self._socket.bind((self.config.host, self.config.port))
        self._socket.listen(1)

        self._running = True
        print(
            f"[EdgeModeBackboneServer] Listening on {self.config.host}:{self.config.port}"
        )

        if blocking:
            self._serve_loop()
        else:
            self._thread = threading.Thread(target=self._serve_loop, daemon=True)
            self._thread.start()

    def _serve_loop(self) -> None:
        """Main server loop."""
        max_wait_seconds = 600.0
        start_time = time.time()

        try:
            while self._running:
                try:
                    self._conn, addr = self._socket.accept()
                    if self.config.tcp_nodelay:
                        self._conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    # Set timeout on accepted connection too
                    self._conn.settimeout(self.config.timeout)
                    print(f"[EdgeModeBackboneServer] Edge connected from {addr}, conn_fd={self._conn.fileno()}")
                    break
                except socket.timeout:
                    elapsed = time.time() - start_time
                    if elapsed > max_wait_seconds:
                        raise TimeoutError(
                            f"[EdgeModeBackboneServer] No edge connected after "
                            f"{max_wait_seconds:.0f}s"
                        )
                    print(
                        f"[EdgeModeBackboneServer] Waiting for edge... "
                        f"({elapsed:.0f}s / {max_wait_seconds:.0f}s)"
                    )
                    continue

            print("[EdgeModeBackboneServer] Waiting for messages from edge...")
            import sys
            sys.stdout.flush()  # Ensure output is visible
            while self._running:
                try:
                    print("[EdgeModeBackboneServer] Calling _handle_message()...")
                    sys.stdout.flush()
                    self._handle_message()
                    print("[EdgeModeBackboneServer] _handle_message() completed")
                    sys.stdout.flush()
                except socket.timeout:
                    print("[EdgeModeBackboneServer] Socket timeout, continuing...")
                    sys.stdout.flush()
                    continue
                except ConnectionError as e:
                    print(f"[EdgeModeBackboneServer] Edge disconnected: {e}")
                    import traceback
                    traceback.print_exc()
                    sys.stdout.flush()
                    break

        except TimeoutError as e:
            print(str(e))
        except Exception as e:
            if self._running:
                import traceback
                print(f"[EdgeModeBackboneServer] Error: {e}")
                traceback.print_exc()
        finally:
            if self._conn:
                self._conn.close()

    def _handle_message(self) -> None:
        """Handle a single message from edge."""
        print(f"[EdgeModeBackboneServer] Waiting to receive message...")
        msg_type, data = _recv_message(self._conn, self.config.buffer_size)
        data_len = len(data) if data else 0
        print(f"[EdgeModeBackboneServer] Received message type={msg_type}, data_len={data_len}")

        if msg_type == MessageType.EDGE_EMBEDDINGS:
            self._handle_forward(data)
        elif msg_type == MessageType.BACKWARD_REQUEST:
            self._handle_backward(data)
        elif msg_type == MessageType.EDGE_GRAD_HIDDEN:
            # Legacy - redirect to new handler
            self._handle_backward(data)
        elif msg_type == MessageType.FORWARD_ACTIVATIONS:
            # Skip connection forward request
            self._handle_skip_forward(data)
        elif msg_type == MessageType.BACKWARD_GRAD_OUTPUT:
            # Skip connection backward request
            self._handle_skip_backward(data)
        elif msg_type == MessageType.OPTIMIZER_STEP:
            # Just acknowledge - backbone has no trainable params
            _send_message(self._conn, MessageType.OPTIMIZER_DONE)
        elif msg_type == MessageType.RESET_CACHE:
            self._forward_cache.clear()
            self._step_counter = 0
            # Free GPU memory from accumulated computation graphs
            import gc
            import torch
            import sys as sys_module
            gc.collect()  # Force Python garbage collection first
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            print("[EdgeModeBackboneServer] Cache cleared and GPU memory freed")
            sys_module.stdout.flush()
            _send_message(self._conn, MessageType.RESET_CACHE)
        elif msg_type == MessageType.SET_VALIDATION_MODE:
            # Set validation mode - prevents computation graph buildup
            mode = struct.unpack("B", data)[0] if data else 0
            self._validation_mode = bool(mode)
            print(f"[EdgeModeBackboneServer] Validation mode set to: {self._validation_mode}")
            import sys as sys_module
            sys_module.stdout.flush()
            _send_message(self._conn, MessageType.VALIDATION_MODE_ACK)
        elif msg_type == MessageType.SHUTDOWN:
            self._running = False
            _send_message(self._conn, MessageType.SHUTDOWN)
        else:
            print(f"[EdgeModeBackboneServer] Unknown message type: {msg_type}")
            _send_message(self._conn, MessageType.ERROR, b"Unknown message type")

    def _handle_forward(self, data: bytes) -> None:
        """Handle forward pass with embeddings from edge.

        SPLIT LEARNING: This method builds a computation graph that tracks
        gradients w.r.t. connector outputs. During backward, we compute
        ∂L/∂(connector_output) for each connector and send those gradients
        back to edge.

        Flow:
            1. Receive embeddings from edge
            2. For each layer:
               - Run the layer
               - If source layer: send activation to edge, receive connector output
               - If target layer: inject connector outputs (WITH grad tracking)
            3. Apply norm
            4. Cache hidden_states and connector_outputs for backward
            5. Send final hidden states back to edge
        """
        import sys
        import time as time_module

        print(f"[EdgeModeBackboneServer] _handle_forward: deserializing data...")
        sys.stdout.flush()

        # Deserialize embeddings and attention mask (embeddings may be quantized)
        embeddings_data, attention_mask_data, step_counter = pickle.loads(data)
        embeddings = _deserialize_tensor_quantized(embeddings_data, device=self.device)
        # Attention mask now also uses quantized format (with COMPRESSION_NONE flag)
        attention_mask = _deserialize_tensor_quantized(attention_mask_data, device=self.device)

        print(f"[EdgeModeBackboneServer] _handle_forward: embeddings shape={embeddings.shape}, device={embeddings.device}")
        sys.stdout.flush()

        # Prepare causal mask
        from ..models.base import prepare_causal_mask
        batch_size, seq_len, _ = embeddings.shape
        causal_mask = prepare_causal_mask(
            attention_mask, batch_size, seq_len, seq_len
        )

        print(f"[EdgeModeBackboneServer] _handle_forward: running {len(self.backbone_layers)} layers...")
        sys.stdout.flush()
        start_time = time_module.perf_counter()

        # Cache connector outputs WITH requires_grad=True for backward pass
        # Key: source_layer, Value: tensor with gradient tracking
        connector_outputs_grad: Dict[int, torch.Tensor] = {}

        # Start with embeddings detached from edge's graph
        hidden_states = embeddings.detach()

        for layer_idx, layer in enumerate(self.backbone_layers):
            layer_start = time_module.perf_counter()

            # INJECT connector outputs at target layers BEFORE running the layer
            # This is where gradients will flow back through
            if layer_idx in self.skip_targets:
                for src_layer in self.skip_targets[layer_idx]:
                    if src_layer in connector_outputs_grad:
                        # Addition creates gradient path from h_final -> connector_output
                        hidden_states = hidden_states + connector_outputs_grad[src_layer]
                        print(f"[EdgeModeBackboneServer] Injected connector {src_layer}->{layer_idx} output")
                        sys.stdout.flush()

            # Run layer - backbone is frozen so no param grads accumulate
            # But the computation graph is maintained for connector gradients
            # Check if layer expects attention_mask (transformer blocks vs simple layers)
            import inspect
            sig = inspect.signature(layer.forward)
            params = sig.parameters

            if "attention_mask" in params:
                # Transformer block layer
                layer_output = layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=None,
                )
                # Handle tuple output (hidden_states, present_key_value)
                if isinstance(layer_output, tuple):
                    hidden_states = layer_output[0]
                else:
                    hidden_states = layer_output
            else:
                # Simple layer (e.g., nn.Linear for testing)
                hidden_states = layer(hidden_states)

            # At SOURCE layer: Send activation to edge, receive connector output
            if layer_idx in self.skip_layers:
                # Send this layer's output to edge for connector processing (with optional quantization)
                skip_data = pickle.dumps((
                    layer_idx,
                    _serialize_tensor_quantized(hidden_states.detach(), quantize=self._quantize_activations),
                ))
                _send_message(self._conn, MessageType.SKIP_ACTIVATION, skip_data)

                # Wait for connector output from edge
                msg_type, response = _recv_message(self._conn, self.config.buffer_size)
                if msg_type != MessageType.SKIP_CONNECTOR_OUTPUT:
                    raise RuntimeError(f"Expected SKIP_CONNECTOR_OUTPUT, got {msg_type}")

                recv_layer_idx, connector_out_data = pickle.loads(response)
                if recv_layer_idx != layer_idx:
                    raise RuntimeError(f"Layer mismatch: sent {layer_idx}, received {recv_layer_idx}")

                # Enable gradient tracking for connector output (only in training mode)
                # In validation mode, skip this to prevent computation graph buildup
                connector_output = _deserialize_tensor_quantized(connector_out_data, device=self.device)
                connector_output = connector_output.detach()
                if not self._validation_mode:
                    connector_output = connector_output.requires_grad_(True)
                connector_outputs_grad[layer_idx] = connector_output
                grad_status = "no grad (validation)" if self._validation_mode else "grad enabled"
                print(f"[EdgeModeBackboneServer] Received connector output for layer {layer_idx} ({grad_status})")
                sys.stdout.flush()

            layer_time = time_module.perf_counter() - layer_start
            if layer_idx % 6 == 0 or layer_idx == len(self.backbone_layers) - 1:
                print(f"[EdgeModeBackboneServer] Layer {layer_idx}/{len(self.backbone_layers)-1} done in {layer_time*1000:.1f}ms")
                sys.stdout.flush()

        # Apply final norm
        hidden_states = self.norm(hidden_states)

        total_time = time_module.perf_counter() - start_time
        print(f"[EdgeModeBackboneServer] _handle_forward: all layers done in {total_time:.2f}s")
        sys.stdout.flush()

        # Cache for backward pass - we need hidden_states and connector_outputs
        # hidden_states has grad_fn linking it to connector_outputs
        self._forward_cache[f"hidden_states_{step_counter}"] = hidden_states
        self._forward_cache[f"connector_outputs_{step_counter}"] = connector_outputs_grad

        # Send final hidden states back to edge (with optional quantization)
        response_data = pickle.dumps((
            _serialize_tensor_quantized(hidden_states.detach(), quantize=self._quantize_activations),
            {},  # Empty skip_activations - they were processed incrementally
            step_counter,
        ))
        _send_message(self._conn, MessageType.BACKBONE_HIDDEN_STATES, response_data)

    def _handle_backward(self, data: bytes) -> None:
        """Handle backward pass - compute gradients w.r.t. connector outputs.

        SPLIT LEARNING: This is the key backward pass that makes training work.
        1. Receive grad_output (∂L/∂h_final) from edge
        2. Backprop through backbone to get ∂L/∂(connector_output) for each connector
        3. Send these gradients back to edge
        4. Edge uses these to update connector parameters locally

        The backbone params don't accumulate gradients (they're frozen), but the
        computation graph lets us compute gradients w.r.t. the connector outputs
        that were injected during forward.
        """
        import sys

        # Deserialize grad_output and step_counter (gradients may be quantized)
        grad_output_data, step_counter = pickle.loads(data)
        grad_output = _deserialize_tensor_quantized(grad_output_data, device=self.device)

        print(f"[EdgeModeBackboneServer] _handle_backward: step={step_counter}, grad_output shape={grad_output.shape}")
        sys.stdout.flush()

        # Get cached tensors
        hidden_states = self._forward_cache.get(f"hidden_states_{step_counter}")
        connector_outputs = self._forward_cache.get(f"connector_outputs_{step_counter}")

        if hidden_states is None or connector_outputs is None:
            print(f"[EdgeModeBackboneServer] ERROR: No cache for step {step_counter}")
            _send_message(
                self._conn,
                MessageType.ERROR,
                f"No cache for step {step_counter}".encode(),
            )
            return

        print(f"[EdgeModeBackboneServer] Computing gradients for {len(connector_outputs)} connectors...")
        sys.stdout.flush()

        # Compute gradients w.r.t. connector outputs
        # hidden_states was computed from connector_outputs, so we can backprop
        connector_grads: Dict[int, torch.Tensor] = {}

        if len(connector_outputs) > 0:
            # Get list of connector output tensors that require grad
            grad_tensors = list(connector_outputs.values())

            # Compute gradients - autograd.grad computes ∂output/∂inputs
            # We want ∂hidden_states/∂connector_output for each connector
            try:
                grads = torch.autograd.grad(
                    outputs=hidden_states,
                    inputs=grad_tensors,
                    grad_outputs=grad_output,
                    retain_graph=False,  # Don't need graph after this
                    allow_unused=True,  # Some connectors might not affect output
                )

                # Map gradients back to layer indices
                for (layer_idx, _), grad in zip(connector_outputs.items(), grads):
                    if grad is not None:
                        connector_grads[layer_idx] = grad.detach()
                        print(f"[EdgeModeBackboneServer] Computed gradient for layer {layer_idx}: norm={grad.norm().item():.6f}")
                    else:
                        # Connector didn't affect output (shouldn't happen, but handle gracefully)
                        print(f"[EdgeModeBackboneServer] WARNING: No gradient for layer {layer_idx}")
                        connector_grads[layer_idx] = torch.zeros_like(connector_outputs[layer_idx])

            except RuntimeError as e:
                print(f"[EdgeModeBackboneServer] Gradient computation failed: {e}")
                # Fall back to zero gradients
                for layer_idx, tensor in connector_outputs.items():
                    connector_grads[layer_idx] = torch.zeros_like(tensor)
        else:
            print("[EdgeModeBackboneServer] No connector outputs to compute gradients for")

        sys.stdout.flush()

        # Clean up cache and free GPU memory
        del self._forward_cache[f"hidden_states_{step_counter}"]
        del self._forward_cache[f"connector_outputs_{step_counter}"]
        import gc
        gc.collect()  # Force Python garbage collection
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Send connector gradients back to edge (with optional Top-K, INT8, or combined compression)
        grads_data = {}
        for layer_idx, grad in connector_grads.items():
            if self._topk_enabled:
                # Get residual for this layer
                residual_accumulator = self._residual_accumulators.get(layer_idx)
                residual = residual_accumulator.get(grad.shape) if residual_accumulator else None

                if self._topk_config.combine_with_int8:
                    # Use combined Top-K + INT8 compression (maximum bandwidth reduction)
                    serialized, new_residual = _serialize_tensor_topk_int8(grad, self._topk_k, residual)
                    compression_str = f"Top-K+INT8 (k={self._topk_k})"
                else:
                    # Use Top-K compression only
                    serialized, new_residual = _serialize_tensor_topk(grad, self._topk_k, residual)
                    compression_str = f"Top-K (k={self._topk_k})"

                if residual_accumulator and new_residual is not None:
                    residual_accumulator.update(grad.shape, new_residual)
                grads_data[layer_idx] = serialized
                print(f"[EdgeModeBackboneServer] {compression_str} compressed gradient for layer {layer_idx}")
            else:
                # Fall back to INT8 quantization or no compression
                grads_data[layer_idx] = _serialize_tensor_quantized(grad, quantize=self._quantize_gradients)

        response = pickle.dumps((grads_data, step_counter))
        _send_message(self._conn, MessageType.CONNECTOR_GRADIENTS, response)

        if self._topk_enabled:
            compression_type = "Top-K+INT8" if self._topk_config.combine_with_int8 else "Top-K"
        else:
            compression_type = "INT8" if self._quantize_gradients else "none"
        print(f"[EdgeModeBackboneServer] Sent gradients for {len(connector_grads)} connectors (compression={compression_type})")
        sys.stdout.flush()

    def _handle_skip_forward(self, data: bytes) -> None:
        """Handle skip connection forward request from edge."""
        # This is called when edge needs to process a skip connection
        # Edge sends activations, we just acknowledge (actual skip is in main forward)
        _send_message(self._conn, MessageType.FORWARD_OUTPUT, data)

    def _handle_skip_backward(self, data: bytes) -> None:
        """Handle skip connection backward request from edge."""
        # Just propagate the gradient
        _send_message(self._conn, MessageType.BACKWARD_GRAD_INPUT, data)

    def stop(self) -> None:
        """Stop the server."""
        self._running = False
        if self._conn:
            try:
                _send_message(self._conn, MessageType.SHUTDOWN)
            except Exception:
                pass
            self._conn.close()
        if self._socket:
            self._socket.close()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)


class EdgeModeTrainingServer:
    """
    Edge server for edge mode: runs embedding, connectors, LM head, and loss.

    In edge mode, this server:
    1. Receives input_ids and labels from training script
    2. Computes embeddings
    3. Sends embeddings to backbone server
    4. Receives hidden states from backbone
    5. Applies skip connectors
    6. Computes final norm, LM head logits, and loss
    7. Runs backward pass and optimizer

    This is the "brain" of edge mode training - it orchestrates the entire
    forward/backward pass and owns all trainable parameters.
    """

    def __init__(
        self,
        embed_tokens: nn.Embedding,
        connectors: Dict[int, nn.Module],
        norm: nn.Module,
        lm_head: nn.Linear,
        skip_mappings: List[Tuple[int, int]],
        config: TCPConfig,
        device: str = "cuda:0",
        optimizer: Optional[torch.optim.Optimizer] = None,
        backbone_host: str = "localhost",
        backbone_port: int = 50000,
    ):
        """
        Initialize edge mode training server.

        Args:
            embed_tokens: Embedding layer (trainable or frozen)
            connectors: Dict mapping source layer index to connector module
            norm: Final layer norm
            lm_head: LM head for logits
            skip_mappings: List of (source_layer, target_layer) tuples
            config: TCP configuration for this server
            device: Device for computations
            optimizer: Optimizer for trainable parameters (created if None)
            backbone_host: Host of backbone server
            backbone_port: Port of backbone server
        """
        self.embed_tokens = embed_tokens.to(device)
        self.connectors = {k: v.to(device) for k, v in connectors.items()}
        self.norm = norm.to(device)
        self.lm_head = lm_head.to(device)
        self.skip_mappings = skip_mappings
        self.config = config
        self.device = torch.device(device)
        self.backbone_host = backbone_host
        self.backbone_port = backbone_port

        # Build skip layer lookup
        self.skip_layers = sorted({src for src, _ in skip_mappings})
        self.skip_targets: Dict[int, List[int]] = {}
        for source_idx, target_idx in skip_mappings:
            self.skip_targets.setdefault(target_idx, []).append(source_idx)

        # Set training mode for trainable components
        self.embed_tokens.train()
        for connector in self.connectors.values():
            connector.train()
        self.norm.train()
        self.lm_head.train()

        # Collect trainable parameters
        trainable_params = []
        for param in self.embed_tokens.parameters():
            if param.requires_grad:
                trainable_params.append(param)
        for connector in self.connectors.values():
            trainable_params.extend(p for p in connector.parameters() if p.requires_grad)
        for param in self.norm.parameters():
            if param.requires_grad:
                trainable_params.append(param)
        for param in self.lm_head.parameters():
            if param.requires_grad:
                trainable_params.append(param)

        # Create optimizer if not provided
        if optimizer is None and trainable_params:
            self.optimizer = torch.optim.AdamW(trainable_params, lr=1e-4)
        else:
            self.optimizer = optimizer

        self._socket: Optional[socket.socket] = None
        self._conn: Optional[socket.socket] = None
        self._backbone_socket: Optional[socket.socket] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Forward cache
        self._forward_cache: Dict[str, Any] = {}
        self._step_counter = 0

        # Metrics
        self._metrics: List[TrainingMetrics] = []

    def start(self, blocking: bool = True) -> None:
        """Start the edge training server."""
        # Connect to backbone server first
        self._connect_to_backbone()

        # Start listening for training requests
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        if self.config.tcp_nodelay:
            self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._socket.settimeout(self.config.timeout)
        self._socket.bind((self.config.host, self.config.port))
        self._socket.listen(1)

        self._running = True
        print(
            f"[EdgeModeTrainingServer] Listening on {self.config.host}:{self.config.port}"
        )

        if blocking:
            self._serve_loop()
        else:
            self._thread = threading.Thread(target=self._serve_loop, daemon=True)
            self._thread.start()

    def _connect_to_backbone(self) -> None:
        """Connect to backbone server."""
        self._backbone_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if self.config.tcp_nodelay:
            self._backbone_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._backbone_socket.settimeout(self.config.timeout)
        self._backbone_socket.connect((self.backbone_host, self.backbone_port))
        print(
            f"[EdgeModeTrainingServer] Connected to backbone at "
            f"{self.backbone_host}:{self.backbone_port}"
        )

    def _serve_loop(self) -> None:
        """Main server loop."""
        max_wait_seconds = 600.0
        start_time = time.time()

        try:
            while self._running:
                try:
                    self._conn, addr = self._socket.accept()
                    if self.config.tcp_nodelay:
                        self._conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    print(f"[EdgeModeTrainingServer] Training client connected from {addr}")
                    break
                except socket.timeout:
                    elapsed = time.time() - start_time
                    if elapsed > max_wait_seconds:
                        raise TimeoutError(
                            f"[EdgeModeTrainingServer] No client connected after "
                            f"{max_wait_seconds:.0f}s"
                        )
                    print(
                        f"[EdgeModeTrainingServer] Waiting for client... "
                        f"({elapsed:.0f}s / {max_wait_seconds:.0f}s)"
                    )
                    continue

            while self._running:
                try:
                    self._handle_message()
                except socket.timeout:
                    continue
                except ConnectionError:
                    print("[EdgeModeTrainingServer] Client disconnected")
                    break

        except TimeoutError as e:
            print(str(e))
        except Exception as e:
            if self._running:
                print(f"[EdgeModeTrainingServer] Error: {e}")
                import traceback
                traceback.print_exc()
        finally:
            if self._conn:
                self._conn.close()

    def _handle_message(self) -> None:
        """Handle a single message from training client."""
        msg_type, data = _recv_message(self._conn, self.config.buffer_size)

        if msg_type == MessageType.EDGE_INPUT_IDS:
            self._handle_forward(data)
        elif msg_type == MessageType.BACKWARD_GRAD_OUTPUT:
            self._handle_backward(data)
        elif msg_type == MessageType.OPTIMIZER_STEP:
            self._handle_optimizer_step()
        elif msg_type == MessageType.RESET_CACHE:
            self._forward_cache.clear()
            self._step_counter = 0
            _send_message(self._conn, MessageType.RESET_CACHE)
        elif msg_type == MessageType.SHUTDOWN:
            self._running = False
            # Also shutdown backbone connection
            if self._backbone_socket:
                try:
                    _send_message(self._backbone_socket, MessageType.SHUTDOWN)
                except Exception:
                    pass
            _send_message(self._conn, MessageType.SHUTDOWN)
        else:
            print(f"[EdgeModeTrainingServer] Unknown message type: {msg_type}")
            _send_message(self._conn, MessageType.ERROR, b"Unknown message type")

    def _handle_forward(self, data: bytes) -> None:
        """Handle forward pass with input_ids from training client.

        This method now handles the incremental protocol where backbone sends
        SKIP_ACTIVATION messages during forward pass for each source layer,
        and we respond with SKIP_CONNECTOR_OUTPUT.
        """
        # Deserialize input
        input_ids_data, attention_mask_data, labels_data, step_counter = pickle.loads(data)
        input_ids = _deserialize_tensor_quantized(input_ids_data, device=self.device)
        attention_mask = _deserialize_tensor_quantized(attention_mask_data, device=self.device)
        labels = _deserialize_tensor_quantized(labels_data, device=self.device)

        # Embed tokens
        embeddings = self.embed_tokens(input_ids)

        # Enable gradient tracking
        embeddings = embeddings.detach().requires_grad_(True)

        # Cache for backward
        self._forward_cache[f"embeddings_{step_counter}"] = embeddings
        self._forward_cache[f"labels_{step_counter}"] = labels

        # Send embeddings to backbone server
        backbone_data = pickle.dumps((
            _serialize_tensor_quantized(embeddings.detach()),
            _serialize_tensor_quantized(attention_mask),
            step_counter,
        ))
        _send_message(self._backbone_socket, MessageType.EDGE_EMBEDDINGS, backbone_data)

        # Handle incremental protocol: receive SKIP_ACTIVATION messages until BACKBONE_HIDDEN_STATES
        connector_inputs = {}  # Cache for gradient flow
        connector_outputs = {}  # Cache for gradient flow

        while True:
            msg_type, response_data = _recv_message(
                self._backbone_socket, self.config.buffer_size
            )

            if msg_type == MessageType.SKIP_ACTIVATION:
                # Backbone is requesting connector output for a source layer
                layer_idx, activation_data = pickle.loads(response_data)
                activation = _deserialize_tensor_quantized(activation_data, device=self.device)

                # Cache input for gradient computation
                connector_inputs[layer_idx] = activation.detach().clone()

                # Apply connector if we have one
                if layer_idx in self.connectors:
                    connector = self.connectors[layer_idx]
                    # Get connector dtype
                    connector_dtype = next(connector.parameters()).dtype
                    activation = activation.to(dtype=connector_dtype)
                    activation = activation.detach().requires_grad_(True)
                    connector_output = connector(activation)
                    connector_outputs[layer_idx] = connector_output.detach().clone()
                else:
                    # No connector for this layer
                    connector_output = torch.zeros_like(activation)

                # Send connector output back to backbone
                output_data = pickle.dumps((
                    layer_idx,
                    _serialize_tensor_quantized(connector_output.detach()),
                ))
                _send_message(self._backbone_socket, MessageType.SKIP_CONNECTOR_OUTPUT, output_data)

            elif msg_type == MessageType.BACKBONE_HIDDEN_STATES:
                # Forward pass complete
                hidden_states_data, skip_activations_data, recv_step = pickle.loads(response_data)
                hidden_states = _deserialize_tensor_quantized(hidden_states_data, device=self.device)
                break

            else:
                raise RuntimeError(f"Unexpected message type from backbone: {msg_type}")

        # Enable gradient tracking for hidden states
        hidden_states = hidden_states.detach().requires_grad_(True)
        self._forward_cache[f"hidden_states_{step_counter}"] = hidden_states
        self._forward_cache[f"connector_inputs_{step_counter}"] = connector_inputs
        self._forward_cache[f"connector_outputs_{step_counter}"] = connector_outputs

        # Compute LM head logits
        logits = self.lm_head(hidden_states)

        # Compute loss
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )

        # Cache loss and logits for backward
        self._forward_cache[f"loss_{step_counter}"] = loss
        self._forward_cache[f"logits_{step_counter}"] = logits

        # Send loss back to training client
        response = pickle.dumps((
            loss.item(),
            _serialize_tensor_quantized(logits.detach()),
            step_counter,
        ))
        _send_message(self._conn, MessageType.EDGE_LOSS, response)

    def _handle_backward(self, data: bytes) -> None:
        """Handle backward pass signal from training client.

        SPLIT LEARNING BACKWARD:
        1. Compute ∂L/∂hidden_states (gradient w.r.t. backbone output)
        2. Send this gradient to backbone server
        3. Backbone computes ∂L/∂(connector_output) for each connector
        4. Backbone sends connector gradients back to us
        5. We use those gradients to update connector parameters locally

        This is the correct way to train connectors across the network boundary.
        """
        import sys

        step_counter = pickle.loads(data)

        # Get cached tensors
        loss = self._forward_cache.get(f"loss_{step_counter}")
        hidden_states = self._forward_cache.get(f"hidden_states_{step_counter}")
        connector_inputs = self._forward_cache.get(f"connector_inputs_{step_counter}")

        if loss is None or hidden_states is None:
            _send_message(
                self._conn,
                MessageType.ERROR,
                f"No cache for step {step_counter}".encode(),
            )
            return

        print(f"[EdgeModeTrainingServer] _handle_backward: step={step_counter}")
        sys.stdout.flush()

        # Step 1: Compute gradient w.r.t. hidden_states (backbone output)
        # This requires that hidden_states.requires_grad=True
        # loss -> lm_head -> hidden_states
        grad_hidden = torch.autograd.grad(
            outputs=loss,
            inputs=hidden_states,
            retain_graph=True,  # Keep graph for LM head gradient update
        )[0]

        print(f"[EdgeModeTrainingServer] Computed grad_hidden: shape={grad_hidden.shape}, norm={grad_hidden.norm().item():.6f}")
        sys.stdout.flush()

        # Step 2: Send gradient to backbone and request connector gradients
        backward_data = pickle.dumps((
            _serialize_tensor_quantized(grad_hidden.detach()),
            step_counter,
        ))
        _send_message(self._backbone_socket, MessageType.BACKWARD_REQUEST, backward_data)

        # Step 3: Receive connector gradients from backbone
        msg_type, response_data = _recv_message(
            self._backbone_socket, self.config.buffer_size
        )

        if msg_type == MessageType.ERROR:
            print(f"[EdgeModeTrainingServer] Backbone error: {response_data.decode()}")
            _send_message(self._conn, MessageType.ERROR, response_data)
            return

        if msg_type != MessageType.CONNECTOR_GRADIENTS:
            raise RuntimeError(f"Expected CONNECTOR_GRADIENTS, got {msg_type}")

        connector_grads_data, recv_step = pickle.loads(response_data)
        connector_grads = {
            layer_idx: _deserialize_tensor_quantized(grad_data, device=self.device)
            for layer_idx, grad_data in connector_grads_data.items()
        }

        print(f"[EdgeModeTrainingServer] Received gradients for {len(connector_grads)} connectors")
        sys.stdout.flush()

        # Step 4: Apply gradients to connector parameters using chain rule
        # For each connector: ∂L/∂params = ∂L/∂(conn_out) @ ∂(conn_out)/∂params
        # We have ∂L/∂(conn_out) from backbone, need to backprop through connector
        for layer_idx, grad_output in connector_grads.items():
            if layer_idx not in self.connectors:
                continue

            connector = self.connectors[layer_idx]
            input_activation = connector_inputs.get(layer_idx)

            if input_activation is None:
                print(f"[EdgeModeTrainingServer] WARNING: No cached input for layer {layer_idx}")
                continue

            # Get connector dtype
            connector_dtype = next(connector.parameters()).dtype
            input_activation = input_activation.to(dtype=connector_dtype)

            # Re-run forward with gradient tracking
            input_activation = input_activation.detach().requires_grad_(True)
            connector_output = connector(input_activation)

            # Now backprop the gradient we received from backbone
            connector_output.backward(gradient=grad_output.to(dtype=connector_dtype))

            print(f"[EdgeModeTrainingServer] Applied gradient for layer {layer_idx}, grad_output norm={grad_output.norm().item():.6f}")
            sys.stdout.flush()

        # Step 5: Also backprop through LM head (it's on edge and trainable)
        # We already have the computation graph from loss -> lm_head
        # Just need to call backward to accumulate gradients on lm_head params
        loss.backward(retain_graph=False)

        # Clean up cache
        for key in list(self._forward_cache.keys()):
            if key.endswith(f"_{step_counter}"):
                del self._forward_cache[key]

        # Acknowledge backward complete
        _send_message(self._conn, MessageType.BACKWARD_GRAD_INPUT, b"")

        print(f"[EdgeModeTrainingServer] Backward complete for step {step_counter}")
        sys.stdout.flush()

    def _handle_optimizer_step(self) -> None:
        """Handle optimizer step request."""
        if self.optimizer:
            self.optimizer.step()
            self.optimizer.zero_grad()
        _send_message(self._conn, MessageType.OPTIMIZER_DONE)

    def stop(self) -> None:
        """Stop the server."""
        self._running = False
        if self._backbone_socket:
            try:
                _send_message(self._backbone_socket, MessageType.SHUTDOWN)
            except Exception:
                pass
            self._backbone_socket.close()
        if self._conn:
            try:
                _send_message(self._conn, MessageType.SHUTDOWN)
            except Exception:
                pass
            self._conn.close()
        if self._socket:
            self._socket.close()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def get_metrics(self) -> List[TrainingMetrics]:
        """Get accumulated metrics."""
        return self._metrics.copy()

    def save_checkpoint(self, path: str) -> None:
        """Save all trainable weights to checkpoint."""
        state_dict = {
            "embed_tokens": self.embed_tokens.state_dict(),
            "connectors": {k: v.state_dict() for k, v in self.connectors.items()},
            "norm": self.norm.state_dict(),
            "lm_head": self.lm_head.state_dict(),
        }
        if self.optimizer:
            state_dict["optimizer"] = self.optimizer.state_dict()
        torch.save(state_dict, path)

    def load_checkpoint(self, path: str) -> None:
        """Load weights from checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        if "embed_tokens" in checkpoint:
            self.embed_tokens.load_state_dict(checkpoint["embed_tokens"])
        if "connectors" in checkpoint:
            for k, state_dict in checkpoint["connectors"].items():
                if k in self.connectors:
                    self.connectors[k].load_state_dict(state_dict)
        if "norm" in checkpoint:
            self.norm.load_state_dict(checkpoint["norm"])
        if "lm_head" in checkpoint:
            self.lm_head.load_state_dict(checkpoint["lm_head"])
        if "optimizer" in checkpoint and self.optimizer:
            self.optimizer.load_state_dict(checkpoint["optimizer"])


class EdgeModeTrainingClient:
    """
    Client for training script to communicate with EdgeModeTrainingServer.

    This client sends input_ids and labels to the edge server, which handles
    the entire forward/backward pass and returns the loss.
    """

    def __init__(
        self,
        config: TCPConfig,
    ):
        """
        Initialize edge mode training client.

        Args:
            config: TCP configuration for connecting to edge server
        """
        self.config = config
        self._socket: Optional[socket.socket] = None
        self._connected = False
        self._step_counter = 0

    def connect(self) -> None:
        """Connect to edge training server."""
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
        if self._socket and self._connected:
            try:
                _send_message(self._socket, MessageType.SHUTDOWN)
                _recv_message(self._socket, self.config.buffer_size)
            except Exception:
                pass
            self._socket.close()
            self._connected = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[float, torch.Tensor, int]:
        """
        Send forward pass request to edge server.

        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            labels: Labels for loss computation

        Returns:
            Tuple of (loss_value, logits, step_counter)
        """
        if not self._connected:
            self.connect()

        step_counter = self._step_counter
        self._step_counter += 1

        # Send input to edge
        data = pickle.dumps((
            _serialize_tensor_quantized(input_ids),
            _serialize_tensor_quantized(attention_mask),
            _serialize_tensor_quantized(labels),
            step_counter,
        ))
        _send_message(self._socket, MessageType.EDGE_INPUT_IDS, data)

        # Receive loss from edge
        msg_type, response_data = _recv_message(self._socket, self.config.buffer_size)
        if msg_type == MessageType.ERROR:
            raise RuntimeError(f"Edge server error: {response_data.decode()}")
        if msg_type != MessageType.EDGE_LOSS:
            raise RuntimeError(f"Unexpected message type: {msg_type}")

        loss_value, logits_data, _ = pickle.loads(response_data)
        logits = _deserialize_tensor_quantized(logits_data, device=input_ids.device)

        return loss_value, logits, step_counter

    def backward(self, step_counter: int) -> None:
        """
        Signal edge server to run backward pass.

        Args:
            step_counter: Step counter from forward pass
        """
        if not self._connected:
            raise RuntimeError("Not connected to edge server")

        data = pickle.dumps(step_counter)
        _send_message(self._socket, MessageType.BACKWARD_GRAD_OUTPUT, data)

        # Wait for acknowledgement
        msg_type, _ = _recv_message(self._socket, self.config.buffer_size)
        if msg_type == MessageType.ERROR:
            raise RuntimeError("Backward pass failed on edge")
        if msg_type != MessageType.BACKWARD_GRAD_INPUT:
            raise RuntimeError(f"Unexpected message type: {msg_type}")

    def optimizer_step(self) -> None:
        """Signal edge server to run optimizer step."""
        if not self._connected:
            raise RuntimeError("Not connected to edge server")

        _send_message(self._socket, MessageType.OPTIMIZER_STEP)
        msg_type, _ = _recv_message(self._socket, self.config.buffer_size)
        if msg_type != MessageType.OPTIMIZER_DONE:
            raise RuntimeError(f"Unexpected message type: {msg_type}")

    def reset_cache(self) -> None:
        """Signal edge server to reset cache."""
        if not self._connected:
            raise RuntimeError("Not connected to edge server")

        _send_message(self._socket, MessageType.RESET_CACHE)
        msg_type, _ = _recv_message(self._socket, self.config.buffer_size)
        if msg_type != MessageType.RESET_CACHE:
            raise RuntimeError(f"Unexpected message type: {msg_type}")
