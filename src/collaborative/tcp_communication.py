"""TCP-based communication for real edge-server distributed inference.

This module provides TCP socket-based communication for transferring activations
between server (backbone) and edge (connectors) processes. It replaces the
simulated time.sleep() delays with actual network communication.

Architecture:
    Server Process (GPU 0-6): Runs frozen backbone layers
    Edge Process (GPU 7): Runs trainable connectors

Communication Flow:
    1. Server sends activations to edge via TCP
    2. Edge runs connector forward pass
    3. Edge sends results back to server
    4. Server continues backbone computation

The module tracks actual transfer times and bandwidth for analysis.
"""

import io
import pickle
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from queue import Queue
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class TCPConfig:
    """Configuration for TCP communication."""

    host: str = "localhost"
    port: int = 50000
    # Additional simulated latency on top of real network latency (ms)
    added_latency_ms: float = 0.0
    # Buffer size for socket operations
    buffer_size: int = 65536
    # Connection timeout in seconds
    timeout: float = 60.0
    # Whether to use TCP_NODELAY (disable Nagle's algorithm)
    tcp_nodelay: bool = True


@dataclass
class TransferMetrics:
    """Metrics for a single activation transfer."""

    tensor_bytes: int
    send_time_ms: float
    recv_time_ms: float
    compute_time_ms: float
    total_time_ms: float
    added_latency_ms: float = 0.0
    timestamp: float = field(default_factory=time.time)

    @property
    def actual_network_time_ms(self) -> float:
        """Real network time without added latency."""
        return self.send_time_ms + self.recv_time_ms - self.added_latency_ms

    @property
    def bandwidth_mbps(self) -> float:
        """Calculated bandwidth in Mbps."""
        network_time_s = self.actual_network_time_ms / 1000.0
        if network_time_s <= 0:
            return 0.0
        bytes_transferred = self.tensor_bytes * 2  # Round trip
        return (bytes_transferred * 8 / 1e6) / network_time_s


def _serialize_tensor(tensor: torch.Tensor) -> bytes:
    """Serialize a tensor to bytes using pickle with torch.save."""
    buffer = io.BytesIO()
    # Move to CPU and serialize
    torch.save(tensor.cpu(), buffer)
    return buffer.getvalue()


def _deserialize_tensor(data: bytes) -> torch.Tensor:
    """Deserialize bytes to a tensor."""
    buffer = io.BytesIO(data)
    # Note: weights_only=False is safe here since this is internal tensor communication
    # between processes we control, not external model loading
    return torch.load(buffer, weights_only=False)


# ============================================================================
# INT8 Quantization Support
# ============================================================================
# These functions provide quantization-aware serialization for reducing
# communication bandwidth. They prepend a 1-byte header to indicate if
# the data is quantized (1) or not (0).


# Compression type flags for tensor serialization
COMPRESSION_NONE = 0
COMPRESSION_INT8 = 1
COMPRESSION_TOPK = 2
COMPRESSION_TOPK_INT8 = 3  # Combined Top-K + INT8 compression


def _serialize_tensor_quantized(
    tensor: torch.Tensor,
    quantize: bool = False,
) -> bytes:
    """Serialize a tensor with optional INT8 quantization.

    Format:
    - 1 byte: compression flag (0=none, 1=INT8, 2=top-k)
    - N bytes: serialized data (either quantized or standard torch.save)

    Args:
        tensor: Tensor to serialize
        quantize: Whether to use INT8 quantization

    Returns:
        Serialized bytes with compression header
    """
    if quantize:
        from .quantization import (
            quantize_tensor_int8,
            serialize_quantized_tensor,
        )
        q_data, scale, dtype, shape = quantize_tensor_int8(tensor)
        payload = serialize_quantized_tensor(q_data, scale, dtype, shape)
        # Prepend compression flag (1 = INT8 quantized)
        return struct.pack("B", COMPRESSION_INT8) + payload
    else:
        # Standard serialization with flag (0 = not compressed)
        buffer = io.BytesIO()
        torch.save(tensor.cpu(), buffer)
        return struct.pack("B", COMPRESSION_NONE) + buffer.getvalue()


def _serialize_tensor_topk(
    tensor: torch.Tensor,
    k: float | int,
    residual: Optional[torch.Tensor] = None,
) -> tuple[bytes, Optional[torch.Tensor]]:
    """Serialize a tensor with top-k compression.

    Format:
    - 1 byte: compression flag (2 = top-k)
    - N bytes: serialized top-k data

    Args:
        tensor: Tensor to serialize
        k: Number of elements to keep (or fraction if < 1.0)
        residual: Previous residual for error feedback

    Returns:
        Tuple of (serialized_bytes, new_residual)
    """
    from .quantization import serialize_tensor_with_topk

    payload, new_residual = serialize_tensor_with_topk(tensor, k, residual)
    # Prepend compression flag (2 = top-k)
    return struct.pack("B", COMPRESSION_TOPK) + payload, new_residual


def _serialize_tensor_topk_int8(
    tensor: torch.Tensor,
    k: float | int,
    residual: Optional[torch.Tensor] = None,
) -> tuple[bytes, Optional[torch.Tensor]]:
    """Serialize a tensor with combined Top-K + INT8 compression.

    This applies Top-K selection first, then quantizes the selected values
    to INT8 for maximum bandwidth efficiency.

    Format:
    - 1 byte: compression flag (3 = top-k + int8)
    - N bytes: serialized top-k + int8 data

    Args:
        tensor: Tensor to serialize
        k: Number of elements to keep (or fraction if < 1.0)
        residual: Previous residual for error feedback

    Returns:
        Tuple of (serialized_bytes, new_residual)
    """
    from .quantization import serialize_tensor_with_topk_int8

    payload, new_residual = serialize_tensor_with_topk_int8(tensor, k, residual)
    # Prepend compression flag (3 = top-k + int8)
    return struct.pack("B", COMPRESSION_TOPK_INT8) + payload, new_residual


def _deserialize_tensor_quantized(
    data: bytes,
    device: Optional[torch.device] = None,
) -> torch.Tensor:
    """Deserialize a tensor that may have been compressed.

    Reads the 1-byte header to determine compression type:
    - 0: No compression
    - 1: INT8 quantization
    - 2: Top-k compression
    - 3: Top-k + INT8 combined compression

    Args:
        data: Serialized bytes with compression header
        device: Target device for output tensor

    Returns:
        Deserialized tensor
    """
    # Read compression flag (first byte)
    flag = struct.unpack("B", data[:1])[0]
    payload = data[1:]

    if flag == COMPRESSION_INT8:
        # INT8 quantized data
        from .quantization import deserialize_quantized_tensor
        tensor = deserialize_quantized_tensor(payload, device)
    elif flag == COMPRESSION_TOPK:
        # Top-k compressed data
        from .quantization import deserialize_topk_tensor
        tensor = deserialize_topk_tensor(payload, device)
    elif flag == COMPRESSION_TOPK_INT8:
        # Top-k + INT8 combined compression
        from .quantization import deserialize_topk_int8_tensor
        tensor = deserialize_topk_int8_tensor(payload, device)
    else:
        # Standard torch.load (flag == COMPRESSION_NONE or unknown)
        buffer = io.BytesIO(payload)
        # Note: weights_only=False is safe here since this is internal tensor communication
        # between processes we control, not external model loading
        tensor = torch.load(buffer, weights_only=False)
        if device is not None:
            tensor = tensor.to(device)

    return tensor


def _send_data(sock: socket.socket, data: bytes) -> None:
    """Send data with length prefix."""
    # Send 8-byte length prefix
    sock.sendall(struct.pack(">Q", len(data)))
    # Send data
    sock.sendall(data)


def _recv_data(sock: socket.socket, buffer_size: int = 65536) -> bytes:
    """Receive data with length prefix."""
    # Receive 8-byte length prefix
    length_data = b""
    while len(length_data) < 8:
        chunk = sock.recv(8 - len(length_data))
        if not chunk:
            raise ConnectionError("Connection closed while receiving length")
        length_data += chunk

    length = struct.unpack(">Q", length_data)[0]

    # Receive data
    data = b""
    while len(data) < length:
        chunk = sock.recv(min(buffer_size, length - len(data)))
        if not chunk:
            raise ConnectionError("Connection closed while receiving data")
        data += chunk

    return data


class TCPEdgeServer:
    """
    TCP server running on the edge device that processes connector requests.

    The server:
    1. Listens for incoming activation tensors
    2. Runs the connector forward pass
    3. Sends results back to the caller
    4. Tracks timing metrics
    """

    def __init__(
        self,
        connector: nn.Module,
        config: TCPConfig,
        device: str = "cuda:0",
    ):
        """
        Initialize the TCP edge server.

        Args:
            connector: The connector module to run
            config: TCP configuration
            device: Device to run computations on
        """
        self.connector = connector
        self.config = config
        self.device = torch.device(device)
        self.connector = self.connector.to(self.device)

        self._socket: Optional[socket.socket] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._metrics: List[TransferMetrics] = []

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
        self._socket.listen(5)

        self._running = True
        print(f"[EdgeServer] Listening on {self.config.host}:{self.config.port}")

        if blocking:
            self._serve_loop()
        else:
            self._thread = threading.Thread(target=self._serve_loop, daemon=True)
            self._thread.start()

    def _serve_loop(self) -> None:
        """Main server loop."""
        while self._running:
            try:
                conn, addr = self._socket.accept()
                if self.config.tcp_nodelay:
                    conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                self._handle_connection(conn)
            except socket.timeout:
                continue
            except Exception as e:
                if self._running:
                    print(f"[EdgeServer] Error: {e}")
                break

    def _handle_connection(self, conn: socket.socket) -> None:
        """Handle a single connection."""
        try:
            # Receive activation tensor
            recv_start = time.perf_counter()
            data = _recv_data(conn, self.config.buffer_size)
            activations = _deserialize_tensor(data)
            recv_time_ms = (time.perf_counter() - recv_start) * 1000
            tensor_bytes = len(data)

            # Move to device and run connector
            activations = activations.to(self.device)

            compute_start = time.perf_counter()
            with torch.no_grad():
                output = self.connector(activations)
            if self.device.type == "cuda":
                torch.cuda.synchronize(self.device)
            compute_time_ms = (time.perf_counter() - compute_start) * 1000

            # Serialize and send back
            output_data = _serialize_tensor(output)
            send_start = time.perf_counter()
            _send_data(conn, output_data)
            send_time_ms = (time.perf_counter() - send_start) * 1000

            # Send timing metrics
            metrics = TransferMetrics(
                tensor_bytes=tensor_bytes,
                send_time_ms=send_time_ms,
                recv_time_ms=recv_time_ms,
                compute_time_ms=compute_time_ms,
                total_time_ms=recv_time_ms + compute_time_ms + send_time_ms,
            )
            self._metrics.append(metrics)
            metrics_data = pickle.dumps(metrics)
            _send_data(conn, metrics_data)

        finally:
            conn.close()

    def stop(self) -> None:
        """Stop the server."""
        self._running = False
        if self._socket:
            self._socket.close()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)

    def get_metrics(self) -> List[TransferMetrics]:
        """Get accumulated metrics."""
        return self._metrics.copy()

    def reset_metrics(self) -> None:
        """Reset accumulated metrics."""
        self._metrics.clear()


class TCPEdgeClient:
    """
    TCP client used by the server process to communicate with edge devices.

    The client:
    1. Connects to the edge server
    2. Sends activation tensors
    3. Receives processed outputs
    4. Tracks timing metrics
    """

    def __init__(
        self,
        config: TCPConfig,
        source_layer: int,
        target_layer: int,
    ):
        """
        Initialize the TCP edge client.

        Args:
            config: TCP configuration
            source_layer: The layer index this connector reads from
            target_layer: The layer index this connector writes to
        """
        self.config = config
        self.source_layer = source_layer
        self.target_layer = target_layer
        self._metrics: List[TransferMetrics] = []

    def send_activations(
        self, activations: torch.Tensor
    ) -> Tuple[torch.Tensor, TransferMetrics]:
        """
        Send activations to edge server and receive processed output.

        Args:
            activations: Input activations tensor

        Returns:
            Tuple of (output tensor, transfer metrics)
        """
        original_device = activations.device

        # Add simulated latency (before send)
        if self.config.added_latency_ms > 0:
            time.sleep(self.config.added_latency_ms / 2000.0)  # Half before

        # Connect and send
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        if self.config.tcp_nodelay:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.settimeout(self.config.timeout)

        try:
            sock.connect((self.config.host, self.config.port))

            # Serialize and send activations
            send_start = time.perf_counter()
            data = _serialize_tensor(activations)
            _send_data(sock, data)
            client_send_time_ms = (time.perf_counter() - send_start) * 1000

            # Receive output
            recv_start = time.perf_counter()
            output_data = _recv_data(sock, self.config.buffer_size)
            output = _deserialize_tensor(output_data)
            client_recv_time_ms = (time.perf_counter() - recv_start) * 1000

            # Receive metrics from server
            metrics_data = _recv_data(sock, self.config.buffer_size)
            server_metrics: TransferMetrics = pickle.loads(metrics_data)

            # Add simulated latency (after receive)
            if self.config.added_latency_ms > 0:
                time.sleep(self.config.added_latency_ms / 2000.0)  # Half after

            # Combine client-side and server-side timing
            metrics = TransferMetrics(
                tensor_bytes=len(data),
                send_time_ms=client_send_time_ms,
                recv_time_ms=client_recv_time_ms,
                compute_time_ms=server_metrics.compute_time_ms,
                total_time_ms=(
                    client_send_time_ms
                    + client_recv_time_ms
                    + self.config.added_latency_ms
                ),
                added_latency_ms=self.config.added_latency_ms,
            )
            self._metrics.append(metrics)

            # Move output to original device
            output = output.to(original_device)
            return output, metrics

        finally:
            sock.close()

    def get_metrics(self) -> List[TransferMetrics]:
        """Get accumulated metrics."""
        return self._metrics.copy()

    def reset_metrics(self) -> None:
        """Reset accumulated metrics."""
        self._metrics.clear()


class TCPEdgeDevice:
    """
    A unified edge device interface that wraps TCPEdgeClient.

    This class provides the same interface as SimulatedEdgeDevice but uses
    real TCP communication instead of time.sleep() delays.
    """

    def __init__(
        self,
        device_id: int,
        source_layer: int,
        target_layer: int,
        config: TCPConfig,
    ):
        """
        Initialize TCP edge device.

        Args:
            device_id: Unique identifier for this edge device
            source_layer: The layer index this connector reads from
            target_layer: The layer index this connector writes to
            config: TCP configuration
        """
        self.device_id = device_id
        self.source_layer = source_layer
        self.target_layer = target_layer
        self.config = config
        self._client = TCPEdgeClient(config, source_layer, target_layer)

    def forward(
        self, activations: torch.Tensor
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Process activations through the connector via TCP.

        Args:
            activations: Input activations from the backbone

        Returns:
            Tuple of (output_activations, timing_stats)
        """
        output, metrics = self._client.send_activations(activations)

        # Return timing dict in same format as SimulatedEdgeDevice
        timing = {
            "recv_latency_ms": metrics.recv_time_ms,
            "recv_transfer_ms": 0.0,  # Combined in recv_time_ms for TCP
            "compute_ms": metrics.compute_time_ms,
            "send_latency_ms": metrics.send_time_ms,
            "send_transfer_ms": 0.0,  # Combined in send_time_ms for TCP
            "total_network_ms": metrics.send_time_ms + metrics.recv_time_ms,
            "total_time_ms": metrics.total_time_ms,
            "tensor_bytes": metrics.tensor_bytes,
            "bandwidth_mbps": metrics.bandwidth_mbps,
            "added_latency_ms": metrics.added_latency_ms,
        }

        return output, timing

    def get_stats(self) -> Dict[str, Any]:
        """Get accumulated statistics for this edge device."""
        metrics = self._client.get_metrics()
        if not metrics:
            return {
                "device_id": self.device_id,
                "source_layer": self.source_layer,
                "target_layer": self.target_layer,
                "total_compute_time_ms": 0.0,
                "total_network_time_ms": 0.0,
                "num_transfers": 0,
                "avg_transfer_time_ms": 0.0,
                "avg_bandwidth_mbps": 0.0,
            }

        total_compute = sum(m.compute_time_ms for m in metrics)
        total_network = sum(m.actual_network_time_ms for m in metrics)
        avg_bandwidth = sum(m.bandwidth_mbps for m in metrics) / len(metrics)

        return {
            "device_id": self.device_id,
            "source_layer": self.source_layer,
            "target_layer": self.target_layer,
            "total_compute_time_ms": total_compute,
            "total_network_time_ms": total_network,
            "num_transfers": len(metrics),
            "avg_transfer_time_ms": sum(m.total_time_ms for m in metrics) / len(metrics),
            "avg_bandwidth_mbps": avg_bandwidth,
        }

    def reset_stats(self) -> None:
        """Reset accumulated statistics."""
        self._client.reset_metrics()


class MultiConnectorTCPServer:
    """
    TCP server that handles multiple connectors on the edge device.

    Each connector is assigned a unique port, and the server manages
    all of them in a single process.
    """

    def __init__(
        self,
        connectors: Dict[int, nn.Module],  # source_layer -> connector
        base_port: int = 50000,
        host: str = "localhost",
        device: str = "cuda:0",
        added_latency_ms: float = 0.0,
    ):
        """
        Initialize multi-connector TCP server.

        Args:
            connectors: Dict mapping source layer index to connector module
            base_port: Base port number (each connector gets base_port + source_layer)
            host: Host address to bind to
            device: Device to run computations on
            added_latency_ms: Additional simulated latency
        """
        self.connectors = connectors
        self.base_port = base_port
        self.host = host
        self.device = device
        self.added_latency_ms = added_latency_ms

        self._servers: Dict[int, TCPEdgeServer] = {}
        self._running = False

    def start(self, blocking: bool = True) -> None:
        """Start all connector servers."""
        self._running = True

        for source_layer, connector in self.connectors.items():
            port = self.base_port + source_layer
            config = TCPConfig(
                host=self.host,
                port=port,
                added_latency_ms=self.added_latency_ms,
            )
            server = TCPEdgeServer(connector, config, self.device)
            self._servers[source_layer] = server
            # Start each server in non-blocking mode
            server.start(blocking=False)
            print(f"[MultiServer] Started connector for layer {source_layer} on port {port}")

        if blocking:
            # Wait for interrupt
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
        print("[MultiServer] All servers stopped")

    def get_all_metrics(self) -> Dict[int, List[TransferMetrics]]:
        """Get metrics from all servers."""
        return {
            source_layer: server.get_metrics()
            for source_layer, server in self._servers.items()
        }
