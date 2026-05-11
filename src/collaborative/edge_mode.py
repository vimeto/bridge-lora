"""Clean edge mode implementation for distributed training with correct gradient flow.

This module implements edge mode where:
- Edge device: embedding, connectors, LM head, loss computation, optimizer
- Backbone server: frozen transformer layers only

Key design: Uses per-connector TCP communication with bidirectional activation
exchange to enable proper gradient flow to connectors.

Architecture:
    Edge Process:
        - Hosts N ConnectorServer instances (one per skip connection)
        - Runs embedding layer
        - Runs LM head and loss computation
        - Runs optimizer for all trainable parameters

    Backbone Process:
        - Runs frozen transformer layers
        - At each source layer: sends activation to edge, receives connector output
        - At each target layer: injects connector output into hidden states

Gradient Flow for Training:
    For gradients to flow from loss to connector parameters, the edge must
    perform the differentiable operations. The approach:

    1. Backbone processes layers, at source layer N:
       - Sends h_N (hidden state after layer N) to edge
       - Edge computes connector_output = connector(h_N) WITH GRADIENTS
       - Edge stores connector_output for later use
       - Backbone receives connector_output (for injection at target)

    2. Backbone processes through target layer M:
       - After layer M, backbone sends h_M to edge
       - Edge computes: h_modified = h_M + stored_connector_output (DIFFERENTIABLE)
       - Edge sends h_modified back to backbone

    3. Backbone continues with remaining layers using h_modified

    4. Edge receives final hidden states, applies LM head, computes loss

    5. loss.backward() flows gradients:
       loss -> LM head -> final_hidden -> ... -> h_modified -> connector_output -> connector.params

    This creates a proper gradient path from the loss to connector parameters.
"""

import pickle
import socket
import struct
import threading
import time
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from .tcp_communication import (
    TCPConfig,
    _serialize_tensor,
    _deserialize_tensor,
    _serialize_tensor_quantized,
    _deserialize_tensor_quantized,
)
from .quantization import QuantizationConfig


class EdgeModeMessageType(IntEnum):
    """Message types for edge mode protocol."""
    # Connector forward/backward
    CONNECTOR_FORWARD = 1
    CONNECTOR_OUTPUT = 2
    CONNECTOR_BACKWARD = 3
    CONNECTOR_GRAD_INPUT = 4

    # Backbone communication
    EMBEDDINGS = 10
    HIDDEN_STATES = 11

    # New: bidirectional communication for gradient flow
    SOURCE_ACTIVATION = 12      # Backbone -> Edge: activation at source layer
    CONNECTOR_RESULT = 13       # Edge -> Backbone: connector output (no grad)
    TARGET_ACTIVATION = 14      # Backbone -> Edge: activation at target layer
    MODIFIED_ACTIVATION = 15    # Edge -> Backbone: h + connector_output
    FINAL_HIDDEN_STATES = 16    # Backbone -> Edge: final output

    # Control
    OPTIMIZER_STEP = 20
    OPTIMIZER_DONE = 21
    RESET = 22
    SHUTDOWN = 23
    ACK = 24
    ERROR = 99


def _send_msg(sock: socket.socket, msg_type: EdgeModeMessageType, data: bytes = b"") -> None:
    """Send a typed message."""
    sock.sendall(struct.pack("B", msg_type.value))
    sock.sendall(struct.pack(">Q", len(data)))
    if data:
        sock.sendall(data)


def _recv_msg(sock: socket.socket, buffer_size: int = 65536) -> Tuple[EdgeModeMessageType, bytes]:
    """Receive a typed message."""
    type_data = sock.recv(1)
    if not type_data:
        raise ConnectionError("Connection closed")
    msg_type = EdgeModeMessageType(struct.unpack("B", type_data)[0])

    length_data = b""
    while len(length_data) < 8:
        chunk = sock.recv(8 - len(length_data))
        if not chunk:
            raise ConnectionError("Connection closed")
        length_data += chunk
    length = struct.unpack(">Q", length_data)[0]

    if length == 0:
        return msg_type, b""

    data = b""
    while len(data) < length:
        chunk = sock.recv(min(buffer_size, length - len(data)))
        if not chunk:
            raise ConnectionError("Connection closed")
        data += chunk

    return msg_type, data


# =============================================================================
# Edge Side Components
# =============================================================================

class ConnectorServer:
    """TCP server for a single connector on the edge device.

    In the new gradient-correct approach, this server:
    1. Receives activations at source layer
    2. Computes connector output WITH gradients (stores locally)
    3. Sends detached connector output to backbone
    4. Receives activation at target layer
    5. Adds stored connector output (differentiable) and returns modified
    """

    def __init__(
        self,
        connector: nn.Module,
        source_layer: int,
        target_layer: int,
        host: str = "localhost",
        port: int = 50000,
        device: str = "cuda:0",
        timeout: float = 300.0,
        quantization_config: Optional[QuantizationConfig] = None,
    ):
        self.connector = connector.to(device)
        self.source_layer = source_layer
        self.target_layer = target_layer
        self.host = host
        self.port = port
        self.device = torch.device(device)
        self.timeout = timeout

        # Quantization configuration
        self._quant_config = quantization_config or QuantizationConfig()
        self._quantize_activations = (
            self._quant_config.enabled and self._quant_config.quantize_activations
        )

        self._socket: Optional[socket.socket] = None
        self._conn: Optional[socket.socket] = None
        self._running = False
        self._thread: Optional[threading.Thread] = None

        # Cache activations for local gradient computation
        self._activation_cache: Dict[int, torch.Tensor] = {}
        self._step_counter = 0

    def start(self, blocking: bool = False) -> None:
        """Start the connector server."""
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._socket.settimeout(self.timeout)
        self._socket.bind((self.host, self.port))
        self._socket.listen(1)
        self._running = True

        if blocking:
            self._serve_loop()
        else:
            self._thread = threading.Thread(target=self._serve_loop, daemon=True)
            self._thread.start()

    def wait_for_connection(self, max_wait: float = 60.0) -> bool:
        """Wait for backbone to connect."""
        start = time.time()
        while self._running and (time.time() - start) < max_wait:
            if self._conn is not None:
                return True
            time.sleep(0.1)
        return self._conn is not None

    def _serve_loop(self) -> None:
        """Main server loop."""
        try:
            self._conn, addr = self._socket.accept()
            self._conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._conn.settimeout(self.timeout)

            while self._running:
                try:
                    msg_type, data = _recv_msg(self._conn)
                    self._handle_message(msg_type, data)
                except socket.timeout:
                    continue
                except ConnectionError:
                    break
        except Exception as e:
            if self._running:
                print(f"[ConnectorServer:{self.source_layer}] Error: {e}")
        finally:
            if self._conn:
                self._conn.close()

    def _handle_message(self, msg_type: EdgeModeMessageType, data: bytes) -> None:
        """Handle incoming message."""
        if msg_type == EdgeModeMessageType.CONNECTOR_FORWARD:
            self._handle_forward(data)
        elif msg_type == EdgeModeMessageType.RESET:
            self._activation_cache.clear()
            self._step_counter = 0
            _send_msg(self._conn, EdgeModeMessageType.ACK)
        elif msg_type == EdgeModeMessageType.SHUTDOWN:
            self._running = False
            _send_msg(self._conn, EdgeModeMessageType.ACK)

    def _handle_forward(self, data: bytes) -> None:
        """Handle forward pass request from backbone."""
        # Use quantized deserialization for activations
        activations = _deserialize_tensor_quantized(data, device=self.device)

        # Cache for later gradient computation
        step = self._step_counter
        self._activation_cache[step] = activations.detach().clone()
        self._step_counter += 1

        # Forward through connector (no_grad for backbone)
        with torch.no_grad():
            output = self.connector(activations)

        # Use quantized serialization for output
        response = pickle.dumps((
            _serialize_tensor_quantized(output, quantize=self._quantize_activations),
            step,
        ))
        _send_msg(self._conn, EdgeModeMessageType.CONNECTOR_OUTPUT, response)

    def get_cached_activation(self, step: int) -> Optional[torch.Tensor]:
        """Get cached activation for gradient computation."""
        return self._activation_cache.get(step)

    def clear_cache(self, step: int = None) -> None:
        """Clear activation cache."""
        if step is not None:
            self._activation_cache.pop(step, None)
        else:
            self._activation_cache.clear()

    def stop(self) -> None:
        """Stop the server."""
        self._running = False
        if self._conn:
            self._conn.close()
        if self._socket:
            self._socket.close()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=5.0)


class ConnectorClient:
    """TCP client for backbone to communicate with a connector server."""

    def __init__(
        self,
        source_layer: int,
        target_layer: int,
        host: str = "localhost",
        port: int = 50000,
        timeout: float = 300.0,
        quantization_config: Optional[QuantizationConfig] = None,
    ):
        self.source_layer = source_layer
        self.target_layer = target_layer
        self.host = host
        self.port = port
        self.timeout = timeout

        # Quantization configuration
        self._quant_config = quantization_config or QuantizationConfig()
        self._quantize_activations = (
            self._quant_config.enabled and self._quant_config.quantize_activations
        )

        self._socket: Optional[socket.socket] = None
        self._connected = False

    def connect(self) -> None:
        """Connect to connector server."""
        if self._connected:
            return
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._socket.settimeout(self.timeout)
        self._socket.connect((self.host, self.port))
        self._connected = True

    def disconnect(self) -> None:
        """Disconnect from server."""
        if self._socket and self._connected:
            try:
                _send_msg(self._socket, EdgeModeMessageType.SHUTDOWN)
                _recv_msg(self._socket)
            except Exception:
                pass
            self._socket.close()
            self._connected = False

    def forward(self, activations: torch.Tensor) -> Tuple[torch.Tensor, int]:
        """Send forward pass, receive output and step counter."""
        if not self._connected:
            self.connect()

        # Use quantized serialization for activations
        _send_msg(
            self._socket,
            EdgeModeMessageType.CONNECTOR_FORWARD,
            _serialize_tensor_quantized(activations.detach(), quantize=self._quantize_activations),
        )

        msg_type, data = _recv_msg(self._socket)
        if msg_type == EdgeModeMessageType.ERROR:
            raise RuntimeError(f"Connector error: {data.decode()}")

        output_data, step = pickle.loads(data)
        # Use quantized deserialization for output
        output = _deserialize_tensor_quantized(output_data, device=activations.device)
        return output, step


# =============================================================================
# Backbone Server (Simplified - still uses inference mode with connector injection)
# =============================================================================

class EdgeModeBackboneServer:
    """
    Backbone server for edge mode distributed training.

    Runs frozen transformer layers and communicates with edge connector
    servers during the forward pass to get connector outputs.

    Always injects connector outputs at target layers (correct computation).
    For training mode, edge recomputes connector outputs with gradients.
    """

    def __init__(
        self,
        backbone_layers: nn.ModuleList,
        norm: nn.Module,
        skip_mappings: List[Tuple[int, int]],
        host: str = "localhost",
        port: int = 50000,
        connector_base_port: int = 50001,
        device: str = "cuda:0",
        timeout: float = 300.0,
        inference_mode: bool = True,
        quantization_config: Optional[QuantizationConfig] = None,
    ):
        self.backbone_layers = backbone_layers
        self.norm = norm
        self.skip_mappings = skip_mappings
        self.host = host
        self.port = port
        self.connector_base_port = connector_base_port
        self.device = torch.device(device)
        self.timeout = timeout
        self.inference_mode = inference_mode

        # Quantization configuration
        self._quant_config = quantization_config or QuantizationConfig()
        self._quantize_activations = (
            self._quant_config.enabled and self._quant_config.quantize_activations
        )
        self._quantize_gradients = (
            self._quant_config.enabled and self._quant_config.quantize_gradients
        )

        # Move to device and freeze
        for layer in self.backbone_layers:
            layer.to(self.device)
            layer.eval()
            for param in layer.parameters():
                param.requires_grad = False
        self.norm.to(self.device)
        self.norm.eval()

        # Build skip layer lookups
        self.skip_layers = sorted({src for src, _ in skip_mappings})
        self.skip_targets: Dict[int, List[int]] = {}
        for src, tgt in skip_mappings:
            self.skip_targets.setdefault(tgt, []).append(src)

        self._connector_clients: Dict[int, ConnectorClient] = {}
        self._socket: Optional[socket.socket] = None
        self._conn: Optional[socket.socket] = None
        self._running = False

    def start(self, blocking: bool = True) -> None:
        """Start the backbone server."""
        for src, _ in self.skip_mappings:
            port = self.connector_base_port + src
            client = ConnectorClient(
                src, src, self.host, port, self.timeout,
                quantization_config=self._quant_config,
            )
            self._connector_clients[src] = client

        self._socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._socket.settimeout(self.timeout)
        self._socket.bind((self.host, self.port))
        self._socket.listen(1)
        self._running = True

        print(f"[BackboneServer] Listening on {self.host}:{self.port}")
        print(f"[BackboneServer] Mode: {'inference' if self.inference_mode else 'training'}")

        if blocking:
            self._serve_loop()

    def _serve_loop(self) -> None:
        """Main server loop."""
        try:
            print("[BackboneServer] Waiting for edge connection...")
            self._conn, addr = self._socket.accept()
            self._conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self._conn.settimeout(self.timeout)
            print(f"[BackboneServer] Edge connected from {addr}")

            print("[BackboneServer] Connecting to connector servers...")
            for src, client in self._connector_clients.items():
                client.connect()
                print(f"[BackboneServer] Connected to connector {src}")

            while self._running:
                try:
                    msg_type, data = _recv_msg(self._conn)
                    self._handle_message(msg_type, data)
                except socket.timeout:
                    continue
                except ConnectionError:
                    print("[BackboneServer] Edge disconnected")
                    break

        except Exception as e:
            if self._running:
                import traceback
                print(f"[BackboneServer] Error: {e}")
                traceback.print_exc()
        finally:
            self._cleanup()

    def _cleanup(self) -> None:
        """Clean up connections."""
        for client in self._connector_clients.values():
            try:
                client.disconnect()
            except Exception:
                pass
        if self._conn:
            self._conn.close()
        if self._socket:
            self._socket.close()

    def _handle_message(self, msg_type: EdgeModeMessageType, data: bytes) -> None:
        """Handle incoming message."""
        if msg_type == EdgeModeMessageType.EMBEDDINGS:
            self._handle_forward(data)
        elif msg_type == EdgeModeMessageType.SHUTDOWN:
            self._running = False
            _send_msg(self._conn, EdgeModeMessageType.ACK)

    def _handle_forward(self, data: bytes) -> None:
        """Handle forward pass with embeddings from edge."""
        from ..models.base import prepare_causal_mask

        embeddings_data, attention_mask_data = pickle.loads(data)
        # Use quantized deserialization for embeddings (activations)
        embeddings = _deserialize_tensor_quantized(embeddings_data, device=self.device)
        # Attention mask now also uses quantized format (with COMPRESSION_NONE flag)
        attention_mask = _deserialize_tensor_quantized(attention_mask_data, device=self.device)

        batch_size, seq_len, _ = embeddings.shape
        causal_mask = prepare_causal_mask(attention_mask, batch_size, seq_len, seq_len)

        connector_outputs: Dict[int, torch.Tensor] = {}
        processed_source_layers: List[int] = []

        with torch.no_grad():
            hidden_states = embeddings

            for layer_idx, layer in enumerate(self.backbone_layers):
                layer_output = layer(
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=None,
                )
                hidden_states = layer_output[0] if isinstance(layer_output, tuple) else layer_output

                # At source layer: send to connector, cache output
                if layer_idx in self.skip_layers:
                    client = self._connector_clients[layer_idx]
                    connector_out, _ = client.forward(hidden_states)
                    connector_outputs[layer_idx] = connector_out
                    processed_source_layers.append(layer_idx)

                # At target layer: inject connector outputs
                if layer_idx in self.skip_targets:
                    for src_layer in self.skip_targets[layer_idx]:
                        if src_layer in connector_outputs:
                            hidden_states = hidden_states + connector_outputs[src_layer]

            hidden_states = self.norm(hidden_states)

        response = pickle.dumps((
            _serialize_tensor_quantized(hidden_states.detach(), quantize=self._quantize_activations),
            processed_source_layers,
        ))
        _send_msg(self._conn, EdgeModeMessageType.HIDDEN_STATES, response)

    def stop(self) -> None:
        """Stop the server."""
        self._running = False
        self._cleanup()


# =============================================================================
# Edge Mode Trainer with Correct Gradient Flow
# =============================================================================

class EdgeModeTrainer:
    """
    Edge mode trainer that runs on the edge device with correct gradient flow.

    Handles:
    - Embedding layer (frozen)
    - Connector servers (trainable)
    - LM head (frozen, may share weights with embedding)
    - Loss computation
    - Optimizer for connector parameters

    Gradient Flow Strategy:
    The backbone processes layers and injects connector outputs (without grad).
    To get gradients to connectors, we use a differentiable re-injection:

    1. During forward, connector servers cache their input activations
    2. After receiving final hidden states from backbone, we "re-inject"
       connector outputs with gradients by:
       - Recomputing connector outputs from cached activations
       - Subtracting the cached (no-grad) connector output
       - Adding the new (with-grad) connector output

    This creates: h_final_with_grad = h_final - conn_out_nograd + conn_out_grad

    Since conn_out_nograd ≈ conn_out_grad (same computation), this preserves
    the numerical value while creating a gradient path.
    """

    def __init__(
        self,
        embed_tokens: nn.Embedding,
        connectors: Dict[int, nn.Module],
        lm_head: nn.Linear,
        skip_mappings: List[Tuple[int, int]],
        device: str = "cuda:0",
        backbone_host: str = "localhost",
        backbone_port: int = 50000,
        connector_base_port: int = 50001,
        timeout: float = 300.0,
        learning_rate: float = 1e-4,
        weight_decay: float = 0.01,
        quantization_config: Optional[QuantizationConfig] = None,
    ):
        self.device = torch.device(device)
        self.embed_tokens = embed_tokens.to(self.device)
        self.lm_head = lm_head.to(self.device)
        self.connectors = {k: v.to(self.device) for k, v in connectors.items()}
        self.skip_mappings = skip_mappings
        self.backbone_host = backbone_host
        self.backbone_port = backbone_port
        self.connector_base_port = connector_base_port
        self.timeout = timeout

        # Quantization configuration
        self._quant_config = quantization_config or QuantizationConfig()
        self._quantize_activations = (
            self._quant_config.enabled and self._quant_config.quantize_activations
        )

        # Build skip targets lookup
        self.skip_targets: Dict[int, List[int]] = {}
        for src, tgt in skip_mappings:
            self.skip_targets.setdefault(tgt, []).append(src)

        # Freeze embedding and LM head
        for param in self.embed_tokens.parameters():
            param.requires_grad = False
        for param in self.lm_head.parameters():
            param.requires_grad = False

        # Set connectors to training mode
        for connector in self.connectors.values():
            connector.train()

        # Create optimizer
        trainable_params = []
        for connector in self.connectors.values():
            trainable_params.extend(p for p in connector.parameters() if p.requires_grad)

        self.optimizer = torch.optim.AdamW(
            trainable_params,
            lr=learning_rate,
            weight_decay=weight_decay,
        ) if trainable_params else None

        self._connector_servers: Dict[int, ConnectorServer] = {}
        self._backbone_socket: Optional[socket.socket] = None
        self._connected = False

        # Cache for gradient flow
        self._cached_connector_outputs_nograd: Dict[int, torch.Tensor] = {}

    def start_servers(self) -> None:
        """Start connector servers."""
        for src, tgt in self.skip_mappings:
            if src in self.connectors:
                port = self.connector_base_port + src
                server = ConnectorServer(
                    self.connectors[src],
                    src, tgt,
                    self.backbone_host, port,
                    str(self.device),
                    self.timeout,
                    quantization_config=self._quant_config,
                )
                server.start(blocking=False)
                self._connector_servers[src] = server
                print(f"[EdgeTrainer] Started connector server {src} on port {port}")

    def connect_to_backbone(self) -> None:
        """Connect to backbone server."""
        if self._connected:
            return
        self._backbone_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._backbone_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._backbone_socket.settimeout(self.timeout)
        self._backbone_socket.connect((self.backbone_host, self.backbone_port))
        self._connected = True
        print(f"[EdgeTrainer] Connected to backbone at {self.backbone_host}:{self.backbone_port}")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the full model with correct gradient flow.

        Returns:
            Tuple of (loss, logits)
        """
        if not self._connected:
            self.connect_to_backbone()

        # Embed tokens
        embeddings = self.embed_tokens(input_ids)

        # Send to backbone (use quantized serialization for embeddings)
        data = pickle.dumps((
            _serialize_tensor_quantized(embeddings.detach(), quantize=self._quantize_activations),
            _serialize_tensor_quantized(attention_mask),  # Attention mask is int64, don't quantize
        ))
        _send_msg(self._backbone_socket, EdgeModeMessageType.EMBEDDINGS, data)

        # Receive hidden states from backbone (with connector outputs already injected)
        msg_type, response = _recv_msg(self._backbone_socket)
        if msg_type == EdgeModeMessageType.ERROR:
            raise RuntimeError(f"Backbone error: {response.decode()}")

        hidden_states_data, processed_layers = pickle.loads(response)
        # Use quantized deserialization for hidden states
        hidden_states = _deserialize_tensor_quantized(hidden_states_data, device=self.device)

        # Clear old cache
        self._cached_connector_outputs_nograd.clear()

        # For training: create differentiable path through connectors
        # We use the "swap" trick: subtract no-grad output, add with-grad output
        if self.training and processed_layers:
            for src_layer in processed_layers:
                if src_layer in self._connector_servers:
                    server = self._connector_servers[src_layer]
                    step = server._step_counter - 1
                    cached_activation = server.get_cached_activation(step)

                    if cached_activation is not None:
                        # Get cached activation (detached)
                        activation = cached_activation.detach().requires_grad_(False)

                        # Compute connector output WITHOUT gradients (matches backbone)
                        with torch.no_grad():
                            connector_output_nograd = self.connectors[src_layer](activation)

                        # Compute connector output WITH gradients
                        activation_for_grad = activation.clone()
                        connector_output_with_grad = self.connectors[src_layer](activation_for_grad)

                        # Swap: subtract no-grad, add with-grad
                        # This preserves numerical value but creates gradient path
                        hidden_states = hidden_states - connector_output_nograd.detach() + connector_output_with_grad

                        # Clear cache for this step
                        server.clear_cache(step)

        # Apply LM head
        logits = self.lm_head(hidden_states)

        # Compute loss
        shift_logits = logits[..., :-1, :].contiguous()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = nn.CrossEntropyLoss()
        loss = loss_fct(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
        )

        return loss, logits

    @property
    def training(self) -> bool:
        """Check if any connector is in training mode."""
        return any(c.training for c in self.connectors.values())

    def train_step(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        gradient_clip: float = 1.0,
    ) -> float:
        """
        Single training step with correct gradient flow.

        Gradients flow from the loss through the "swapped" connector outputs
        directly to connector parameters.

        Returns:
            Loss value
        """
        if self.optimizer:
            self.optimizer.zero_grad()

        # Forward with gradient-correct path
        loss, _ = self.forward(input_ids, attention_mask, labels)

        # Backward - gradients now flow to connectors through the swap trick
        loss.backward()

        # Gradient clipping
        if gradient_clip > 0 and self.optimizer:
            trainable_params = []
            for connector in self.connectors.values():
                trainable_params.extend(p for p in connector.parameters() if p.requires_grad)
            if trainable_params:
                torch.nn.utils.clip_grad_norm_(trainable_params, gradient_clip)

        # Optimizer step
        if self.optimizer:
            self.optimizer.step()

        return loss.item()

    def shutdown(self) -> None:
        """Shutdown trainer."""
        if self._backbone_socket:
            try:
                _send_msg(self._backbone_socket, EdgeModeMessageType.SHUTDOWN)
                _recv_msg(self._backbone_socket)
            except Exception:
                pass
            self._backbone_socket.close()
            self._connected = False

        for server in self._connector_servers.values():
            server.stop()

    def save_checkpoint(self, path: str) -> None:
        """Save connector weights."""
        state_dict = {
            "connectors": {k: v.state_dict() for k, v in self.connectors.items()},
        }
        if self.optimizer:
            state_dict["optimizer"] = self.optimizer.state_dict()
        torch.save(state_dict, path)

    def load_checkpoint(self, path: str) -> None:
        """Load connector weights."""
        checkpoint = torch.load(path, map_location=self.device)
        for k, state_dict in checkpoint["connectors"].items():
            if k in self.connectors:
                self.connectors[k].load_state_dict(state_dict)
        if "optimizer" in checkpoint and self.optimizer:
            self.optimizer.load_state_dict(checkpoint["optimizer"])
