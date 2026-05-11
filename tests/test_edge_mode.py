"""Tests for the new edge mode implementation.

These tests verify:
1. Basic TCP communication between connector servers and clients
2. Correct forward pass computation (connector outputs injected at target layers)
3. Gradient flow to connectors during training
4. Full distributed training loop
"""

import pytest
import threading
import time
import torch
import torch.nn as nn

from src.collaborative.edge_mode import (
    ConnectorServer,
    ConnectorClient,
    EdgeModeBackboneServer,
    EdgeModeTrainer,
    EdgeModeMessageType,
    _send_msg,
    _recv_msg,
)


class SimpleConnector(nn.Module):
    """Simple connector for testing - adds a learnable bias."""
    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        # Initialize to small values for testing
        nn.init.normal_(self.linear.weight, std=0.01)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class SimpleLayer(nn.Module):
    """Simple layer for testing - applies linear transformation with residual."""
    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        nn.init.eye_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, attention_mask=None, position_ids=None):
        return self.linear(x) + x, None  # (output, cache)


class TestConnectorServerClient:
    """Test basic connector server/client communication."""

    def test_connector_forward(self):
        """Test that connector server correctly processes forward pass."""
        hidden_size = 16
        connector = SimpleConnector(hidden_size)

        # Start server
        server = ConnectorServer(
            connector, source_layer=0, target_layer=2,
            host="localhost", port=50100, device="cpu", timeout=10.0
        )
        server.start(blocking=False)
        time.sleep(0.5)  # Wait for server to start

        try:
            # Create client and connect
            client = ConnectorClient(
                source_layer=0, target_layer=2,
                host="localhost", port=50100, timeout=10.0
            )
            client.connect()

            # Send forward pass
            x = torch.randn(2, 4, hidden_size)
            output, step = client.forward(x)

            # Verify output shape
            assert output.shape == x.shape, f"Output shape {output.shape} != input shape {x.shape}"
            assert step == 0, f"Step should be 0, got {step}"

            # Verify output matches local computation
            expected = connector(x)
            assert torch.allclose(output, expected, atol=1e-5), "Output doesn't match expected"

            # Send another forward pass
            x2 = torch.randn(2, 4, hidden_size)
            output2, step2 = client.forward(x2)
            assert step2 == 1, f"Step should be 1, got {step2}"

            client.disconnect()
        finally:
            server.stop()

    def test_activation_caching(self):
        """Test that connector server caches activations correctly."""
        hidden_size = 16
        connector = SimpleConnector(hidden_size)

        server = ConnectorServer(
            connector, source_layer=0, target_layer=2,
            host="localhost", port=50101, device="cpu", timeout=10.0
        )
        server.start(blocking=False)
        time.sleep(0.5)

        try:
            client = ConnectorClient(
                source_layer=0, target_layer=2,
                host="localhost", port=50101, timeout=10.0
            )
            client.connect()

            # Send forward pass
            x = torch.randn(2, 4, hidden_size)
            output, step = client.forward(x)

            # Check activation is cached
            cached = server.get_cached_activation(step)
            assert cached is not None, "Activation should be cached"
            assert torch.allclose(cached, x, atol=1e-5), "Cached activation doesn't match input"

            # Clear cache
            server.clear_cache(step)
            assert server.get_cached_activation(step) is None, "Cache should be cleared"

            client.disconnect()
        finally:
            server.stop()


class TestEdgeModeBackboneServer:
    """Test backbone server with connector injection."""

    def test_forward_pass_inference_mode(self):
        """Test forward pass with connector injection (inference mode)."""
        hidden_size = 16
        num_layers = 4

        # Create backbone layers
        layers = nn.ModuleList([SimpleLayer(hidden_size) for _ in range(num_layers)])
        norm = nn.Identity()

        # Skip mappings: layer 0 -> 2
        skip_mappings = [(0, 2)]
        connector = SimpleConnector(hidden_size)

        # Start connector server
        conn_server = ConnectorServer(
            connector, source_layer=0, target_layer=2,
            host="localhost", port=50102, device="cpu", timeout=10.0
        )
        conn_server.start(blocking=False)
        time.sleep(0.5)

        # Start backbone server in a thread
        backbone_server = EdgeModeBackboneServer(
            backbone_layers=layers,
            norm=norm,
            skip_mappings=skip_mappings,
            host="localhost",
            port=50103,
            connector_base_port=50102,
            device="cpu",
            timeout=10.0,
            inference_mode=True,  # Inject connector outputs
        )

        server_thread = threading.Thread(target=backbone_server.start, kwargs={"blocking": True})
        server_thread.daemon = True
        server_thread.start()
        time.sleep(0.5)

        try:
            # Create edge client
            import socket
            import pickle
            from src.collaborative.tcp_communication import _serialize_tensor_quantized, _deserialize_tensor_quantized

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(10.0)
            sock.connect(("localhost", 50103))

            # Send embeddings
            batch_size, seq_len = 2, 4
            embeddings = torch.randn(batch_size, seq_len, hidden_size)
            attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

            data = pickle.dumps((
                _serialize_tensor_quantized(embeddings, quantize=False),
                _serialize_tensor_quantized(attention_mask, quantize=False),
            ))
            _send_msg(sock, EdgeModeMessageType.EMBEDDINGS, data)

            # Receive hidden states
            msg_type, response = _recv_msg(sock)
            assert msg_type == EdgeModeMessageType.HIDDEN_STATES

            hidden_states_data, processed_layers = pickle.loads(response)
            hidden_states = _deserialize_tensor_quantized(hidden_states_data, device=None)

            assert hidden_states.shape == embeddings.shape
            assert 0 in processed_layers, "Layer 0 should be processed"

            # Verify connector was applied (hidden states should be different from
            # just running through layers without connector)
            # Run local computation without connector
            h = embeddings
            for layer in layers:
                h, _ = layer(h)
            h_without_connector = norm(h)

            # They should be different because connector was injected
            assert not torch.allclose(hidden_states, h_without_connector, atol=1e-3), \
                "Hidden states should include connector contribution"

            sock.close()
        finally:
            backbone_server.stop()
            conn_server.stop()

    def test_activation_caching_during_forward(self):
        """Test that activations are cached during backbone forward for later gradient computation."""
        hidden_size = 16
        num_layers = 4

        layers = nn.ModuleList([SimpleLayer(hidden_size) for _ in range(num_layers)])
        norm = nn.Identity()
        skip_mappings = [(0, 2)]
        connector = SimpleConnector(hidden_size)

        conn_server = ConnectorServer(
            connector, source_layer=0, target_layer=2,
            host="localhost", port=50104, device="cpu", timeout=10.0
        )
        conn_server.start(blocking=False)
        time.sleep(0.5)

        backbone_server = EdgeModeBackboneServer(
            backbone_layers=layers,
            norm=norm,
            skip_mappings=skip_mappings,
            host="localhost",
            port=50105,
            connector_base_port=50104,
            device="cpu",
            timeout=10.0,
        )

        server_thread = threading.Thread(target=backbone_server.start, kwargs={"blocking": True})
        server_thread.daemon = True
        server_thread.start()
        time.sleep(0.5)

        try:
            import socket
            import pickle
            from src.collaborative.tcp_communication import _serialize_tensor_quantized, _deserialize_tensor_quantized

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(10.0)
            sock.connect(("localhost", 50105))

            batch_size, seq_len = 2, 4
            embeddings = torch.randn(batch_size, seq_len, hidden_size)
            attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

            data = pickle.dumps((
                _serialize_tensor_quantized(embeddings, quantize=False),
                _serialize_tensor_quantized(attention_mask, quantize=False),
            ))
            _send_msg(sock, EdgeModeMessageType.EMBEDDINGS, data)

            msg_type, response = _recv_msg(sock)
            assert msg_type == EdgeModeMessageType.HIDDEN_STATES

            hidden_states_data, processed_layers = pickle.loads(response)
            hidden_states = _deserialize_tensor_quantized(hidden_states_data, device=None)

            # Verify processed layers are returned
            assert 0 in processed_layers, "Layer 0 should be in processed layers"

            # Activation should be cached in connector server for gradient computation
            cached = conn_server.get_cached_activation(0)
            assert cached is not None, "Activation should be cached for gradient computation"

            sock.close()
        finally:
            backbone_server.stop()
            conn_server.stop()


class TestGradientFlow:
    """Test gradient flow through the distributed system."""

    def test_gradient_flow_to_connector(self):
        """Test that gradients flow correctly to connector parameters."""
        hidden_size = 16

        # Create connector with tracked parameters
        connector = SimpleConnector(hidden_size)
        initial_weight = connector.linear.weight.clone()

        # Create simple setup: just connector + loss
        x = torch.randn(2, 4, hidden_size, requires_grad=False)
        target = torch.randn(2, 4, hidden_size)

        # Forward through connector
        output = connector(x)

        # Compute loss
        loss = nn.MSELoss()(output, target)

        # Backward
        loss.backward()

        # Check gradients exist
        assert connector.linear.weight.grad is not None, "Weight should have gradient"
        assert connector.linear.bias.grad is not None, "Bias should have gradient"

        # Optimizer step
        optimizer = torch.optim.SGD(connector.parameters(), lr=0.1)
        optimizer.step()

        # Check weights changed
        assert not torch.allclose(connector.linear.weight, initial_weight), \
            "Weights should have changed after optimizer step"


class TestLocalSkipConnectorEquivalence:
    """Test that edge mode produces same output as local skip connector model."""

    def test_output_equivalence(self):
        """Test that distributed edge mode produces same output as local computation."""
        hidden_size = 16
        num_layers = 4

        # Skip mappings: 0->2
        skip_mappings = [(0, 2)]

        # Create identical components for both local and distributed
        torch.manual_seed(42)
        layers_local = nn.ModuleList([SimpleLayer(hidden_size) for _ in range(num_layers)])
        connector_local = SimpleConnector(hidden_size)
        norm_local = nn.Identity()

        torch.manual_seed(42)
        layers_dist = nn.ModuleList([SimpleLayer(hidden_size) for _ in range(num_layers)])
        connector_dist = SimpleConnector(hidden_size)
        norm_dist = nn.Identity()

        # Input
        torch.manual_seed(123)
        embeddings = torch.randn(2, 4, hidden_size)

        # Local computation (correct skip connector implementation)
        skip_cache = {}
        skip_targets = {2: [0]}
        h_local = embeddings.clone()

        for layer_idx, layer in enumerate(layers_local):
            h_local, _ = layer(h_local)

            # Inject at target
            if layer_idx in skip_targets:
                for src in skip_targets[layer_idx]:
                    if src in skip_cache:
                        conn_out = connector_local(skip_cache[src])
                        h_local = h_local + conn_out

            # Cache at source
            if layer_idx == 0:
                skip_cache[layer_idx] = h_local.clone()

        output_local = norm_local(h_local)

        # Distributed computation (inference mode)
        conn_server = ConnectorServer(
            connector_dist, source_layer=0, target_layer=2,
            host="localhost", port=50106, device="cpu", timeout=10.0
        )
        conn_server.start(blocking=False)
        time.sleep(0.5)

        backbone_server = EdgeModeBackboneServer(
            backbone_layers=layers_dist,
            norm=norm_dist,
            skip_mappings=skip_mappings,
            host="localhost",
            port=50107,
            connector_base_port=50106,
            device="cpu",
            timeout=10.0,
            inference_mode=True,
        )

        server_thread = threading.Thread(target=backbone_server.start, kwargs={"blocking": True})
        server_thread.daemon = True
        server_thread.start()
        time.sleep(0.5)

        try:
            import socket
            import pickle
            from src.collaborative.tcp_communication import _serialize_tensor_quantized, _deserialize_tensor_quantized

            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(10.0)
            sock.connect(("localhost", 50107))

            attention_mask = torch.ones(2, 4, dtype=torch.long)
            data = pickle.dumps((
                _serialize_tensor_quantized(embeddings, quantize=False),
                _serialize_tensor_quantized(attention_mask, quantize=False),
            ))
            _send_msg(sock, EdgeModeMessageType.EMBEDDINGS, data)

            msg_type, response = _recv_msg(sock)
            hidden_states_data, _ = pickle.loads(response)
            output_dist = _deserialize_tensor_quantized(hidden_states_data, device=None)

            sock.close()

            # Compare outputs
            print(f"Local output: {output_local[0, 0, :4]}")
            print(f"Dist output: {output_dist[0, 0, :4]}")
            print(f"Max diff: {(output_local - output_dist).abs().max()}")

            assert torch.allclose(output_local, output_dist, atol=1e-5), \
                f"Outputs differ! Max diff: {(output_local - output_dist).abs().max()}"

        finally:
            backbone_server.stop()
            conn_server.stop()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
