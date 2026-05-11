"""Tests for distributed training with TCP communication.

These tests verify:
1. Message protocol (serialization, message types)
2. TrainingEdgeServer (forward + backward handling)
3. TrainingEdgeClient (persistent connection, communication)
4. DistributedConnectorFunction (gradient flow through TCP)
5. DistributedConnector (nn.Module wrapper)
6. MultiConnectorTrainingServer (multiple connectors)
7. End-to-end training integration
"""

import pickle
import pytest
import threading
import time
import random
import torch
import torch.nn as nn

from src.collaborative.distributed_training import (
    MessageType,
    TrainingMetrics,
    TrainingEdgeServer,
    TrainingEdgeClient,
    DistributedConnectorFunction,
    DistributedConnector,
    MultiConnectorTrainingServer,
    _send_message,
    _recv_message,
)
from src.collaborative.tcp_communication import (
    TCPConfig,
    _serialize_tensor,
    _deserialize_tensor,
)


# Thread-safe port counter to avoid conflicts between tests
_port_counter = random.randint(56000, 60000)
_port_lock = threading.Lock()


def get_unique_port(count: int = 1) -> int:
    """Get unique port(s) for a test. Thread-safe to avoid port conflicts."""
    global _port_counter
    with _port_lock:
        port = _port_counter
        _port_counter += count + 10  # Leave gaps to avoid conflicts
        return port


class SimpleConnector(nn.Module):
    """Simple connector for testing."""

    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        # Initialize with small, non-zero weights for gradient testing
        nn.init.normal_(self.linear.weight, std=0.1)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class ScaledConnector(nn.Module):
    """Connector that scales input by a learnable factor."""

    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale


class TestMessageType:
    """Test MessageType enum."""

    def test_message_types_exist(self):
        """Verify all required message types exist."""
        assert MessageType.FORWARD_ACTIVATIONS == 1
        assert MessageType.FORWARD_OUTPUT == 2
        assert MessageType.BACKWARD_GRAD_OUTPUT == 3
        assert MessageType.BACKWARD_GRAD_INPUT == 4
        assert MessageType.OPTIMIZER_STEP == 5
        assert MessageType.OPTIMIZER_DONE == 6
        assert MessageType.RESET_CACHE == 7
        assert MessageType.SHUTDOWN == 8
        assert MessageType.ERROR == 99

    def test_message_type_conversion(self):
        """Test conversion between int and MessageType."""
        for msg_type in MessageType:
            assert MessageType(msg_type.value) == msg_type


class TestTrainingMetrics:
    """Test TrainingMetrics dataclass."""

    def test_default_values(self):
        """Test default metric values."""
        metrics = TrainingMetrics()
        assert metrics.forward_send_ms == 0.0
        assert metrics.forward_recv_ms == 0.0
        assert metrics.forward_compute_ms == 0.0
        assert metrics.backward_send_ms == 0.0
        assert metrics.backward_recv_ms == 0.0
        assert metrics.backward_compute_ms == 0.0
        assert metrics.tensor_bytes_forward == 0
        assert metrics.tensor_bytes_backward == 0

    def test_total_network_time(self):
        """Test total network time calculation."""
        metrics = TrainingMetrics(
            forward_send_ms=10.0,
            forward_recv_ms=15.0,
            backward_send_ms=12.0,
            backward_recv_ms=18.0,
        )
        assert metrics.total_network_ms == 55.0

    def test_total_compute_time(self):
        """Test total compute time calculation."""
        metrics = TrainingMetrics(
            forward_compute_ms=20.0,
            backward_compute_ms=30.0,
        )
        assert metrics.total_compute_ms == 50.0


class TestMessageProtocol:
    """Test low-level message protocol."""

    def test_send_recv_message_no_data(self):
        """Test sending/receiving message without data."""
        import socket
        import io

        # Create socket pair for testing
        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        port = get_unique_port()
        server_sock.bind(("localhost", port))
        server_sock.listen(1)

        client_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

        try:
            # Connect in background
            def connect():
                client_sock.connect(("localhost", port))

            t = threading.Thread(target=connect)
            t.start()

            conn, _ = server_sock.accept()
            t.join()

            # Send message without data
            _send_message(client_sock, MessageType.OPTIMIZER_STEP)

            # Receive message
            msg_type, data = _recv_message(conn)
            assert msg_type == MessageType.OPTIMIZER_STEP
            assert data is None

        finally:
            client_sock.close()
            conn.close()
            server_sock.close()

    def test_send_recv_message_with_data(self):
        """Test sending/receiving message with data."""
        import socket

        server_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        port = get_unique_port()
        server_sock.bind(("localhost", port))
        server_sock.listen(1)

        client_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)

        try:
            def connect():
                client_sock.connect(("localhost", port))

            t = threading.Thread(target=connect)
            t.start()

            conn, _ = server_sock.accept()
            t.join()

            # Create test tensor and serialize
            tensor = torch.randn(2, 3, 4)
            tensor_data = _serialize_tensor(tensor)

            # Send forward activations
            _send_message(client_sock, MessageType.FORWARD_ACTIVATIONS, tensor_data)

            # Receive
            msg_type, data = _recv_message(conn)
            assert msg_type == MessageType.FORWARD_ACTIVATIONS
            assert data is not None

            # Verify tensor
            restored = _deserialize_tensor(data)
            assert torch.allclose(tensor, restored)

        finally:
            client_sock.close()
            conn.close()
            server_sock.close()


class TestTrainingEdgeServer:
    """Test TrainingEdgeServer."""

    @pytest.fixture
    def connector(self):
        """Create test connector."""
        return SimpleConnector(hidden_size=64)

    @pytest.fixture
    def tcp_config(self):
        """Create TCP config with unique port."""
        return TCPConfig(
            host="localhost",
            port=get_unique_port(),
            timeout=10.0,
        )

    def test_server_starts_and_stops(self, connector, tcp_config):
        """Test server lifecycle."""
        server = TrainingEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.3)
            assert server._running
        finally:
            server.stop()
            assert not server._running

    def test_server_creates_default_optimizer(self, connector, tcp_config):
        """Test that server creates optimizer if not provided."""
        server = TrainingEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )

        assert server.optimizer is not None
        assert isinstance(server.optimizer, torch.optim.AdamW)

    def test_server_uses_provided_optimizer(self, connector, tcp_config):
        """Test that server uses provided optimizer."""
        optimizer = torch.optim.SGD(connector.parameters(), lr=0.01)

        server = TrainingEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
            optimizer=optimizer,
        )

        assert server.optimizer is optimizer


class TestTrainingEdgeClient:
    """Test TrainingEdgeClient."""

    @pytest.fixture
    def connector(self):
        """Create test connector."""
        return SimpleConnector(hidden_size=64)

    @pytest.fixture
    def tcp_config(self):
        """Create TCP config with unique port."""
        return TCPConfig(
            host="localhost",
            port=get_unique_port(),
            timeout=10.0,
        )

    def test_client_connect_disconnect(self, connector, tcp_config):
        """Test client connection lifecycle."""
        server = TrainingEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(
                config=tcp_config,
                source_layer=0,
                target_layer=2,
            )

            client.connect()
            assert client._connected

            client.disconnect()
            assert not client._connected

        finally:
            server.stop()

    def test_forward_pass(self, connector, tcp_config):
        """Test forward pass through client-server."""
        server = TrainingEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(
                config=tcp_config,
                source_layer=0,
                target_layer=2,
            )
            client.connect()

            # Send forward pass
            activations = torch.randn(2, 4, 64)
            output, step_counter = client.send_forward(activations)

            # Verify output
            assert output.shape == activations.shape
            assert step_counter == 0  # First step

            # Send another forward
            output2, step_counter2 = client.send_forward(activations)
            # Note: step_counter increments after backward, not forward
            # But each forward gets a unique counter for cache lookup

        finally:
            client.disconnect()
            server.stop()

    def test_backward_pass(self, connector, tcp_config):
        """Test backward pass through client-server."""
        server = TrainingEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(
                config=tcp_config,
                source_layer=0,
                target_layer=2,
            )
            client.connect()

            # Forward pass
            activations = torch.randn(2, 4, 64)
            output, step_counter = client.send_forward(activations)

            # Backward pass
            grad_output = torch.randn_like(output)
            grad_input = client.send_backward(grad_output, step_counter)

            # Verify grad_input
            assert grad_input.shape == activations.shape

        finally:
            client.disconnect()
            server.stop()

    def test_optimizer_step(self, connector, tcp_config):
        """Test optimizer step command."""
        server = TrainingEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(
                config=tcp_config,
                source_layer=0,
                target_layer=2,
            )
            client.connect()

            # Forward + backward to accumulate gradients
            activations = torch.randn(2, 4, 64)
            output, step_counter = client.send_forward(activations)
            grad_output = torch.ones_like(output)
            client.send_backward(grad_output, step_counter)

            # Store original weights
            original_weight = connector.linear.weight.clone()

            # Trigger optimizer step
            client.send_optimizer_step()

            # Weights should have changed
            assert not torch.allclose(connector.linear.weight, original_weight)

        finally:
            client.disconnect()
            server.stop()

    def test_added_latency_forward(self, connector):
        """Test that added latency is applied during forward pass."""
        config_with_latency = TCPConfig(
            host="localhost",
            port=get_unique_port(),
            added_latency_ms=100.0,
            timeout=10.0,
        )

        server = TrainingEdgeServer(
            connector=connector,
            config=config_with_latency,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(
                config=config_with_latency,
                source_layer=0,
                target_layer=2,
            )
            client.connect()

            activations = torch.randn(2, 4, 64)

            start_time = time.perf_counter()
            output, step_counter = client.send_forward(activations)
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            # Should take at least the added latency (100ms total: 50ms before, 50ms after)
            assert elapsed_ms >= 90.0, f"Expected >= 90ms, got {elapsed_ms:.1f}ms"
            assert output.shape == activations.shape

        finally:
            client.disconnect()
            server.stop()

    def test_added_latency_backward(self, connector):
        """Test that added latency is applied during backward pass."""
        config_with_latency = TCPConfig(
            host="localhost",
            port=get_unique_port(),
            added_latency_ms=100.0,
            timeout=10.0,
        )

        server = TrainingEdgeServer(
            connector=connector,
            config=config_with_latency,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(
                config=config_with_latency,
                source_layer=0,
                target_layer=2,
            )
            client.connect()

            # First do forward pass
            activations = torch.randn(2, 4, 64)
            output, step_counter = client.send_forward(activations)

            # Measure backward pass time
            grad_output = torch.randn_like(output)
            start_time = time.perf_counter()
            grad_input = client.send_backward(grad_output, step_counter)
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            # Should take at least the added latency (100ms total: 50ms before, 50ms after)
            assert elapsed_ms >= 90.0, f"Expected >= 90ms, got {elapsed_ms:.1f}ms"
            assert grad_input.shape == activations.shape

        finally:
            client.disconnect()
            server.stop()

    def test_no_latency_by_default(self, connector, tcp_config):
        """Test that no latency is added by default (added_latency_ms=0)."""
        # tcp_config has added_latency_ms=0 by default
        assert tcp_config.added_latency_ms == 0.0

        server = TrainingEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(
                config=tcp_config,
                source_layer=0,
                target_layer=2,
            )
            client.connect()

            activations = torch.randn(2, 4, 64)

            start_time = time.perf_counter()
            output, step_counter = client.send_forward(activations)
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            # Should be fast (well under 100ms) without added latency
            assert elapsed_ms < 100.0, f"Expected < 100ms, got {elapsed_ms:.1f}ms"

        finally:
            client.disconnect()
            server.stop()


class TestDistributedConnectorFunction:
    """Test DistributedConnectorFunction autograd integration."""

    @pytest.fixture
    def connector(self):
        """Create test connector."""
        return SimpleConnector(hidden_size=64)

    @pytest.fixture
    def tcp_config(self):
        """Create TCP config with unique port."""
        return TCPConfig(
            host="localhost",
            port=get_unique_port(),
            timeout=10.0,
        )

    def test_forward_returns_tensor(self, connector, tcp_config):
        """Test that forward returns a proper tensor."""
        server = TrainingEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(
                config=tcp_config,
                source_layer=0,
                target_layer=2,
            )
            client.connect()

            activations = torch.randn(2, 4, 64, requires_grad=True)
            output = DistributedConnectorFunction.apply(
                activations, client, 0
            )

            assert output.shape == activations.shape
            assert output.requires_grad

        finally:
            client.disconnect()
            server.stop()

    def test_backward_computes_gradients(self, connector, tcp_config):
        """Test that backward computes gradients correctly."""
        server = TrainingEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(
                config=tcp_config,
                source_layer=0,
                target_layer=2,
            )
            client.connect()

            # Forward pass
            activations = torch.randn(2, 4, 64, requires_grad=True)
            output = DistributedConnectorFunction.apply(
                activations, client, 0
            )

            # Backward pass
            loss = output.sum()
            loss.backward()

            # Check gradients exist
            assert activations.grad is not None
            assert activations.grad.shape == activations.shape

        finally:
            client.disconnect()
            server.stop()

    def test_gradient_correctness(self, tcp_config):
        """Test that gradients match local computation."""
        # Use ScaledConnector for easy gradient verification
        connector = ScaledConnector(hidden_size=64)

        server = TrainingEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(
                config=tcp_config,
                source_layer=0,
                target_layer=2,
            )
            client.connect()

            # Compute distributed gradient
            activations = torch.randn(2, 4, 64, requires_grad=True)
            output = DistributedConnectorFunction.apply(
                activations, client, 0
            )
            loss = output.sum()
            loss.backward()

            distributed_grad = activations.grad.clone()

            # Compute local gradient for comparison
            local_connector = ScaledConnector(hidden_size=64)
            local_connector.scale.data = connector.scale.data.clone()

            local_input = activations.detach().clone().requires_grad_(True)
            local_output = local_connector(local_input)
            local_loss = local_output.sum()
            local_loss.backward()

            local_grad = local_input.grad

            # Gradients should match
            assert torch.allclose(distributed_grad, local_grad, atol=1e-5)

        finally:
            client.disconnect()
            server.stop()


class TestDistributedConnector:
    """Test DistributedConnector nn.Module wrapper."""

    @pytest.fixture
    def connector(self):
        """Create test connector."""
        return SimpleConnector(hidden_size=64)

    @pytest.fixture
    def tcp_config(self):
        """Create TCP config with unique port."""
        return TCPConfig(
            host="localhost",
            port=get_unique_port(),
            timeout=10.0,
        )

    def test_forward_as_module(self, connector, tcp_config):
        """Test using DistributedConnector as nn.Module."""
        server = TrainingEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(
                config=tcp_config,
                source_layer=0,
                target_layer=2,
            )
            client.connect()

            # Create module wrapper
            dist_connector = DistributedConnector(client, source_layer=0)

            # Use like normal module
            activations = torch.randn(2, 4, 64, requires_grad=True)
            output = dist_connector(activations)

            assert output.shape == activations.shape
            assert output.requires_grad

            # Backward
            loss = output.sum()
            loss.backward()
            assert activations.grad is not None

        finally:
            client.disconnect()
            server.stop()


class TestMultiConnectorTrainingServer:
    """Test MultiConnectorTrainingServer."""

    def test_multi_server_starts_and_stops(self):
        """Test multi-connector server lifecycle."""
        connectors = {
            0: SimpleConnector(hidden_size=64),
            2: SimpleConnector(hidden_size=64),
        }
        base_port = get_unique_port(count=10)

        server = MultiConnectorTrainingServer(
            connectors=connectors,
            base_port=base_port,
            host="localhost",
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(1.0)
            assert server._running
            assert len(server._servers) == 2
        finally:
            server.stop()
            assert not server._running

    def test_multi_server_shared_optimizer(self):
        """Test that multi-server uses shared optimizer."""
        connectors = {
            0: SimpleConnector(hidden_size=64),
            2: SimpleConnector(hidden_size=64),
        }
        base_port = get_unique_port(count=10)

        server = MultiConnectorTrainingServer(
            connectors=connectors,
            base_port=base_port,
            host="localhost",
            device="cpu",
        )

        # All parameters should be in optimizer
        optimizer_params = list(server.optimizer.param_groups[0]["params"])
        total_params = sum(
            len(list(c.parameters())) for c in connectors.values()
        )
        assert len(optimizer_params) == total_params

    def test_multi_server_communication(self):
        """Test communication with multiple connectors."""
        connectors = {
            0: SimpleConnector(hidden_size=64),
            2: SimpleConnector(hidden_size=64),
        }
        base_port = get_unique_port(count=10)

        server = MultiConnectorTrainingServer(
            connectors=connectors,
            base_port=base_port,
            host="localhost",
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(1.0)

            # Connect to each connector
            clients = {}
            for source_layer in [0, 2]:
                config = TCPConfig(
                    host="localhost",
                    port=base_port + source_layer,
                    timeout=10.0,
                )
                client = TrainingEdgeClient(config, source_layer, source_layer + 2)
                client.connect()
                clients[source_layer] = client

            # Forward through each
            for source_layer, client in clients.items():
                activations = torch.randn(2, 4, 64)
                output, step = client.send_forward(activations)
                assert output.shape == activations.shape

            # Cleanup
            for client in clients.values():
                client.disconnect()

        finally:
            server.stop()

    def test_checkpoint_save_load(self):
        """Test saving and loading checkpoints."""
        import tempfile
        import os

        connectors = {
            0: SimpleConnector(hidden_size=64),
            2: SimpleConnector(hidden_size=64),
        }
        base_port = get_unique_port(count=10)

        server = MultiConnectorTrainingServer(
            connectors=connectors,
            base_port=base_port,
            host="localhost",
            device="cpu",
        )

        # Store original weights
        original_weights = {
            layer: c.linear.weight.clone()
            for layer, c in connectors.items()
        }

        # Save checkpoint
        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "checkpoint.pt")
            server.save_checkpoint(ckpt_path)

            # Modify weights
            for c in connectors.values():
                c.linear.weight.data.fill_(0.0)

            # Load checkpoint
            server.load_checkpoint(ckpt_path)

            # Verify weights restored
            for layer, c in connectors.items():
                assert torch.allclose(c.linear.weight, original_weights[layer])


class TestEndToEndTraining:
    """End-to-end integration tests for distributed training."""

    def test_full_training_step(self):
        """Test a complete training step with forward, backward, optimizer."""
        connector = SimpleConnector(hidden_size=64)
        port = get_unique_port()
        config = TCPConfig(host="localhost", port=port, timeout=10.0)

        server = TrainingEdgeServer(
            connector=connector,
            config=config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            # Initial weights
            original_weight = connector.linear.weight.clone()

            # Forward pass
            activations = torch.randn(2, 4, 64, requires_grad=True)
            output, step = client.send_forward(activations)

            # Backward pass
            grad_output = torch.ones_like(output)
            grad_input = client.send_backward(grad_output, step)

            # Optimizer step
            client.send_optimizer_step()

            # Weights should have changed
            assert not torch.allclose(
                connector.linear.weight, original_weight, atol=1e-6
            )

        finally:
            client.disconnect()
            server.stop()

    def test_multiple_training_steps(self):
        """Test multiple consecutive training steps."""
        connector = SimpleConnector(hidden_size=64)
        port = get_unique_port()
        config = TCPConfig(host="localhost", port=port, timeout=10.0)

        server = TrainingEdgeServer(
            connector=connector,
            config=config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            # Run multiple training steps
            for i in range(3):
                # Forward
                activations = torch.randn(2, 4, 64)
                output, step = client.send_forward(activations)

                # Backward
                grad_output = torch.ones_like(output)
                client.send_backward(grad_output, step)

                # Optimizer step
                client.send_optimizer_step()

            # Verify metrics were tracked
            metrics = server.get_metrics()
            assert len(metrics) == 3

        finally:
            client.disconnect()
            server.stop()

    def test_gradient_accumulation(self):
        """Test gradient accumulation across multiple forward-backward passes."""
        connector = SimpleConnector(hidden_size=64)
        port = get_unique_port()
        config = TCPConfig(host="localhost", port=port, timeout=10.0)

        server = TrainingEdgeServer(
            connector=connector,
            config=config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            # Store original weights
            original_weight = connector.linear.weight.clone()

            # Accumulate gradients over 3 forward-backward passes
            for i in range(3):
                activations = torch.randn(2, 4, 64)
                output, step = client.send_forward(activations)
                grad_output = torch.ones_like(output)
                client.send_backward(grad_output, step)

            # Weights unchanged (no optimizer step yet)
            assert torch.allclose(connector.linear.weight, original_weight)

            # Now do optimizer step
            client.send_optimizer_step()

            # Weights should have changed
            assert not torch.allclose(
                connector.linear.weight, original_weight, atol=1e-6
            )

        finally:
            client.disconnect()
            server.stop()

    def test_distributed_connector_in_model(self):
        """Test using DistributedConnector as part of a larger model."""
        connector = SimpleConnector(hidden_size=64)
        port = get_unique_port()
        config = TCPConfig(host="localhost", port=port, timeout=10.0)

        server = TrainingEdgeServer(
            connector=connector,
            config=config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            # Create a model that uses the distributed connector
            class ModelWithDistributedConnector(nn.Module):
                def __init__(self, dist_connector):
                    super().__init__()
                    self.pre = nn.Linear(64, 64)
                    self.connector = dist_connector
                    self.post = nn.Linear(64, 64)

                def forward(self, x):
                    x = self.pre(x)
                    x = x + self.connector(x)  # Skip connection
                    x = self.post(x)
                    return x

            dist_connector = DistributedConnector(client, source_layer=0)
            model = ModelWithDistributedConnector(dist_connector)

            # Forward pass
            input_data = torch.randn(2, 4, 64, requires_grad=True)
            output = model(input_data)

            # Backward pass
            loss = output.sum()
            loss.backward()

            # Gradients should exist for all local parameters
            assert model.pre.weight.grad is not None
            assert model.post.weight.grad is not None
            assert input_data.grad is not None

            # Remote connector parameters should also have gradients
            # (accumulated on the server)
            client.send_optimizer_step()

        finally:
            client.disconnect()
            server.stop()


class TestMetricsTracking:
    """Test metrics tracking in distributed training."""

    def test_server_metrics_tracking(self):
        """Test that server tracks timing metrics."""
        connector = SimpleConnector(hidden_size=64)
        port = get_unique_port()
        config = TCPConfig(host="localhost", port=port, timeout=10.0)

        server = TrainingEdgeServer(
            connector=connector,
            config=config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            # Run a forward-backward pass
            activations = torch.randn(2, 4, 64)
            output, step = client.send_forward(activations)
            grad_output = torch.ones_like(output)
            client.send_backward(grad_output, step)

            # Check metrics
            metrics = server.get_metrics()
            assert len(metrics) == 1

            m = metrics[0]
            assert m.forward_compute_ms >= 0
            assert m.backward_compute_ms >= 0
            assert m.tensor_bytes_forward > 0
            assert m.tensor_bytes_backward > 0

        finally:
            client.disconnect()
            server.stop()

    def test_metrics_reset(self):
        """Test metrics reset."""
        connector = SimpleConnector(hidden_size=64)
        port = get_unique_port()
        config = TCPConfig(host="localhost", port=port, timeout=10.0)

        server = TrainingEdgeServer(
            connector=connector,
            config=config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            # Run a forward-backward pass
            activations = torch.randn(2, 4, 64)
            output, step = client.send_forward(activations)
            grad_output = torch.ones_like(output)
            client.send_backward(grad_output, step)

            assert len(server.get_metrics()) == 1

            # Reset
            server.reset_metrics()
            assert len(server.get_metrics()) == 0

        finally:
            client.disconnect()
            server.stop()


class TestCacheManagement:
    """Test forward cache management."""

    def test_cache_cleared_after_backward(self):
        """Test that forward cache is cleared after backward pass."""
        connector = SimpleConnector(hidden_size=64)
        port = get_unique_port()
        config = TCPConfig(host="localhost", port=port, timeout=10.0)

        server = TrainingEdgeServer(
            connector=connector,
            config=config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            # Forward pass
            activations = torch.randn(2, 4, 64)
            output, step = client.send_forward(activations)

            # Cache should have entry
            assert step in server._forward_cache

            # Backward pass
            grad_output = torch.ones_like(output)
            client.send_backward(grad_output, step)

            # Cache should be cleared for this step
            assert step not in server._forward_cache

        finally:
            client.disconnect()
            server.stop()

    def test_reset_cache_command(self):
        """Test explicit cache reset command."""
        connector = SimpleConnector(hidden_size=64)
        port = get_unique_port()
        config = TCPConfig(host="localhost", port=port, timeout=10.0)

        server = TrainingEdgeServer(
            connector=connector,
            config=config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            # Forward pass (don't do backward)
            activations = torch.randn(2, 4, 64)
            output, step = client.send_forward(activations)

            # Cache should have entry
            assert len(server._forward_cache) == 1

            # Reset cache
            client.reset_cache()

            # Cache should be empty
            assert len(server._forward_cache) == 0

        finally:
            client.disconnect()
            server.stop()


class TestErrorHandling:
    """Test error handling in distributed training."""

    def test_backward_without_forward_fails(self):
        """Test that backward without forward raises error."""
        connector = SimpleConnector(hidden_size=64)
        port = get_unique_port()
        config = TCPConfig(host="localhost", port=port, timeout=10.0)

        server = TrainingEdgeServer(
            connector=connector,
            config=config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            # Try backward with invalid step counter
            grad_output = torch.randn(2, 4, 64)
            with pytest.raises(RuntimeError, match="Edge server error"):
                client.send_backward(grad_output, step_counter=999)

        finally:
            client.disconnect()
            server.stop()

    def test_operations_before_connect_fail(self):
        """Test that operations before connect raise error."""
        port = get_unique_port()
        config = TCPConfig(host="localhost", port=port, timeout=10.0)

        client = TrainingEdgeClient(config, source_layer=0, target_layer=2)

        # Forward should auto-connect, but backward requires explicit connection
        with pytest.raises(RuntimeError, match="Not connected"):
            client.send_backward(torch.randn(2, 4, 64), 0)

        with pytest.raises(RuntimeError, match="Not connected"):
            client.send_optimizer_step()
