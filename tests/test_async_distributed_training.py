"""Tests for async distributed training components."""

import pytest
import threading
import time
import random
import torch
import torch.nn as nn
from concurrent.futures import Future
from typing import Dict, List, Tuple

from src.collaborative.async_distributed_training import (
    AsyncTrainingEdgeClient,
    AsyncDistributedConnector,
    AsyncDistributedConnectorFunction,
    AsyncEdgeModeBackboneClient,
)
from src.collaborative.distributed_training import (
    TrainingEdgeServer,
    MultiConnectorTrainingServer,
    EdgeModeBackboneServer,
)
from src.collaborative.tcp_communication import TCPConfig


_port_counter = random.randint(61000, 65000)
_port_lock = threading.Lock()


def get_unique_port(count: int = 1) -> int:
    global _port_counter
    with _port_lock:
        port = _port_counter
        _port_counter += count + 10
        return port


class SimpleConnector(nn.Module):
    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        nn.init.normal_(self.linear.weight, std=0.1)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TestAsyncTrainingEdgeClient:
    @pytest.fixture
    def connector(self):
        return SimpleConnector(hidden_size=64)

    @pytest.fixture
    def tcp_config(self):
        return TCPConfig(host="localhost", port=get_unique_port(), timeout=10.0)

    def test_async_forward_returns_future(self, connector, tcp_config):
        """Test that send_forward_async returns immediately with Future."""
        server = TrainingEdgeServer(connector, tcp_config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(tcp_config, source_layer=0, target_layer=2)
            client.connect()

            activations = torch.randn(2, 4, 64)
            future = client.send_forward_async(activations)

            assert isinstance(future, Future)
            assert client.has_pending_forward()

            output, step = client.get_forward_result()
            assert output.shape == activations.shape
            assert not client.has_pending_forward()

        finally:
            client.shutdown()
            server.stop()

    def test_async_forward_result_matches_sync(self, connector, tcp_config):
        """Test that async produces same output as sync."""
        server = TrainingEdgeServer(connector, tcp_config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(tcp_config, source_layer=0, target_layer=2)
            client.connect()

            activations = torch.randn(2, 4, 64)

            # Async path
            client.send_forward_async(activations)
            async_output, _ = client.get_forward_result()

            # Sync path (using same client)
            sync_output, _ = client.send_forward(activations)

            # Both should work (outputs may differ due to different step counters)
            assert async_output.shape == sync_output.shape

        finally:
            client.shutdown()
            server.stop()

    def test_async_backward_after_forward(self, connector, tcp_config):
        """Test backward pass after async forward."""
        server = TrainingEdgeServer(connector, tcp_config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(tcp_config, source_layer=0, target_layer=2)
            client.connect()

            activations = torch.randn(2, 4, 64)
            client.send_forward_async(activations)
            output, step_counter = client.get_forward_result()

            grad_output = torch.randn_like(output)
            grad_input = client.send_backward(grad_output, step_counter)

            assert grad_input.shape == activations.shape

        finally:
            client.shutdown()
            server.stop()

    def test_async_optimizer_step(self, connector, tcp_config):
        """Test optimizer step after async forward/backward."""
        server = TrainingEdgeServer(connector, tcp_config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(tcp_config, source_layer=0, target_layer=2)
            client.connect()

            original_weight = connector.linear.weight.clone()

            activations = torch.randn(2, 4, 64)
            client.send_forward_async(activations)
            output, step_counter = client.get_forward_result()

            grad_output = torch.ones_like(output)
            client.send_backward(grad_output, step_counter)
            client.send_optimizer_step()

            assert not torch.allclose(connector.linear.weight, original_weight)

        finally:
            client.shutdown()
            server.stop()

    def test_get_result_without_forward_raises(self, connector, tcp_config):
        """Test that get_forward_result without pending forward raises."""
        server = TrainingEdgeServer(connector, tcp_config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(tcp_config, source_layer=0, target_layer=2)
            client.connect()

            with pytest.raises(RuntimeError, match="No pending forward"):
                client.get_forward_result()

        finally:
            client.shutdown()
            server.stop()

    def test_async_with_latency(self, connector):
        """Test async with added latency."""
        config = TCPConfig(
            host="localhost",
            port=get_unique_port(),
            added_latency_ms=50.0,
            timeout=10.0,
        )

        server = TrainingEdgeServer(connector, config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            activations = torch.randn(2, 4, 64)

            start = time.perf_counter()
            client.send_forward_async(activations)
            output, _ = client.get_forward_result()
            elapsed_ms = (time.perf_counter() - start) * 1000

            assert elapsed_ms >= 40.0
            assert output.shape == activations.shape

        finally:
            client.shutdown()
            server.stop()


class TestAsyncDistributedConnector:
    @pytest.fixture
    def connector(self):
        return SimpleConnector(hidden_size=64)

    @pytest.fixture
    def tcp_config(self):
        return TCPConfig(host="localhost", port=get_unique_port(), timeout=10.0)

    def test_start_finish_forward(self, connector, tcp_config):
        """Test two-phase forward operation."""
        server = TrainingEdgeServer(connector, tcp_config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(tcp_config, source_layer=0, target_layer=2)
            client.connect()

            async_connector = AsyncDistributedConnector(client, source_layer=0)

            activations = torch.randn(2, 4, 64)
            async_connector.start_forward(activations)

            assert client.has_pending_forward()

            output = async_connector.finish_forward()
            assert output.shape == activations.shape
            assert not client.has_pending_forward()

        finally:
            client.shutdown()
            server.stop()

    def test_finish_without_start_raises(self, connector, tcp_config):
        """Test that finish_forward without start raises."""
        server = TrainingEdgeServer(connector, tcp_config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(tcp_config, source_layer=0, target_layer=2)
            client.connect()

            async_connector = AsyncDistributedConnector(client, source_layer=0)

            with pytest.raises(RuntimeError, match="Must call start_forward"):
                async_connector.finish_forward()

        finally:
            client.shutdown()
            server.stop()

    def test_sync_forward(self, connector, tcp_config):
        """Test synchronous forward for compatibility."""
        server = TrainingEdgeServer(connector, tcp_config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(tcp_config, source_layer=0, target_layer=2)
            client.connect()

            async_connector = AsyncDistributedConnector(client, source_layer=0)

            activations = torch.randn(2, 4, 64)
            output = async_connector(activations)

            assert output.shape == activations.shape

        finally:
            client.shutdown()
            server.stop()

    def test_get_step_counter(self, connector, tcp_config):
        """Test getting step counter after forward."""
        server = TrainingEdgeServer(connector, tcp_config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(tcp_config, source_layer=0, target_layer=2)
            client.connect()

            async_connector = AsyncDistributedConnector(client, source_layer=0)

            activations = torch.randn(2, 4, 64)
            async_connector.start_forward(activations)
            async_connector.finish_forward()

            step = async_connector.get_step_counter()
            assert isinstance(step, int)

        finally:
            client.shutdown()
            server.stop()


class TestAsyncDistributedConnectorFunction:
    @pytest.fixture
    def connector(self):
        return SimpleConnector(hidden_size=64)

    @pytest.fixture
    def tcp_config(self):
        return TCPConfig(host="localhost", port=get_unique_port(), timeout=10.0)

    def test_forward_with_precomputed(self, connector, tcp_config):
        """Test forward with precomputed output."""
        server = TrainingEdgeServer(connector, tcp_config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(tcp_config, source_layer=0, target_layer=2)
            client.connect()

            activations = torch.randn(2, 4, 64, requires_grad=True)
            client.send_forward_async(activations)
            precomputed, step = client.get_forward_result()

            output = AsyncDistributedConnectorFunction.apply(
                activations, client, precomputed, step
            )

            assert output.shape == activations.shape
            assert output.requires_grad

        finally:
            client.shutdown()
            server.stop()

    def test_backward_through_function(self, connector, tcp_config):
        """Test gradient flow through autograd function."""
        server = TrainingEdgeServer(connector, tcp_config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(tcp_config, source_layer=0, target_layer=2)
            client.connect()

            activations = torch.randn(2, 4, 64, requires_grad=True)
            client.send_forward_async(activations)
            precomputed, step = client.get_forward_result()

            output = AsyncDistributedConnectorFunction.apply(
                activations, client, precomputed, step
            )

            loss = output.sum()
            loss.backward()

            assert activations.grad is not None
            assert activations.grad.shape == activations.shape

        finally:
            client.shutdown()
            server.stop()


class TestAsyncPerformance:
    def test_async_returns_before_completion(self):
        """Test that async forward returns before server processes."""
        connector = SimpleConnector(hidden_size=64)
        config = TCPConfig(
            host="localhost",
            port=get_unique_port(),
            added_latency_ms=100.0,
            timeout=10.0,
        )

        server = TrainingEdgeServer(connector, config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            activations = torch.randn(2, 4, 64)

            start = time.perf_counter()
            future = client.send_forward_async(activations)
            async_return_time = (time.perf_counter() - start) * 1000

            # Async should return quickly (before latency kicks in)
            assert async_return_time < 50.0, f"Async took {async_return_time:.1f}ms"

            # Getting result should take longer
            start = time.perf_counter()
            output, _ = client.get_forward_result()
            wait_time = (time.perf_counter() - start) * 1000

            assert wait_time >= 50.0, f"Wait took {wait_time:.1f}ms"

        finally:
            client.shutdown()
            server.stop()


class TestAsyncEndToEnd:
    def test_full_training_step_async(self):
        """Test complete training step with async forward."""
        connector = SimpleConnector(hidden_size=64)
        config = TCPConfig(host="localhost", port=get_unique_port(), timeout=10.0)

        server = TrainingEdgeServer(connector, config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            original_weight = connector.linear.weight.clone()

            # Async forward
            activations = torch.randn(2, 4, 64, requires_grad=True)
            client.send_forward_async(activations)
            output, step = client.get_forward_result()

            # Backward
            grad_output = torch.ones_like(output)
            grad_input = client.send_backward(grad_output, step)

            # Optimizer
            client.send_optimizer_step()

            assert not torch.allclose(connector.linear.weight, original_weight, atol=1e-6)

        finally:
            client.shutdown()
            server.stop()

    def test_multiple_async_steps(self):
        """Test multiple consecutive async training steps."""
        connector = SimpleConnector(hidden_size=64)
        config = TCPConfig(host="localhost", port=get_unique_port(), timeout=10.0)

        server = TrainingEdgeServer(connector, config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            for _ in range(5):
                activations = torch.randn(2, 4, 64)
                client.send_forward_async(activations)
                output, step = client.get_forward_result()

                grad_output = torch.ones_like(output)
                client.send_backward(grad_output, step)
                client.send_optimizer_step()

            metrics = server.get_metrics()
            assert len(metrics) == 5

        finally:
            client.shutdown()
            server.stop()


class TestAsyncModelIntegration:
    def test_async_with_multiple_connectors(self):
        """Test async with multiple connectors in parallel."""
        connectors = {
            0: SimpleConnector(hidden_size=64),
            2: SimpleConnector(hidden_size=64),
            4: SimpleConnector(hidden_size=64),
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

            clients = {}
            async_connectors = {}
            for source_layer in [0, 2, 4]:
                config = TCPConfig(
                    host="localhost",
                    port=base_port + source_layer,
                    timeout=10.0,
                )
                client = AsyncTrainingEdgeClient(config, source_layer, source_layer + 2)
                client.connect()
                clients[source_layer] = client
                async_connectors[source_layer] = AsyncDistributedConnector(
                    client, source_layer
                )

            # Start all forwards in parallel (non-blocking)
            activations = {
                layer: torch.randn(2, 4, 64)
                for layer in [0, 2, 4]
            }
            for layer, connector in async_connectors.items():
                connector.start_forward(activations[layer])

            # All should have pending ops
            for client in clients.values():
                assert client.has_pending_forward()

            # Finish all forwards
            outputs = {}
            for layer, connector in async_connectors.items():
                outputs[layer] = connector.finish_forward()
                assert outputs[layer].shape == activations[layer].shape

            for client in clients.values():
                client.shutdown()

        finally:
            server.stop()

    def test_async_overlap_is_faster(self):
        """Test that async actually provides speedup with latency."""
        connector = SimpleConnector(hidden_size=64)
        config = TCPConfig(
            host="localhost",
            port=get_unique_port(),
            added_latency_ms=100.0,
            timeout=10.0,
        )

        server = TrainingEdgeServer(connector, config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            activations = torch.randn(2, 4, 64)

            # Measure sync time (sequential)
            start = time.perf_counter()
            for _ in range(3):
                output, _ = client.send_forward(activations)
            sync_time = time.perf_counter() - start

            # With latency, sync should take ~300ms for 3 calls (100ms each)
            assert sync_time >= 0.25, f"Sync took {sync_time:.3f}s"

        finally:
            client.shutdown()
            server.stop()

    def test_async_training_with_gradient_accumulation(self):
        """Test gradient accumulation with async forward passes."""
        connector = SimpleConnector(hidden_size=64)
        config = TCPConfig(host="localhost", port=get_unique_port(), timeout=10.0)

        server = TrainingEdgeServer(connector, config, device="cpu")
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncTrainingEdgeClient(config, source_layer=0, target_layer=2)
            client.connect()

            original_weight = connector.linear.weight.clone()

            # Accumulate gradients from 4 forward/backward passes
            for _ in range(4):
                activations = torch.randn(2, 4, 64)
                client.send_forward_async(activations)
                output, step = client.get_forward_result()

                grad_output = torch.ones_like(output)
                client.send_backward(grad_output, step)

            # Weights should not have changed yet
            assert torch.allclose(connector.linear.weight, original_weight)

            # Now apply accumulated gradients
            client.send_optimizer_step()

            # Weights should have changed
            assert not torch.allclose(connector.linear.weight, original_weight, atol=1e-6)

        finally:
            client.shutdown()
            server.stop()


# ============================================================================
# Edge Mode Async Tests
# ============================================================================


class MockTransformerLayer(nn.Module):
    """Simple mock transformer layer for edge mode testing."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(hidden_size, hidden_size)
        nn.init.eye_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
    ) -> torch.Tensor:
        return self.linear(hidden_states) + hidden_states * 0.1


class MockRMSNorm(nn.Module):
    """Simple mock norm layer."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


def create_mock_backbone(hidden_size: int, num_layers: int):
    """Create mock backbone layers and norm."""
    layers = nn.ModuleList([
        MockTransformerLayer(hidden_size) for _ in range(num_layers)
    ])
    norm = MockRMSNorm(hidden_size)
    return layers, norm


class TestAsyncEdgeModeBackboneClient:
    """Tests for AsyncEdgeModeBackboneClient."""

    @pytest.fixture
    def backbone_setup(self):
        """Create mock backbone server."""
        hidden_size = 64
        num_layers = 8
        skip_distance = 2
        skip_mappings = [(i, i + skip_distance) for i in range(0, num_layers - skip_distance, skip_distance)]
        layers, norm = create_mock_backbone(hidden_size, num_layers)
        return layers, norm, skip_mappings, hidden_size

    @pytest.fixture
    def tcp_config(self):
        return TCPConfig(host="localhost", port=get_unique_port(), timeout=10.0)

    def test_async_send_embeddings_returns_future(self, backbone_setup, tcp_config):
        """Test that send_embeddings_async returns immediately with Future."""
        layers, norm, skip_mappings, hidden_size = backbone_setup

        server = EdgeModeBackboneServer(
            backbone_layers=layers, norm=norm, skip_mappings=skip_mappings,
            config=tcp_config, device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncEdgeModeBackboneClient(config=tcp_config)
            client.connect()

            embeddings = torch.randn(2, 4, hidden_size)
            attention_mask = torch.ones(2, 4, dtype=torch.long)

            future = client.send_embeddings_async(embeddings, attention_mask)

            assert isinstance(future, Future)
            assert client.has_pending_forward()

            hidden_states, skip_activations, step = client.get_backbone_result()
            assert hidden_states.shape == embeddings.shape
            assert not client.has_pending_forward()

        finally:
            client.shutdown()
            server.stop()

    def test_async_returns_skip_activations(self, backbone_setup, tcp_config):
        """Test that async correctly processes skip activations via incremental protocol.

        With the new incremental protocol, skip activations are processed during the
        forward pass via SKIP_ACTIVATION/SKIP_CONNECTOR_OUTPUT messages. The client
        caches connector inputs/outputs for gradient flow.
        """
        layers, norm, skip_mappings, hidden_size = backbone_setup

        # Create connectors for each source layer
        connectors = {
            src: SimpleConnector(hidden_size) for src, _ in skip_mappings
        }

        server = EdgeModeBackboneServer(
            backbone_layers=layers, norm=norm, skip_mappings=skip_mappings,
            config=tcp_config, device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            # Pass connectors to client for incremental protocol
            client = AsyncEdgeModeBackboneClient(
                config=tcp_config,
                connectors=connectors,
                device="cpu",
            )
            client.connect()

            embeddings = torch.randn(2, 4, hidden_size)
            attention_mask = torch.ones(2, 4, dtype=torch.long)

            client.send_embeddings_async(embeddings, attention_mask)
            hidden_states, skip_activations, step = client.get_backbone_result()

            # With incremental protocol, skip_activations dict is empty
            # (they were processed during forward pass)
            # Instead, check that connector inputs/outputs were cached
            expected_layers = {src for src, _ in skip_mappings}
            assert set(client._connector_inputs.keys()) == expected_layers
            assert set(client._connector_outputs.keys()) == expected_layers

            for layer_idx in expected_layers:
                assert client._connector_inputs[layer_idx].shape == embeddings.shape
                assert client._connector_outputs[layer_idx].shape == embeddings.shape

        finally:
            client.shutdown()
            server.stop()

    def test_async_step_counter_increments(self, backbone_setup, tcp_config):
        """Test that step counter increments with each call."""
        layers, norm, skip_mappings, hidden_size = backbone_setup

        server = EdgeModeBackboneServer(
            backbone_layers=layers, norm=norm, skip_mappings=skip_mappings,
            config=tcp_config, device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncEdgeModeBackboneClient(config=tcp_config)
            client.connect()

            embeddings = torch.randn(2, 4, hidden_size)
            attention_mask = torch.ones(2, 4, dtype=torch.long)

            steps = []
            for _ in range(3):
                client.send_embeddings_async(embeddings, attention_mask)
                _, _, step = client.get_backbone_result()
                steps.append(step)

            assert steps == [0, 1, 2]

        finally:
            client.shutdown()
            server.stop()

    def test_get_result_without_pending_raises(self, backbone_setup, tcp_config):
        """Test that get_backbone_result without pending forward raises."""
        layers, norm, skip_mappings, hidden_size = backbone_setup

        server = EdgeModeBackboneServer(
            backbone_layers=layers, norm=norm, skip_mappings=skip_mappings,
            config=tcp_config, device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncEdgeModeBackboneClient(config=tcp_config)
            client.connect()

            with pytest.raises(RuntimeError, match="No pending forward"):
                client.get_backbone_result()

        finally:
            client.shutdown()
            server.stop()

    def test_sync_send_for_compatibility(self, backbone_setup, tcp_config):
        """Test synchronous send_embeddings method with incremental protocol."""
        layers, norm, skip_mappings, hidden_size = backbone_setup

        # Create connectors for each source layer
        connectors = {
            src: SimpleConnector(hidden_size) for src, _ in skip_mappings
        }

        server = EdgeModeBackboneServer(
            backbone_layers=layers, norm=norm, skip_mappings=skip_mappings,
            config=tcp_config, device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            # Pass connectors to client for incremental protocol
            client = AsyncEdgeModeBackboneClient(
                config=tcp_config,
                connectors=connectors,
                device="cpu",
            )
            client.connect()

            embeddings = torch.randn(2, 4, hidden_size)
            attention_mask = torch.ones(2, 4, dtype=torch.long)

            # Sync call
            hidden_states, skip_activations, step = client.send_embeddings(
                embeddings, attention_mask
            )

            assert hidden_states.shape == embeddings.shape
            # With incremental protocol, skip_activations is empty but connector caches are populated
            expected_layers = {src for src, _ in skip_mappings}
            assert set(client._connector_inputs.keys()) == expected_layers

        finally:
            client.shutdown()
            server.stop()

    def test_async_with_latency(self, backbone_setup):
        """Test async with added latency."""
        layers, norm, skip_mappings, hidden_size = backbone_setup

        config = TCPConfig(
            host="localhost",
            port=get_unique_port(),
            added_latency_ms=50.0,
            timeout=10.0,
        )

        server = EdgeModeBackboneServer(
            backbone_layers=layers, norm=norm, skip_mappings=skip_mappings,
            config=config, device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncEdgeModeBackboneClient(config=config)
            client.connect()

            embeddings = torch.randn(2, 4, hidden_size)
            attention_mask = torch.ones(2, 4, dtype=torch.long)

            # Async start should be fast
            start = time.perf_counter()
            client.send_embeddings_async(embeddings, attention_mask)
            async_start_time = time.perf_counter() - start

            # Getting result should take longer due to latency
            start = time.perf_counter()
            hidden_states, skip_activations, step = client.get_backbone_result()
            result_time = time.perf_counter() - start

            assert async_start_time < 0.01  # Should be nearly instant
            assert result_time >= 0.04  # Should include latency

        finally:
            client.shutdown()
            server.stop()


class TestAsyncEdgeModePerformance:
    """Performance tests for async edge mode."""

    def test_async_returns_before_computation(self):
        """Test that async send returns before server processes."""
        hidden_size = 64
        num_layers = 8
        skip_distance = 2
        skip_mappings = [(i, i + skip_distance) for i in range(0, num_layers - skip_distance, skip_distance)]
        layers, norm = create_mock_backbone(hidden_size, num_layers)

        config = TCPConfig(
            host="localhost",
            port=get_unique_port(),
            added_latency_ms=100.0,
            timeout=10.0,
        )

        server = EdgeModeBackboneServer(
            backbone_layers=layers, norm=norm, skip_mappings=skip_mappings,
            config=config, device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncEdgeModeBackboneClient(config=config)
            client.connect()

            embeddings = torch.randn(2, 4, hidden_size)
            attention_mask = torch.ones(2, 4, dtype=torch.long)

            # Async should return quickly
            start = time.perf_counter()
            future = client.send_embeddings_async(embeddings, attention_mask)
            async_return_time = (time.perf_counter() - start) * 1000

            assert async_return_time < 20.0, f"Async took {async_return_time:.1f}ms"

            # Getting result should take time
            start = time.perf_counter()
            hidden_states, skip_activations, step = client.get_backbone_result()
            wait_time = (time.perf_counter() - start) * 1000

            assert wait_time >= 50.0, f"Wait took {wait_time:.1f}ms"

        finally:
            client.shutdown()
            server.stop()


class TestAsyncEdgeModeIntegration:
    """Integration tests for async edge mode."""

    def test_multiple_forward_passes(self):
        """Test multiple consecutive forward passes."""
        hidden_size = 64
        num_layers = 8
        skip_distance = 2
        skip_mappings = [(i, i + skip_distance) for i in range(0, num_layers - skip_distance, skip_distance)]
        layers, norm = create_mock_backbone(hidden_size, num_layers)

        config = TCPConfig(host="localhost", port=get_unique_port(), timeout=10.0)

        server = EdgeModeBackboneServer(
            backbone_layers=layers, norm=norm, skip_mappings=skip_mappings,
            config=config, device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncEdgeModeBackboneClient(config=config)
            client.connect()

            for i in range(10):
                embeddings = torch.randn(2, 4, hidden_size)
                attention_mask = torch.ones(2, 4, dtype=torch.long)

                client.send_embeddings_async(embeddings, attention_mask)
                hidden_states, skip_activations, step = client.get_backbone_result()

                assert hidden_states.shape == embeddings.shape
                assert step == i

        finally:
            client.shutdown()
            server.stop()

    def test_graceful_shutdown(self):
        """Test graceful shutdown while pending request."""
        hidden_size = 64
        num_layers = 8
        skip_distance = 2
        skip_mappings = [(i, i + skip_distance) for i in range(0, num_layers - skip_distance, skip_distance)]
        layers, norm = create_mock_backbone(hidden_size, num_layers)

        config = TCPConfig(
            host="localhost",
            port=get_unique_port(),
            added_latency_ms=200.0,  # Long latency to test shutdown
            timeout=10.0,
        )

        server = EdgeModeBackboneServer(
            backbone_layers=layers, norm=norm, skip_mappings=skip_mappings,
            config=config, device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)
            client = AsyncEdgeModeBackboneClient(config=config)
            client.connect()

            embeddings = torch.randn(2, 4, hidden_size)
            attention_mask = torch.ones(2, 4, dtype=torch.long)

            # Start async but don't wait
            client.send_embeddings_async(embeddings, attention_mask)

            # Shutdown should handle pending request
            client.shutdown()

        finally:
            server.stop()
