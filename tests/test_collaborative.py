"""Tests for collaborative inference module."""

import pytest
import time
import torch
import torch.nn as nn

from src.collaborative import (
    EdgeDeviceSimulator,
    SimulatedEdgeDevice,
    LayerSplitConfig,
    LayerSplitter,
    CommunicationTracker,
    CommunicationStats,
)
from src.collaborative.edge_simulator import NetworkConfig


class SimpleConnector(nn.Module):
    """Simple connector for testing."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TestNetworkConfig:
    """Tests for NetworkConfig."""

    def test_default_config(self):
        """Test default network configuration."""
        config = NetworkConfig()
        assert config.min_latency_ms == 10.0
        assert config.max_latency_ms == 100.0
        assert config.bandwidth_mbps == 100.0
        assert config.jitter_factor == 0.1

    def test_sample_latency_in_range(self):
        """Test that sampled latency is within configured range."""
        config = NetworkConfig(min_latency_ms=10.0, max_latency_ms=50.0, jitter_factor=0.0)

        for _ in range(100):
            latency = config.sample_latency()
            assert 10.0 <= latency <= 50.0

    def test_sample_latency_with_jitter(self):
        """Test that jitter affects latency sampling."""
        config = NetworkConfig(min_latency_ms=50.0, max_latency_ms=50.0, jitter_factor=0.2)

        latencies = [config.sample_latency() for _ in range(100)]
        # With jitter, we should see some variation
        assert min(latencies) < 50.0 or max(latencies) > 50.0

    def test_compute_transfer_time(self):
        """Test transfer time calculation."""
        config = NetworkConfig(bandwidth_mbps=100.0)  # 100 Mbps

        # 1 MB should take ~83.9ms at 100 Mbps
        # 1 MB = 1024*1024 bytes = 1,048,576 bytes
        # 100 Mbps = 100 * 10^6 bits/s = 12,500,000 bytes/s = 12,500 bytes/ms
        # Transfer time = 1,048,576 / 12,500 ≈ 83.9 ms
        tensor_bytes = 1024 * 1024  # 1 MB
        transfer_time = config.compute_transfer_time_ms(tensor_bytes)
        assert abs(transfer_time - 83.9) < 1.0  # Allow small float error


class TestSimulatedEdgeDevice:
    """Tests for SimulatedEdgeDevice."""

    def test_device_creation(self):
        """Test edge device creation."""
        connector = SimpleConnector(hidden_size=64)
        device = SimulatedEdgeDevice(
            device_id=1,
            connector=connector,
            source_layer=0,
            target_layer=2,
            compute_device="cpu",
        )

        assert device.device_id == 1
        assert device.source_layer == 0
        assert device.target_layer == 2

    def test_forward_pass(self):
        """Test forward pass through edge device."""
        connector = SimpleConnector(hidden_size=64)
        # Use minimal latency for faster tests
        network_config = NetworkConfig(min_latency_ms=1.0, max_latency_ms=2.0)
        device = SimulatedEdgeDevice(
            device_id=1,
            connector=connector,
            source_layer=0,
            target_layer=2,
            network_config=network_config,
            compute_device="cpu",
        )

        input_tensor = torch.randn(2, 10, 64)
        output, timing = device.forward(input_tensor)

        assert output.shape == input_tensor.shape
        assert "recv_latency_ms" in timing
        assert "send_latency_ms" in timing
        assert "compute_ms" in timing
        assert "total_time_ms" in timing
        assert timing["total_time_ms"] > 0

    def test_stats_tracking(self):
        """Test that statistics are tracked correctly."""
        connector = SimpleConnector(hidden_size=64)
        network_config = NetworkConfig(min_latency_ms=1.0, max_latency_ms=2.0)
        device = SimulatedEdgeDevice(
            device_id=1,
            connector=connector,
            source_layer=0,
            target_layer=2,
            network_config=network_config,
            compute_device="cpu",
        )

        # Run a few forward passes
        input_tensor = torch.randn(2, 10, 64)
        for _ in range(3):
            device.forward(input_tensor)

        stats = device.get_stats()
        assert stats["num_transfers"] == 3
        assert stats["total_compute_time_ms"] > 0
        assert stats["total_network_time_ms"] > 0

    def test_stats_reset(self):
        """Test that statistics can be reset."""
        connector = SimpleConnector(hidden_size=64)
        network_config = NetworkConfig(min_latency_ms=1.0, max_latency_ms=2.0)
        device = SimulatedEdgeDevice(
            device_id=1,
            connector=connector,
            source_layer=0,
            target_layer=2,
            network_config=network_config,
            compute_device="cpu",
        )

        input_tensor = torch.randn(2, 10, 64)
        device.forward(input_tensor)

        assert device.get_stats()["num_transfers"] == 1

        device.reset_stats()
        assert device.get_stats()["num_transfers"] == 0


class TestEdgeDeviceSimulator:
    """Tests for EdgeDeviceSimulator."""

    def test_simulator_creation(self):
        """Test simulator creation."""
        simulator = EdgeDeviceSimulator()
        assert len(simulator.edge_devices) == 0

    def test_create_edge_device(self):
        """Test creating edge devices through simulator."""
        simulator = EdgeDeviceSimulator()
        connector = SimpleConnector(hidden_size=64)

        device = simulator.create_edge_device(
            connector=connector,
            source_layer=0,
            target_layer=2,
        )

        assert device.device_id == 1
        assert len(simulator.edge_devices) == 1

        # Create another
        device2 = simulator.create_edge_device(
            connector=SimpleConnector(hidden_size=64),
            source_layer=1,
            target_layer=3,
        )

        assert device2.device_id == 2
        assert len(simulator.edge_devices) == 2

    def test_get_device_for_layer(self):
        """Test getting device by source layer."""
        simulator = EdgeDeviceSimulator()

        simulator.create_edge_device(
            connector=SimpleConnector(hidden_size=64),
            source_layer=0,
            target_layer=2,
        )
        simulator.create_edge_device(
            connector=SimpleConnector(hidden_size=64),
            source_layer=3,
            target_layer=5,
        )

        device = simulator.get_device_for_layer(0)
        assert device is not None
        assert device.source_layer == 0

        device = simulator.get_device_for_layer(3)
        assert device is not None
        assert device.source_layer == 3

        device = simulator.get_device_for_layer(1)
        assert device is None

    def test_aggregated_stats(self):
        """Test aggregated statistics from all devices."""
        network_config = NetworkConfig(min_latency_ms=1.0, max_latency_ms=2.0)
        simulator = EdgeDeviceSimulator(network_config=network_config)

        device1 = simulator.create_edge_device(
            connector=SimpleConnector(hidden_size=64),
            source_layer=0,
            target_layer=2,
        )
        device2 = simulator.create_edge_device(
            connector=SimpleConnector(hidden_size=64),
            source_layer=1,
            target_layer=3,
        )

        # Run forward passes
        input_tensor = torch.randn(2, 10, 64)
        device1.forward(input_tensor)
        device2.forward(input_tensor)

        stats = simulator.get_all_stats()
        assert stats["num_edge_devices"] == 2
        assert stats["total_transfers"] == 2


class TestLayerSplitConfig:
    """Tests for LayerSplitConfig."""

    def test_default_config(self):
        """Test default configuration."""
        config = LayerSplitConfig()
        assert config.num_edge_devices == 1
        assert config.min_latency_ms == 10.0
        assert config.max_latency_ms == 100.0

    def test_get_network_config(self):
        """Test network config generation."""
        config = LayerSplitConfig(
            min_latency_ms=20.0,
            max_latency_ms=80.0,
            bandwidth_mbps=200.0,
        )
        network_config = config.get_network_config()

        assert network_config.min_latency_ms == 20.0
        assert network_config.max_latency_ms == 80.0
        assert network_config.bandwidth_mbps == 200.0


class TestLayerSplitter:
    """Tests for LayerSplitter."""

    def test_splitter_creation(self):
        """Test splitter creation."""
        config = LayerSplitConfig()
        splitter = LayerSplitter(config)

        assert len(splitter.layer_to_device) == 0

    def test_setup_connectors(self):
        """Test setting up connectors."""
        config = LayerSplitConfig(min_latency_ms=1.0, max_latency_ms=2.0)
        splitter = LayerSplitter(config)

        skip_mappings = [
            (0, 2, SimpleConnector(64)),
            (1, 3, SimpleConnector(64)),
            (2, 4, SimpleConnector(64)),
        ]

        devices = splitter.setup_connectors(skip_mappings)

        assert len(devices) == 3
        assert splitter.has_connector(0)
        assert splitter.has_connector(1)
        assert splitter.has_connector(2)
        assert not splitter.has_connector(3)

    def test_process_connector(self):
        """Test processing through a connector."""
        config = LayerSplitConfig(min_latency_ms=1.0, max_latency_ms=2.0)
        splitter = LayerSplitter(config)

        skip_mappings = [
            (0, 2, SimpleConnector(64)),
        ]
        splitter.setup_connectors(skip_mappings)

        input_tensor = torch.randn(2, 10, 64)
        output, timing = splitter.process_connector(0, input_tensor)

        assert output.shape == input_tensor.shape
        assert timing["total_time_ms"] > 0

    def test_state_dict(self):
        """Test state dict save/load."""
        config = LayerSplitConfig(min_latency_ms=1.0, max_latency_ms=2.0)
        splitter = LayerSplitter(config)

        skip_mappings = [
            (0, 2, SimpleConnector(64)),
            (1, 3, SimpleConnector(64)),
        ]
        splitter.setup_connectors(skip_mappings)

        # Get state dict - verify it has the expected keys
        state = splitter.state_dict()
        assert "connector_0.linear.weight" in state
        assert "connector_1.linear.weight" in state

        # Store original values
        original_weight_0 = state["connector_0.linear.weight"].clone()

        # Modify parameters on the edge devices
        for device in splitter.layer_to_device.values():
            device.connector.linear.weight.data.fill_(0.0)

        # Verify they are now zero
        device_0 = splitter.get_edge_device(0)
        assert torch.all(device_0.connector.linear.weight == 0.0)

        # Load the saved state dict back
        splitter.load_state_dict(state)

        # Verify loaded correctly - weights should be restored to original
        device_0 = splitter.get_edge_device(0)
        assert torch.allclose(device_0.connector.linear.weight, original_weight_0)

    def test_train_eval_modes(self):
        """Test training and evaluation mode switching."""
        config = LayerSplitConfig()
        splitter = LayerSplitter(config)

        skip_mappings = [
            (0, 2, SimpleConnector(64)),
        ]
        splitter.setup_connectors(skip_mappings)

        splitter.train()
        assert splitter.layer_to_device[0].connector.training

        splitter.eval()
        assert not splitter.layer_to_device[0].connector.training


class TestCommunicationStats:
    """Tests for CommunicationStats."""

    def test_stats_creation(self):
        """Test stats creation."""
        stats = CommunicationStats()
        assert stats.total_steps == 0
        assert stats.total_network_time_ms == 0.0

    def test_record_transfer(self):
        """Test recording transfers."""
        stats = CommunicationStats()

        stats.record_transfer(
            network_time_ms=50.0,
            compute_time_ms=10.0,
            bytes_transferred=1024,
        )

        assert stats.step_network_time_ms == 50.0
        assert stats.step_compute_time_ms == 10.0
        assert stats.step_bytes_transferred == 1024

    def test_end_step(self):
        """Test ending a step."""
        stats = CommunicationStats()

        stats.record_transfer(50.0, 10.0, 1024)
        stats.end_step()

        assert stats.total_network_time_ms == 50.0
        assert stats.total_steps == 1
        assert stats.step_network_time_ms == 0.0  # Reset after end_step

    def test_get_summary(self):
        """Test summary generation."""
        stats = CommunicationStats()

        # Record a few steps
        for _ in range(3):
            stats.record_transfer(50.0, 10.0, 1024)
            stats.end_step()

        summary = stats.get_summary()
        assert summary["total_steps"] == 3
        assert summary["total_network_time_ms"] == 150.0
        assert summary["avg_network_time_per_step_ms"] == 50.0


class TestCommunicationTracker:
    """Tests for CommunicationTracker."""

    def test_tracker_creation(self):
        """Test tracker creation."""
        tracker = CommunicationTracker()
        assert tracker.stats.total_steps == 0

    def test_step_lifecycle(self):
        """Test start/end step lifecycle."""
        tracker = CommunicationTracker()

        tracker.start_step()
        tracker.record_edge_transfer(
            device_id=1,
            timing={"total_network_ms": 50.0, "compute_ms": 10.0},
            tensor_bytes=1024,
        )
        metrics = tracker.end_step()

        assert "collab/step_network_time_ms" in metrics
        assert metrics["collab/step_network_time_ms"] == 50.0

    def test_wandb_metrics(self):
        """Test WandB metrics format."""
        tracker = CommunicationTracker()

        tracker.start_step()
        tracker.record_edge_transfer(1, {"total_network_ms": 50.0, "compute_ms": 10.0}, 1024)
        tracker.end_step()

        metrics = tracker.get_wandb_metrics()

        assert "collab/total_network_time_ms" in metrics
        assert "collab/network_overhead_ratio" in metrics

    def test_per_device_metrics(self):
        """Test per-device metrics tracking."""
        tracker = CommunicationTracker()

        tracker.start_step()
        tracker.record_edge_transfer(1, {"total_network_ms": 50.0, "compute_ms": 10.0}, 1024)
        tracker.record_edge_transfer(2, {"total_network_ms": 30.0, "compute_ms": 5.0}, 512)
        tracker.end_step()

        per_device = tracker.get_per_device_metrics()

        assert "device_1" in per_device
        assert "device_2" in per_device


class TestCollaborativeIntegration:
    """Integration tests for collaborative inference."""

    def test_end_to_end_flow(self):
        """Test end-to-end collaborative flow."""
        # Setup
        config = LayerSplitConfig(
            num_edge_devices=2,
            min_latency_ms=1.0,
            max_latency_ms=2.0,
        )
        splitter = LayerSplitter(config)
        tracker = CommunicationTracker()

        # Create connectors
        skip_mappings = [
            (0, 2, SimpleConnector(64)),
            (1, 3, SimpleConnector(64)),
        ]
        splitter.setup_connectors(skip_mappings)

        # Simulate training steps
        for step in range(3):
            tracker.start_step()

            # Simulate backbone processing and connector calls
            for source_layer in [0, 1]:
                input_tensor = torch.randn(2, 10, 64)
                output, timing = splitter.process_connector(source_layer, input_tensor)

                device = splitter.get_edge_device(source_layer)
                tracker.record_edge_transfer(
                    device_id=device.device_id,
                    timing=timing,
                    tensor_bytes=input_tensor.numel() * 4 * 2,  # float32, round trip
                )

            tracker.end_step()

        # Verify stats
        full_report = tracker.get_full_report()
        assert full_report["summary"]["total_steps"] == 3
        assert full_report["summary"]["total_num_transfers"] == 6  # 2 per step

    def test_gradient_flow(self):
        """Test that gradients flow through edge device connectors."""
        config = LayerSplitConfig(min_latency_ms=0.1, max_latency_ms=0.2)
        splitter = LayerSplitter(config)

        connector = SimpleConnector(64)
        skip_mappings = [(0, 2, connector)]
        splitter.setup_connectors(skip_mappings)

        # Forward pass
        input_tensor = torch.randn(2, 10, 64, requires_grad=True)
        output, _ = splitter.process_connector(0, input_tensor)

        # Backward pass
        loss = output.sum()
        loss.backward()

        # Check gradients exist
        assert input_tensor.grad is not None
        assert connector.linear.weight.grad is not None
