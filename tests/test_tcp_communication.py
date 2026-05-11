"""Tests for TCP-based distributed communication."""

import pytest
import threading
import time
import random
import torch
import torch.nn as nn

from src.collaborative.tcp_communication import (
    TCPConfig,
    TCPEdgeServer,
    TCPEdgeClient,
    TCPEdgeDevice,
    MultiConnectorTCPServer,
    TransferMetrics,
    _serialize_tensor,
    _deserialize_tensor,
)
from src.collaborative.layer_split import (
    DistributedLayerSplitConfig,
    DistributedLayerSplitter,
    create_layer_splitter,
)
from src.connectors.lora import LoRAConnector
from src.connectors.config import LoRAConfig


# Thread-safe port counter to avoid conflicts between tests
_port_counter = random.randint(50000, 55000)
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
        # Initialize to small weights for easier testing
        nn.init.normal_(self.linear.weight, std=0.01)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TestTensorSerialization:
    """Test tensor serialization/deserialization."""

    def test_serialize_deserialize_cpu_tensor(self):
        """Test serializing and deserializing a CPU tensor."""
        original = torch.randn(2, 3, 4)
        serialized = _serialize_tensor(original)
        restored = _deserialize_tensor(serialized)

        assert torch.allclose(original, restored)
        assert original.shape == restored.shape
        assert original.dtype == restored.dtype

    def test_serialize_deserialize_different_dtypes(self):
        """Test with different tensor dtypes."""
        for dtype in [torch.float32, torch.float16, torch.int64]:
            if dtype == torch.int64:
                original = torch.randint(0, 100, (2, 3, 4), dtype=dtype)
            else:
                original = torch.randn(2, 3, 4, dtype=dtype)

            serialized = _serialize_tensor(original)
            restored = _deserialize_tensor(serialized)

            assert torch.equal(original, restored)
            assert original.dtype == restored.dtype

    def test_serialize_deserialize_large_tensor(self):
        """Test with a larger tensor (simulating activation transfer)."""
        # Simulate activation: (batch=4, seq_len=512, hidden=256)
        original = torch.randn(4, 512, 256)
        serialized = _serialize_tensor(original)
        restored = _deserialize_tensor(serialized)

        assert torch.allclose(original, restored)


class TestTCPEdgeServerClient:
    """Test TCP server-client communication."""

    @pytest.fixture
    def simple_connector(self):
        """Create a simple connector."""
        return SimpleConnector(hidden_size=64)

    @pytest.fixture
    def tcp_config(self):
        """Create TCP config with unique port."""
        return TCPConfig(
            host="localhost",
            port=get_unique_port(),
            timeout=10.0,
        )

    def test_server_client_basic_transfer(self, simple_connector, tcp_config):
        """Test basic activation transfer between server and client."""
        # Start server in background thread
        server = TCPEdgeServer(
            connector=simple_connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            # Give server time to start
            time.sleep(0.5)

            # Create client
            client = TCPEdgeClient(
                config=tcp_config,
                source_layer=0,
                target_layer=2,
            )

            # Send test activations
            activations = torch.randn(2, 4, 64)
            output, metrics = client.send_activations(activations)

            # Verify output shape
            assert output.shape == activations.shape

            # Verify output is different from input (connector processed it)
            assert not torch.allclose(output, activations, atol=0.1)

            # Verify metrics
            assert metrics.tensor_bytes > 0
            assert metrics.compute_time_ms >= 0
            assert metrics.send_time_ms >= 0
            assert metrics.recv_time_ms >= 0

        finally:
            server.stop()

    def test_server_client_multiple_transfers(self, simple_connector, tcp_config):
        """Test multiple sequential transfers."""
        server = TCPEdgeServer(
            connector=simple_connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TCPEdgeClient(
                config=tcp_config,
                source_layer=0,
                target_layer=2,
            )

            # Send multiple batches
            for i in range(3):
                activations = torch.randn(2, 4, 64) * (i + 1)
                output, metrics = client.send_activations(activations)
                assert output.shape == activations.shape

            # Check metrics accumulated
            all_metrics = client.get_metrics()
            assert len(all_metrics) == 3

        finally:
            server.stop()

    def test_added_latency(self, simple_connector):
        """Test that added latency is actually applied."""
        # Config with 100ms added latency
        config_with_latency = TCPConfig(
            host="localhost",
            port=get_unique_port(),
            added_latency_ms=100.0,
            timeout=10.0,
        )

        server = TCPEdgeServer(
            connector=simple_connector,
            config=config_with_latency,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TCPEdgeClient(
                config=config_with_latency,
                source_layer=0,
                target_layer=2,
            )

            activations = torch.randn(2, 4, 64)

            start_time = time.perf_counter()
            output, metrics = client.send_activations(activations)
            elapsed_ms = (time.perf_counter() - start_time) * 1000

            # Should take at least the added latency
            assert elapsed_ms >= 90.0  # Allow some margin
            assert metrics.added_latency_ms == 100.0

        finally:
            server.stop()


class TestTCPEdgeDevice:
    """Test unified TCPEdgeDevice interface."""

    @pytest.fixture
    def tcp_config(self):
        """Create TCP config."""
        return TCPConfig(
            host="localhost",
            port=get_unique_port(),
            timeout=10.0,
        )

    def test_edge_device_forward(self, tcp_config):
        """Test TCPEdgeDevice forward pass."""
        connector = SimpleConnector(hidden_size=64)

        server = TCPEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            device = TCPEdgeDevice(
                device_id=1,
                source_layer=0,
                target_layer=2,
                config=tcp_config,
            )

            activations = torch.randn(2, 4, 64)
            output, timing = device.forward(activations)

            # Verify interface matches SimulatedEdgeDevice
            assert output.shape == activations.shape
            assert "total_network_ms" in timing
            assert "compute_ms" in timing
            assert "total_time_ms" in timing

        finally:
            server.stop()

    def test_edge_device_stats(self, tcp_config):
        """Test statistics tracking."""
        connector = SimpleConnector(hidden_size=64)

        server = TCPEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            device = TCPEdgeDevice(
                device_id=1,
                source_layer=0,
                target_layer=2,
                config=tcp_config,
            )

            # Multiple forward passes
            for _ in range(3):
                activations = torch.randn(2, 4, 64)
                device.forward(activations)

            stats = device.get_stats()
            assert stats["num_transfers"] == 3
            assert stats["total_compute_time_ms"] > 0
            assert stats["total_network_time_ms"] > 0

            # Test reset
            device.reset_stats()
            stats = device.get_stats()
            assert stats["num_transfers"] == 0

        finally:
            server.stop()


class TestMultiConnectorServer:
    """Test multi-connector TCP server."""

    def test_multi_connector_server(self):
        """Test serving multiple connectors."""
        connectors = {
            0: SimpleConnector(hidden_size=64),
            2: SimpleConnector(hidden_size=64),
            4: SimpleConnector(hidden_size=64),
        }

        base_port = get_unique_port(count=10)  # Reserve ports for connectors

        server = MultiConnectorTCPServer(
            connectors=connectors,
            base_port=base_port,
            host="localhost",
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(1.0)  # Give all servers time to start

            # Connect to each connector
            for source_layer in [0, 2, 4]:
                config = TCPConfig(
                    host="localhost",
                    port=base_port + source_layer,
                    timeout=10.0,
                )
                client = TCPEdgeClient(config, source_layer, source_layer + 2)

                activations = torch.randn(2, 4, 64)
                output, metrics = client.send_activations(activations)

                assert output.shape == activations.shape

        finally:
            server.stop()


class TestDistributedLayerSplitter:
    """Test DistributedLayerSplitter."""

    def test_setup_and_process(self):
        """Test setting up and processing through distributed splitter."""
        connectors = {
            0: SimpleConnector(hidden_size=64),
            2: SimpleConnector(hidden_size=64),
        }

        base_port = get_unique_port(count=10)  # Reserve ports for connectors

        server = MultiConnectorTCPServer(
            connectors=connectors,
            base_port=base_port,
            host="localhost",
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(1.0)

            # Create distributed splitter
            config = DistributedLayerSplitConfig(
                host="localhost",
                base_port=base_port,
            )
            splitter = DistributedLayerSplitter(config)

            # Setup with skip mappings
            skip_mappings = [
                (0, 2, None),
                (2, 4, None),
            ]
            splitter.setup_connectors(skip_mappings)

            # Process activations
            for source_layer in [0, 2]:
                activations = torch.randn(2, 4, 64)
                output, timing = splitter.process_connector(source_layer, activations)

                assert output.shape == activations.shape
                assert splitter.has_connector(source_layer)

            # Get stats
            stats = splitter.get_all_stats()
            assert stats["num_edge_devices"] == 2
            assert stats["total_transfers"] == 2

        finally:
            server.stop()

    def test_factory_function(self):
        """Test create_layer_splitter factory."""
        # Test distributed mode
        splitter = create_layer_splitter(
            use_distributed=True,
            distributed_config=DistributedLayerSplitConfig(base_port=get_unique_port()),
        )
        assert isinstance(splitter, DistributedLayerSplitter)

        # Test simulated mode
        from src.collaborative.layer_split import LayerSplitter, LayerSplitConfig
        splitter = create_layer_splitter(
            use_distributed=False,
            simulated_config=LayerSplitConfig(),
        )
        assert isinstance(splitter, LayerSplitter)


class TestWithRealConnectors:
    """Test with real LoRA connectors."""

    @pytest.mark.slow
    def test_lora_connector_over_tcp(self):
        """Test LoRA connector communication over TCP."""
        # Create real LoRA connector
        lora_config = LoRAConfig(rank=4, alpha=8.0)
        connector = LoRAConnector(hidden_size=256, config=lora_config)

        tcp_config = TCPConfig(
            host="localhost",
            port=get_unique_port(),
            timeout=10.0,
        )

        server = TCPEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            client = TCPEdgeClient(tcp_config, source_layer=0, target_layer=2)

            # Simulate activation tensor
            activations = torch.randn(4, 128, 256)  # batch=4, seq=128, hidden=256
            output, metrics = client.send_activations(activations)

            # LoRA output should be small (initialized to near-zero)
            assert output.shape == activations.shape
            assert output.abs().max() < 1.0  # LoRA starts near zero

            # Verify bandwidth calculation
            assert metrics.bandwidth_mbps > 0

        finally:
            server.stop()


class TestConfigIntegration:
    """Test integration with config schema."""

    def test_distributed_config_in_collaborative(self):
        """Test DistributedConfig within CollaborativeConfig."""
        from src.config.schema import CollaborativeConfig, DistributedConfig

        # Test default creation
        collab_config = CollaborativeConfig()
        assert collab_config.distributed.enabled is False
        assert collab_config.distributed.base_port == 50000

        # Test with dict input
        collab_config = CollaborativeConfig(
            enabled=True,
            distributed={
                "enabled": True,
                "host": "192.168.1.1",
                "base_port": 60000,
                "added_latency_ms": 50.0,
            }
        )
        assert collab_config.distributed.enabled is True
        assert collab_config.distributed.host == "192.168.1.1"
        assert collab_config.distributed.base_port == 60000
        assert collab_config.distributed.added_latency_ms == 50.0

    def test_distributed_config_validation(self):
        """Test config validation."""
        from src.config.schema import DistributedConfig

        # Invalid port
        with pytest.raises(ValueError):
            DistributedConfig(base_port=100)  # Too low

        # Negative latency
        with pytest.raises(ValueError):
            DistributedConfig(added_latency_ms=-10.0)

        # Invalid timeout
        with pytest.raises(ValueError):
            DistributedConfig(timeout=0)


class TestTransferMetrics:
    """Test TransferMetrics dataclass."""

    def test_bandwidth_calculation(self):
        """Test bandwidth calculation from metrics."""
        metrics = TransferMetrics(
            tensor_bytes=1_000_000,  # 1MB
            send_time_ms=50.0,
            recv_time_ms=50.0,
            compute_time_ms=10.0,
            total_time_ms=110.0,
        )

        # 2MB transferred (round trip) in 100ms = 160 Mbps
        expected_bandwidth = (2_000_000 * 8 / 1e6) / 0.1
        assert abs(metrics.bandwidth_mbps - expected_bandwidth) < 1.0

    def test_actual_network_time(self):
        """Test actual network time calculation."""
        metrics = TransferMetrics(
            tensor_bytes=1000,
            send_time_ms=30.0,
            recv_time_ms=40.0,
            compute_time_ms=10.0,
            total_time_ms=80.0,
            added_latency_ms=20.0,
        )

        # Actual network time excludes added latency
        assert metrics.actual_network_time_ms == 50.0  # 30 + 40 - 20
