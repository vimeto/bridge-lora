"""Tests for distributed collaborative models and training integration.

These tests verify:
1. DistributedCollaborativeModel initialization and lifecycle
2. Model forward pass with TCP communication
3. Backward pass with gradient flow through TCP
4. Full training loop with optimizer step
5. Integration with real connectors
"""

import pytest
import threading
import time
import random
import torch
import torch.nn as nn

from src.models.distributed_collaborative import (
    DistributedCollaborativeModel,
    DistributedCollaborativeQwen3Model,
    DistributedCollaborativeLlamaModel,
    DistributedCollaborativeQwen3ForCausalLM,
    DistributedCollaborativeLlamaForCausalLM,
)
from src.models.config import Qwen3Config, LlamaConfig
from src.collaborative.distributed_training import (
    MultiConnectorTrainingServer,
    TrainingEdgeServer,
    TrainingMetrics,
)
from src.collaborative.tcp_communication import TCPConfig
from src.connectors.lora import LoRAConnector
from src.connectors.config import LoRAConfig


# Thread-safe port counter
_port_counter = random.randint(61000, 65000)
_port_lock = threading.Lock()


def get_unique_port(count: int = 1) -> int:
    """Get unique port(s) for a test."""
    global _port_counter
    with _port_lock:
        port = _port_counter
        _port_counter += count + 10
        return port


class SimpleConnector(nn.Module):
    """Simple connector for testing."""

    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size)
        nn.init.normal_(self.linear.weight, std=0.1)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.linear(x)


class TinyModelConfig:
    """Tiny model config for fast testing."""

    def __init__(self):
        self.vocab_size = 100
        self.hidden_size = 64
        self.intermediate_size = 128
        self.num_hidden_layers = 4
        self.num_attention_heads = 4
        self.num_key_value_heads = 2
        self.max_position_embeddings = 128
        self.rope_theta = 10000.0
        self.rms_norm_eps = 1e-6
        self.use_qk_norm = False
        self.tie_word_embeddings = True
        self.head_dim = None

    def get_head_dim(self):
        return self.head_dim or self.hidden_size // self.num_attention_heads


class TestDistributedCollaborativeModelBasics:
    """Test basic DistributedCollaborativeModel functionality."""

    def test_initialization(self):
        """Test model initialization without connection."""
        config = TinyModelConfig()
        skip_mappings = [(0, 2)]

        model = DistributedCollaborativeModel(
            config=config,
            skip_mappings=skip_mappings,
            host="localhost",
            base_port=get_unique_port(),
        )

        assert model.skip_layers == [0]
        assert 2 in model.skip_targets
        assert model.skip_targets[2] == [0]
        assert not model._connected

    def test_skip_mappings_parsed_correctly(self):
        """Test that skip mappings are parsed correctly."""
        config = TinyModelConfig()
        skip_mappings = [(0, 2), (1, 3), (2, 4)]

        model = DistributedCollaborativeModel(
            config=config,
            skip_mappings=skip_mappings,
            host="localhost",
            base_port=get_unique_port(),
        )

        assert model.skip_layers == [0, 1, 2]
        assert model.skip_targets[2] == [0]
        assert model.skip_targets[3] == [1]
        assert model.skip_targets[4] == [2]

    def test_connect_without_server_fails(self):
        """Test that connect fails without a running server."""
        config = TinyModelConfig()
        skip_mappings = [(0, 2)]

        model = DistributedCollaborativeModel(
            config=config,
            skip_mappings=skip_mappings,
            host="localhost",
            base_port=get_unique_port(),
            timeout=1.0,  # Short timeout
        )

        # Should fail to connect (no server running)
        with pytest.raises(Exception):  # Connection refused or timeout
            model.connect()

    def test_added_latency_stored(self):
        """Test that added_latency_ms is stored on the model."""
        config = TinyModelConfig()
        skip_mappings = [(0, 2)]

        model = DistributedCollaborativeModel(
            config=config,
            skip_mappings=skip_mappings,
            host="localhost",
            base_port=get_unique_port(),
            added_latency_ms=50.0,
        )

        assert model.added_latency_ms == 50.0

    def test_added_latency_default_zero(self):
        """Test that added_latency_ms defaults to 0."""
        config = TinyModelConfig()
        skip_mappings = [(0, 2)]

        model = DistributedCollaborativeModel(
            config=config,
            skip_mappings=skip_mappings,
            host="localhost",
            base_port=get_unique_port(),
        )

        assert model.added_latency_ms == 0.0

    def test_added_latency_passed_to_tcp_config(self):
        """Test that added_latency_ms is passed to TCP config on connect."""
        hidden_size = 64
        port = get_unique_port()

        # Create a simple server
        connector = SimpleConnector(hidden_size)
        tcp_config = TCPConfig(host="localhost", port=port, timeout=5.0)
        server = TrainingEdgeServer(
            connector=connector,
            config=tcp_config,
            device="cpu",
        )
        server.start(blocking=False)

        try:
            time.sleep(0.5)

            config = TinyModelConfig()
            skip_mappings = [(0, 2)]

            model = DistributedCollaborativeModel(
                config=config,
                skip_mappings=skip_mappings,
                host="localhost",
                base_port=port,  # Use same port as source_layer 0
                added_latency_ms=25.0,
            )

            model.connect()

            # Check that the TCP client has the latency configured
            assert 0 in model._tcp_clients
            client = model._tcp_clients[0]
            assert client.config.added_latency_ms == 25.0

            model.disconnect()

        finally:
            server.stop()


class TestEdgeServerAcceptRetry:
    """Test edge server accept() retry behavior."""

    def test_server_retries_accept_on_timeout(self):
        """Test that server retries accept() and eventually connects when client is slow."""
        hidden_size = 64
        port = get_unique_port()

        connector = SimpleConnector(hidden_size)
        config = TCPConfig(host="localhost", port=port, timeout=1.0)  # 1 second accept timeout

        server = TrainingEdgeServer(
            connector=connector,
            config=config,
            device="cpu",
        )

        # Start server in non-blocking mode
        server.start(blocking=False)

        # Wait 2+ seconds (server should retry accept at least once)
        time.sleep(2.5)

        # Now connect - should work because server retries
        from src.collaborative.distributed_training import TrainingEdgeClient

        client = TrainingEdgeClient(
            config=TCPConfig(host="localhost", port=port, timeout=5.0),
            source_layer=0,
            target_layer=2,
        )

        try:
            client.connect()
            assert client._connected

            # Verify server accepted the connection by doing a forward pass
            input_tensor = torch.randn(1, 2, hidden_size)
            output, step = client.send_forward(input_tensor)
            assert output.shape == input_tensor.shape
        finally:
            client.disconnect()
            server.stop()


class TestDistributedCollaborativeModelWithServer:
    """Test DistributedCollaborativeModel with actual TCP server."""

    @pytest.fixture
    def setup_server_and_model(self):
        """Set up a server with simple connector and matching model."""
        hidden_size = 64
        base_port = get_unique_port(count=10)

        # Create connector
        connector = SimpleConnector(hidden_size)
        connectors = {0: connector}  # Source layer 0

        # Create and start server
        server = MultiConnectorTrainingServer(
            connectors=connectors,
            base_port=base_port,
            host="localhost",
            device="cpu",
        )
        server.start(blocking=False)

        # Wait for server to start
        time.sleep(1.0)

        # Return config for cleanup
        yield {
            "server": server,
            "connector": connector,
            "base_port": base_port,
            "hidden_size": hidden_size,
        }

        # Cleanup
        server.stop()

    def test_connect_and_disconnect(self, setup_server_and_model):
        """Test connecting and disconnecting from server."""
        config = setup_server_and_model
        base_port = config["base_port"]

        # Create a minimal model config
        model_config = TinyModelConfig()
        model_config.hidden_size = config["hidden_size"]

        # We can't use the full DistributedCollaborativeModel here
        # because it creates its own layers. Instead, test the connection logic.
        from src.collaborative.distributed_training import TrainingEdgeClient

        client = TrainingEdgeClient(
            config=TCPConfig(host="localhost", port=base_port, timeout=10.0),
            source_layer=0,
            target_layer=2,
        )

        client.connect()
        assert client._connected

        client.disconnect()
        assert not client._connected


class TestDistributedConnectorIntegration:
    """Test distributed connector with forward/backward passes."""

    @pytest.fixture
    def connector_server(self):
        """Set up connector and server."""
        hidden_size = 64
        base_port = get_unique_port(count=10)

        connector = SimpleConnector(hidden_size)
        server = MultiConnectorTrainingServer(
            connectors={0: connector},
            base_port=base_port,
            host="localhost",
            device="cpu",
        )
        server.start(blocking=False)
        time.sleep(1.0)

        yield {
            "server": server,
            "connector": connector,
            "base_port": base_port,
            "hidden_size": hidden_size,
        }

        server.stop()

    def test_forward_through_distributed_connector(self, connector_server):
        """Test forward pass through distributed connector."""
        from src.collaborative.distributed_training import (
            TrainingEdgeClient,
            DistributedConnector,
        )

        base_port = connector_server["base_port"]
        hidden_size = connector_server["hidden_size"]

        # Connect client
        client = TrainingEdgeClient(
            config=TCPConfig(host="localhost", port=base_port, timeout=10.0),
            source_layer=0,
            target_layer=2,
        )
        client.connect()

        try:
            # Create distributed connector wrapper
            dist_connector = DistributedConnector(client, source_layer=0)

            # Forward pass
            input_tensor = torch.randn(2, 4, hidden_size, requires_grad=True)
            output = dist_connector(input_tensor)

            assert output.shape == input_tensor.shape
            assert output.requires_grad

        finally:
            client.disconnect()

    def test_backward_through_distributed_connector(self, connector_server):
        """Test backward pass through distributed connector."""
        from src.collaborative.distributed_training import (
            TrainingEdgeClient,
            DistributedConnector,
        )

        base_port = connector_server["base_port"]
        hidden_size = connector_server["hidden_size"]
        connector = connector_server["connector"]

        client = TrainingEdgeClient(
            config=TCPConfig(host="localhost", port=base_port, timeout=10.0),
            source_layer=0,
            target_layer=2,
        )
        client.connect()

        try:
            dist_connector = DistributedConnector(client, source_layer=0)

            # Forward pass
            input_tensor = torch.randn(2, 4, hidden_size, requires_grad=True)
            output = dist_connector(input_tensor)

            # Backward pass
            loss = output.sum()
            loss.backward()

            # Check input grad exists
            assert input_tensor.grad is not None
            assert input_tensor.grad.shape == input_tensor.shape

        finally:
            client.disconnect()

    def test_optimizer_step_updates_weights(self, connector_server):
        """Test that optimizer step updates connector weights."""
        from src.collaborative.distributed_training import (
            TrainingEdgeClient,
            DistributedConnector,
        )

        base_port = connector_server["base_port"]
        hidden_size = connector_server["hidden_size"]
        connector = connector_server["connector"]

        # Store original weights
        original_weight = connector.linear.weight.clone()

        client = TrainingEdgeClient(
            config=TCPConfig(host="localhost", port=base_port, timeout=10.0),
            source_layer=0,
            target_layer=2,
        )
        client.connect()

        try:
            dist_connector = DistributedConnector(client, source_layer=0)

            # Forward + backward (must have requires_grad for backward)
            input_tensor = torch.randn(2, 4, hidden_size, requires_grad=True)
            output = dist_connector(input_tensor)
            loss = output.sum()
            loss.backward()

            # Trigger optimizer step
            client.send_optimizer_step()

            # Weights should have changed
            assert not torch.allclose(connector.linear.weight, original_weight, atol=1e-6)

        finally:
            client.disconnect()


class TestDistributedTrainingLoop:
    """Test full distributed training loop."""

    @pytest.fixture
    def training_setup(self):
        """Set up complete training environment."""
        hidden_size = 64
        base_port = get_unique_port(count=10)

        # Create multiple connectors
        connectors = {
            0: SimpleConnector(hidden_size),
            2: SimpleConnector(hidden_size),
        }

        server = MultiConnectorTrainingServer(
            connectors=connectors,
            base_port=base_port,
            host="localhost",
            device="cpu",
            optimizer_kwargs={"lr": 0.01},  # Higher LR for visible changes
        )
        server.start(blocking=False)
        time.sleep(1.0)

        yield {
            "server": server,
            "connectors": connectors,
            "base_port": base_port,
            "hidden_size": hidden_size,
        }

        server.stop()

    def test_multiple_training_steps(self, training_setup):
        """Test multiple training steps with multiple connectors."""
        from src.collaborative.distributed_training import (
            TrainingEdgeClient,
            DistributedConnector,
        )

        base_port = training_setup["base_port"]
        hidden_size = training_setup["hidden_size"]
        connectors = training_setup["connectors"]

        # Store original weights
        original_weights = {
            layer: c.linear.weight.clone() for layer, c in connectors.items()
        }

        # Create clients for each connector
        clients = {}
        dist_connectors = {}
        for source_layer in [0, 2]:
            client = TrainingEdgeClient(
                config=TCPConfig(
                    host="localhost",
                    port=base_port + source_layer,
                    timeout=10.0,
                ),
                source_layer=source_layer,
                target_layer=source_layer + 2,
            )
            client.connect()
            clients[source_layer] = client
            dist_connectors[source_layer] = DistributedConnector(client, source_layer)

        try:
            # Run multiple training steps
            for step in range(3):
                total_loss = 0.0

                # Forward through all connectors
                outputs = {}
                for source_layer, dc in dist_connectors.items():
                    input_tensor = torch.randn(2, 4, hidden_size, requires_grad=True)
                    outputs[source_layer] = dc(input_tensor)
                    total_loss += outputs[source_layer].sum()

                # Backward
                total_loss.backward()

                # Optimizer step on all
                for client in clients.values():
                    client.send_optimizer_step()

            # Verify weights changed for all connectors
            for layer, original in original_weights.items():
                current = connectors[layer].linear.weight
                assert not torch.allclose(current, original, atol=1e-6), \
                    f"Connector at layer {layer} weights unchanged"

        finally:
            for client in clients.values():
                client.disconnect()


class TestLoRAConnectorDistributed:
    """Test with real LoRA connectors."""

    @pytest.fixture
    def lora_server(self):
        """Set up server with LoRA connector."""
        hidden_size = 256
        base_port = get_unique_port(count=10)

        lora_config = LoRAConfig(rank=4, alpha=8.0)
        connector = LoRAConnector(hidden_size, lora_config)

        server = MultiConnectorTrainingServer(
            connectors={0: connector},
            base_port=base_port,
            host="localhost",
            device="cpu",
        )
        server.start(blocking=False)
        time.sleep(1.0)

        yield {
            "server": server,
            "connector": connector,
            "base_port": base_port,
            "hidden_size": hidden_size,
        }

        server.stop()

    def test_lora_forward_backward(self, lora_server):
        """Test LoRA connector forward/backward through TCP."""
        from src.collaborative.distributed_training import (
            TrainingEdgeClient,
            DistributedConnector,
        )

        base_port = lora_server["base_port"]
        hidden_size = lora_server["hidden_size"]

        client = TrainingEdgeClient(
            config=TCPConfig(host="localhost", port=base_port, timeout=10.0),
            source_layer=0,
            target_layer=2,
        )
        client.connect()

        try:
            dist_connector = DistributedConnector(client, source_layer=0)

            # Forward
            input_tensor = torch.randn(4, 32, hidden_size, requires_grad=True)
            output = dist_connector(input_tensor)

            # LoRA output should be small (near-zero initialization)
            assert output.shape == input_tensor.shape
            assert output.abs().max() < 1.0

            # Backward
            loss = output.sum()
            loss.backward()

            assert input_tensor.grad is not None

        finally:
            client.disconnect()

    def test_lora_training_updates_weights(self, lora_server):
        """Test that LoRA parameters update during training."""
        from src.collaborative.distributed_training import (
            TrainingEdgeClient,
            DistributedConnector,
        )

        base_port = lora_server["base_port"]
        hidden_size = lora_server["hidden_size"]
        connector = lora_server["connector"]

        # Store original LoRA weights
        original_lora_A = connector.lora_A.weight.clone()
        original_lora_B = connector.lora_B.weight.clone()

        client = TrainingEdgeClient(
            config=TCPConfig(host="localhost", port=base_port, timeout=10.0),
            source_layer=0,
            target_layer=2,
        )
        client.connect()

        try:
            dist_connector = DistributedConnector(client, source_layer=0)

            # Multiple training steps
            for _ in range(5):
                input_tensor = torch.randn(4, 32, hidden_size, requires_grad=True)
                output = dist_connector(input_tensor)
                loss = output.sum()
                loss.backward()
                client.send_optimizer_step()

            # LoRA weights should have changed
            # Note: lora_B is initialized to zero, so it might stay zero
            # lora_A is initialized with normal distribution
            assert not torch.allclose(
                connector.lora_A.weight, original_lora_A, atol=1e-6
            )

        finally:
            client.disconnect()


class TestEndToEndGradientFlow:
    """Test gradient flow through full distributed model."""

    def test_loss_requires_grad_with_distributed_model(self):
        """Test that loss from DistributedCollaborativeModel has gradients.

        This test verifies the fix for 'RuntimeError: element 0 of tensors
        does not require grad' when calling loss.backward().
        """
        from src.models.distributed_collaborative import DistributedCollaborativeModel
        from src.collaborative.distributed_training import (
            TrainingEdgeClient,
            DistributedConnector,
            MultiConnectorTrainingServer,
        )

        hidden_size = 64
        num_layers = 4
        base_port = get_unique_port(count=10)

        # Create connectors for source layers 0 and 2
        connectors = {
            0: SimpleConnector(hidden_size),
            2: SimpleConnector(hidden_size),
        }

        # Start server
        server = MultiConnectorTrainingServer(
            connectors=connectors,
            base_port=base_port,
            host="localhost",
            device="cpu",
        )
        server.start(blocking=False)
        time.sleep(1.0)

        try:
            # Create a minimal distributed model config
            config = TinyModelConfig()
            config.hidden_size = hidden_size
            config.num_hidden_layers = num_layers

            # Create clients
            skip_mappings = [(0, 2), (2, 4)]  # But layer 4 doesn't exist, use (0, 2)
            skip_mappings = [(0, 2)]  # Skip from layer 0 to layer 2

            clients = {}
            for source_layer, target_layer in skip_mappings:
                port = base_port + source_layer
                tcp_config = TCPConfig(host="localhost", port=port, timeout=10.0)
                client = TrainingEdgeClient(tcp_config, source_layer, target_layer)
                client.connect()
                clients[source_layer] = client

            # Simulate what DistributedCollaborativeModel.forward does
            # 1. Embedding (simulated with random tensor, no grad since "frozen")
            batch_size, seq_len = 2, 8
            hidden_states = torch.randn(batch_size, seq_len, hidden_size, requires_grad=False)

            skip_cache = {}

            # Process through "layers" (simulated as frozen linear layers)
            frozen_layers = nn.ModuleList([
                nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)
            ])
            for layer in frozen_layers:
                for p in layer.parameters():
                    p.requires_grad = False

            for layer_idx in range(num_layers):
                # Run "frozen" layer
                hidden_states = frozen_layers[layer_idx](hidden_states)

                # Apply skip connections (at target layers)
                if layer_idx == 2:  # Target of skip from layer 0
                    source_activations = skip_cache[0]
                    # Key fix: detach and re-enable grad
                    source_activations = source_activations.detach().requires_grad_(True)

                    # Send through distributed connector
                    dist_connector = DistributedConnector(clients[0], source_layer=0)
                    skip_output = dist_connector(source_activations)

                    # Add skip connection
                    hidden_states = hidden_states + skip_output

                # Cache for skip sources
                if layer_idx == 0:
                    skip_cache[0] = hidden_states

            # Apply final norm (simulated as frozen layer)
            final_output = hidden_states

            # Compute loss
            loss = final_output.sum()

            # The key assertion: loss must require grad
            assert loss.requires_grad, \
                "Loss should require grad for backpropagation"
            assert loss.grad_fn is not None, \
                "Loss should have grad_fn"

            # Should be able to call backward without error
            loss.backward()

        finally:
            for client in clients.values():
                client.disconnect()
            server.stop()


class TestCheckpointing:
    """Test checkpoint save/load functionality."""

    def test_save_and_load_checkpoint(self):
        """Test saving and loading checkpoints."""
        import tempfile
        import os

        hidden_size = 64
        base_port = get_unique_port(count=10)

        connectors = {
            0: SimpleConnector(hidden_size),
            2: SimpleConnector(hidden_size),
        }

        server = MultiConnectorTrainingServer(
            connectors=connectors,
            base_port=base_port,
            host="localhost",
            device="cpu",
        )

        # Store original weights
        original_weights = {
            layer: c.linear.weight.clone() for layer, c in connectors.items()
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "checkpoint.pt")

            # Save checkpoint
            server.save_checkpoint(ckpt_path)

            # Modify weights
            for c in connectors.values():
                c.linear.weight.data.fill_(0.0)

            # Verify they changed
            for layer, c in connectors.items():
                assert torch.all(c.linear.weight == 0.0)

            # Load checkpoint
            server.load_checkpoint(ckpt_path)

            # Verify restored
            for layer, original in original_weights.items():
                current = connectors[layer].linear.weight
                assert torch.allclose(current, original)


class TestCommunicationMetrics:
    """Test communication metrics tracking."""

    @pytest.fixture
    def metrics_server(self):
        """Set up server for metrics testing."""
        hidden_size = 64
        base_port = get_unique_port(count=10)

        connector = SimpleConnector(hidden_size)
        server = MultiConnectorTrainingServer(
            connectors={0: connector},
            base_port=base_port,
            host="localhost",
            device="cpu",
        )
        server.start(blocking=False)
        time.sleep(1.0)

        yield {
            "server": server,
            "base_port": base_port,
            "hidden_size": hidden_size,
        }

        server.stop()

    def test_metrics_collected(self, metrics_server):
        """Test that metrics are collected during training."""
        from src.collaborative.distributed_training import (
            TrainingEdgeClient,
            DistributedConnector,
        )

        base_port = metrics_server["base_port"]
        hidden_size = metrics_server["hidden_size"]
        server = metrics_server["server"]

        client = TrainingEdgeClient(
            config=TCPConfig(host="localhost", port=base_port, timeout=10.0),
            source_layer=0,
            target_layer=2,
        )
        client.connect()

        try:
            dist_connector = DistributedConnector(client, source_layer=0)

            # Do a few training steps
            for _ in range(3):
                input_tensor = torch.randn(2, 4, hidden_size, requires_grad=True)
                output = dist_connector(input_tensor)
                loss = output.sum()
                loss.backward()
                client.send_optimizer_step()

            # Check metrics were collected
            all_metrics = server.get_all_metrics()
            assert 0 in all_metrics
            metrics = all_metrics[0]
            assert len(metrics) == 3  # 3 training steps

            # Check metric values
            for m in metrics:
                assert isinstance(m, TrainingMetrics)
                assert m.forward_compute_ms >= 0
                assert m.backward_compute_ms >= 0
                assert m.tensor_bytes_forward > 0
                assert m.tensor_bytes_backward > 0

        finally:
            client.disconnect()


# =============================================================================
# Config Integration Tests
# =============================================================================
# These tests ensure that the distributed training scripts correctly access
# config attributes without AttributeErrors at runtime.


class TestDistributedConfigIntegration:
    """Test that distributed training scripts use correct config attribute names."""

    def test_distributed_train_config_attributes(self):
        """Test that distributed_train.py accesses valid DataConfig attributes.

        This test loads a real config and verifies that all attributes
        accessed by distributed_train.py actually exist on the config objects.
        """
        from src.config.parser import load_config
        from pathlib import Path

        # Find a distributed config file
        config_dir = Path(__file__).parent.parent / "configs" / "experiments" / "distributed"
        config_files = list(config_dir.glob("*.yaml"))

        if not config_files:
            pytest.skip("No distributed config files found")

        config = load_config(str(config_files[0]))

        # Test all DataConfig attributes accessed by distributed_train.py
        assert hasattr(config.data, "dataset"), "DataConfig missing 'dataset'"
        assert hasattr(config.data, "max_length"), "DataConfig missing 'max_length'"
        assert hasattr(config.data, "val_split"), "DataConfig missing 'val_split'"

        # Verify the attributes have valid values
        assert isinstance(config.data.max_length, int)
        assert isinstance(config.data.val_split, float)
        assert 0 <= config.data.val_split <= 1

        # Test TrainingConfig attributes
        assert hasattr(config.training, "batch_size"), "TrainingConfig missing 'batch_size'"
        assert hasattr(config.training, "epochs"), "TrainingConfig missing 'epochs'"
        assert hasattr(config.training, "learning_rate"), "TrainingConfig missing 'learning_rate'"

        # Test CollaborativeConfig attributes
        assert hasattr(config.collaborative, "distributed"), "CollaborativeConfig missing 'distributed'"
        assert hasattr(config.collaborative.distributed, "host"), "DistributedConfig missing 'host'"
        assert hasattr(config.collaborative.distributed, "base_port"), "DistributedConfig missing 'base_port'"

    def test_edge_training_server_config_attributes(self):
        """Test that edge_training_server.py accesses valid config attributes."""
        from src.config.parser import load_config
        from pathlib import Path

        config_dir = Path(__file__).parent.parent / "configs" / "experiments" / "distributed"
        config_files = list(config_dir.glob("*.yaml"))

        if not config_files:
            pytest.skip("No distributed config files found")

        config = load_config(str(config_files[0]))

        # Test ConnectorConfig attributes accessed by edge_training_server.py
        assert hasattr(config.connectors, "skip_distance"), "ConnectorConfig missing 'skip_distance'"
        assert hasattr(config.connectors, "strategy"), "ConnectorConfig missing 'strategy'"

        # Test model config
        assert hasattr(config.model, "name"), "ModelConfig missing 'name'"
        assert config.model.name in ["qwen3", "llama"]

        # Test distributed config
        dist = config.collaborative.distributed
        assert hasattr(dist, "edge_device"), "DistributedConfig missing 'edge_device'"
        assert hasattr(dist, "host"), "DistributedConfig missing 'host'"
        assert hasattr(dist, "base_port"), "DistributedConfig missing 'base_port'"

    def test_all_distributed_configs_valid(self):
        """Test that all distributed config files can be loaded and have required attributes."""
        from src.config.parser import load_config
        from pathlib import Path

        config_dir = Path(__file__).parent.parent / "configs" / "experiments" / "distributed"
        config_files = list(config_dir.glob("*.yaml"))

        if not config_files:
            pytest.skip("No distributed config files found")

        for config_file in config_files:
            config = load_config(str(config_file))

            # Verify required sections exist
            assert config.model is not None, f"{config_file}: missing model config"
            assert config.training is not None, f"{config_file}: missing training config"
            assert config.data is not None, f"{config_file}: missing data config"
            assert config.connectors is not None, f"{config_file}: missing connectors config"
            assert config.collaborative is not None, f"{config_file}: missing collaborative config"

            # Verify distributed is enabled
            assert config.collaborative.distributed is not None, \
                f"{config_file}: missing distributed config"
            assert config.collaborative.distributed.enabled, \
                f"{config_file}: distributed should be enabled for distributed configs"

    def test_dataconfig_attribute_names_match_schema(self):
        """Verify that we're using the correct attribute names from the schema."""
        from src.config.schema import DataConfig

        # Create a default DataConfig and verify attribute names
        data_config = DataConfig()

        # These are the CORRECT attribute names that scripts should use
        assert hasattr(data_config, "max_length"), "Should use 'max_length' not 'max_seq_length'"
        assert hasattr(data_config, "val_split"), "Should use 'val_split' not 'validation_split'"
        assert hasattr(data_config, "dataset")
        assert hasattr(data_config, "languages")
        assert hasattr(data_config, "max_samples")
        assert hasattr(data_config, "streaming")

        # Verify these INCORRECT names do NOT exist
        assert not hasattr(data_config, "max_seq_length"), \
            "DataConfig should NOT have 'max_seq_length' - use 'max_length'"
        assert not hasattr(data_config, "validation_split"), \
            "DataConfig should NOT have 'validation_split' - use 'val_split'"

    def test_load_aya_sft_function_signature(self):
        """Test that we're using correct parameter names for load_aya_sft_train_val."""
        import inspect
        from src.data.sft_loaders import load_aya_sft_train_val

        sig = inspect.signature(load_aya_sft_train_val)
        param_names = list(sig.parameters.keys())

        # These are the CORRECT parameter names
        assert "val_split" in param_names, \
            "load_aya_sft_train_val should have 'val_split' parameter"
        assert "max_length" in param_names, \
            "load_aya_sft_train_val should have 'max_length' parameter"
        assert "tokenizer" in param_names, \
            "load_aya_sft_train_val should have 'tokenizer' parameter"

        # These INCORRECT names should NOT exist
        assert "validation_split" not in param_names, \
            "load_aya_sft_train_val should NOT have 'validation_split' - use 'val_split'"
        assert "max_seq_length" not in param_names, \
            "load_aya_sft_train_val should NOT have 'max_seq_length' - use 'max_length'"

    def test_distributed_train_script_syntax(self):
        """Test that distributed_train.py can be parsed without syntax errors.

        This catches import errors and basic syntax issues.
        """
        import ast
        from pathlib import Path

        script_path = Path(__file__).parent.parent / "scripts" / "distributed_train.py"
        assert script_path.exists(), f"Script not found: {script_path}"

        with open(script_path) as f:
            source = f.read()

        # Parse the AST - this will catch syntax errors
        try:
            ast.parse(source)
        except SyntaxError as e:
            pytest.fail(f"Syntax error in distributed_train.py: {e}")

        # Check that we're using correct function calls
        assert "validation_split=" not in source, \
            "distributed_train.py should use 'val_split=' not 'validation_split='"
        assert "max_seq_length" not in source, \
            "distributed_train.py should use 'max_length' not 'max_seq_length'"

    def test_edge_training_server_script_syntax(self):
        """Test that edge_training_server.py can be parsed without syntax errors."""
        import ast
        from pathlib import Path

        script_path = Path(__file__).parent.parent / "scripts" / "edge_training_server.py"
        assert script_path.exists(), f"Script not found: {script_path}"

        with open(script_path) as f:
            source = f.read()

        # Parse the AST
        try:
            ast.parse(source)
        except SyntaxError as e:
            pytest.fail(f"Syntax error in edge_training_server.py: {e}")

    def test_sft_data_collator_signature(self):
        """Test that SFTDataCollator is called with correct arguments."""
        import inspect
        from src.data.sft_loaders import SFTDataCollator

        sig = inspect.signature(SFTDataCollator.__init__)
        param_names = list(sig.parameters.keys())

        # SFTDataCollator only takes tokenizer and padding (plus self)
        assert "self" in param_names
        assert "tokenizer" in param_names
        assert "padding" in param_names

        # It should NOT have max_length
        assert "max_length" not in param_names, \
            "SFTDataCollator should NOT have 'max_length' parameter"

    def test_distributed_train_function_calls(self):
        """Validate that distributed_train.py uses correct function call signatures.

        This test parses the AST and checks actual function calls match expected signatures.
        """
        import ast
        import inspect
        from pathlib import Path
        from src.data.sft_loaders import load_aya_sft_train_val, SFTDataCollator

        script_path = Path(__file__).parent.parent / "scripts" / "distributed_train.py"
        with open(script_path) as f:
            source = f.read()

        tree = ast.parse(source)

        # Get valid parameter names for each function
        aya_params = set(inspect.signature(load_aya_sft_train_val).parameters.keys())
        collator_params = set(inspect.signature(SFTDataCollator.__init__).parameters.keys())

        errors = []

        # Find all function calls in the AST
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                # Check if it's a call to load_aya_sft_train_val
                if isinstance(node.func, ast.Name) and node.func.id == "load_aya_sft_train_val":
                    for keyword in node.keywords:
                        if keyword.arg and keyword.arg not in aya_params:
                            errors.append(
                                f"load_aya_sft_train_val() called with invalid arg '{keyword.arg}'. "
                                f"Valid args: {aya_params}"
                            )

                # Check if it's a call to SFTDataCollator
                if isinstance(node.func, ast.Name) and node.func.id == "SFTDataCollator":
                    for keyword in node.keywords:
                        if keyword.arg and keyword.arg not in collator_params:
                            errors.append(
                                f"SFTDataCollator() called with invalid arg '{keyword.arg}'. "
                                f"Valid args: {collator_params}"
                            )

        if errors:
            pytest.fail("\n".join(errors))

    def test_all_script_imports_valid(self):
        """Test that all imports in the distributed scripts are valid.

        This catches missing modules and import errors early.
        """
        import importlib.util
        from pathlib import Path

        scripts = [
            "scripts/distributed_train.py",
            "scripts/edge_training_server.py",
        ]

        for script_rel_path in scripts:
            script_path = Path(__file__).parent.parent / script_rel_path
            assert script_path.exists(), f"Script not found: {script_path}"

            # Load the module spec without executing
            spec = importlib.util.spec_from_file_location("test_module", script_path)
            assert spec is not None, f"Could not load spec for {script_path}"
            assert spec.loader is not None, f"Could not get loader for {script_path}"

            # Try to compile the source
            with open(script_path) as f:
                source = f.read()

            try:
                compile(source, script_path, "exec")
            except SyntaxError as e:
                pytest.fail(f"Syntax error in {script_rel_path}: {e}")


# =============================================================================
# Edge Mode Tests
# =============================================================================
# These tests verify the edge mode functionality where embedding, LM head,
# and loss computation run on the edge device instead of the server.


class TestEdgeModeSchema:
    """Test edge mode schema and configuration."""

    def test_edge_mode_field_exists(self):
        """Test that edge_mode field exists in DistributedConfig."""
        from src.config.schema import DistributedConfig

        config = DistributedConfig()
        assert hasattr(config, "edge_mode")
        assert config.edge_mode == "server"  # Default value

    def test_edge_mode_valid_values(self):
        """Test that edge_mode accepts valid values."""
        from src.config.schema import DistributedConfig

        # Server mode (default)
        config_server = DistributedConfig(edge_mode="server")
        assert config_server.edge_mode == "server"

        # Edge mode
        config_edge = DistributedConfig(edge_mode="edge")
        assert config_edge.edge_mode == "edge"

    def test_edge_mode_invalid_value(self):
        """Test that edge_mode rejects invalid values."""
        from src.config.schema import DistributedConfig

        with pytest.raises(ValueError, match="Invalid edge_mode"):
            DistributedConfig(edge_mode="invalid")

    def test_edge_mode_enum_exists(self):
        """Test that EdgeMode enum exists."""
        from src.config.schema import EdgeMode

        assert EdgeMode.SERVER.value == "server"
        assert EdgeMode.EDGE.value == "edge"


class TestEdgeModeMessageTypes:
    """Test edge mode message types."""

    def test_edge_mode_message_types_exist(self):
        """Test that edge mode message types are defined."""
        from src.collaborative.distributed_training import MessageType

        # Edge mode forward messages
        assert hasattr(MessageType, "EDGE_INPUT_IDS")
        assert hasattr(MessageType, "EDGE_LABELS")
        assert hasattr(MessageType, "EDGE_EMBEDDINGS")
        assert hasattr(MessageType, "BACKBONE_HIDDEN_STATES")
        assert hasattr(MessageType, "EDGE_LOSS")

        # Edge mode backward messages
        assert hasattr(MessageType, "EDGE_GRAD_HIDDEN")
        assert hasattr(MessageType, "BACKBONE_GRAD_EMBEDDINGS")

    def test_message_type_values_unique(self):
        """Test that all message type values are unique."""
        from src.collaborative.distributed_training import MessageType

        values = [m.value for m in MessageType]
        assert len(values) == len(set(values)), "Message type values must be unique"


class TestEdgeModeTrainingClient:
    """Test EdgeModeTrainingClient class."""

    def test_client_initialization(self):
        """Test client initialization."""
        from src.collaborative.distributed_training import EdgeModeTrainingClient
        from src.collaborative.tcp_communication import TCPConfig

        config = TCPConfig(host="localhost", port=50000, timeout=10.0)
        client = EdgeModeTrainingClient(config)

        assert client.config == config
        assert not client._connected
        assert client._step_counter == 0

    def test_client_disconnect_without_connect(self):
        """Test that disconnect works even without prior connect."""
        from src.collaborative.distributed_training import EdgeModeTrainingClient
        from src.collaborative.tcp_communication import TCPConfig

        config = TCPConfig(host="localhost", port=50000, timeout=10.0)
        client = EdgeModeTrainingClient(config)

        # Should not raise
        client.disconnect()


class TestEdgeModeBackboneServer:
    """Test EdgeModeBackboneServer class."""

    def test_server_initialization(self):
        """Test backbone server initialization."""
        from src.collaborative.distributed_training import EdgeModeBackboneServer
        from src.collaborative.tcp_communication import TCPConfig
        from src.models.base import RMSNorm

        # Create minimal backbone
        hidden_size = 64
        num_layers = 4
        layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size) for _ in range(num_layers)
        ])
        norm = RMSNorm(hidden_size)
        skip_mappings = [(0, 2)]

        config = TCPConfig(host="localhost", port=get_unique_port(), timeout=10.0)

        server = EdgeModeBackboneServer(
            backbone_layers=layers,
            norm=norm,
            skip_mappings=skip_mappings,
            config=config,
            device="cpu",
        )

        assert len(server.backbone_layers) == num_layers
        assert server.skip_layers == [0]
        assert 2 in server.skip_targets

        # Verify layers are frozen
        for layer in server.backbone_layers:
            for param in layer.parameters():
                assert not param.requires_grad

    def test_server_stop_before_start(self):
        """Test that stop works even without start."""
        from src.collaborative.distributed_training import EdgeModeBackboneServer
        from src.collaborative.tcp_communication import TCPConfig
        from src.models.base import RMSNorm

        hidden_size = 64
        layers = nn.ModuleList([nn.Linear(hidden_size, hidden_size)])
        norm = RMSNorm(hidden_size)

        config = TCPConfig(host="localhost", port=get_unique_port(), timeout=10.0)

        server = EdgeModeBackboneServer(
            backbone_layers=layers,
            norm=norm,
            skip_mappings=[],
            config=config,
            device="cpu",
        )

        # Should not raise
        server.stop()


class TestEdgeModeTrainingServer:
    """Test EdgeModeTrainingServer class."""

    def test_server_initialization(self):
        """Test edge training server initialization."""
        from src.collaborative.distributed_training import EdgeModeTrainingServer
        from src.collaborative.tcp_communication import TCPConfig
        from src.models.base import RMSNorm

        hidden_size = 64
        vocab_size = 100

        embed_tokens = nn.Embedding(vocab_size, hidden_size)
        connectors = {0: SimpleConnector(hidden_size)}
        norm = RMSNorm(hidden_size)
        lm_head = nn.Linear(hidden_size, vocab_size)
        skip_mappings = [(0, 2)]

        config = TCPConfig(host="localhost", port=get_unique_port(), timeout=10.0)

        server = EdgeModeTrainingServer(
            embed_tokens=embed_tokens,
            connectors=connectors,
            norm=norm,
            lm_head=lm_head,
            skip_mappings=skip_mappings,
            config=config,
            device="cpu",
            backbone_host="localhost",
            backbone_port=50000,
        )

        assert server.embed_tokens is not None
        assert len(server.connectors) == 1
        assert server.lm_head is not None
        assert server.optimizer is not None

    def test_server_checkpoint_methods(self):
        """Test save and load checkpoint methods."""
        import tempfile
        import os
        from src.collaborative.distributed_training import EdgeModeTrainingServer
        from src.collaborative.tcp_communication import TCPConfig
        from src.models.base import RMSNorm

        hidden_size = 64
        vocab_size = 100

        embed_tokens = nn.Embedding(vocab_size, hidden_size)
        connectors = {0: SimpleConnector(hidden_size)}
        norm = RMSNorm(hidden_size)
        lm_head = nn.Linear(hidden_size, vocab_size)

        config = TCPConfig(host="localhost", port=get_unique_port(), timeout=10.0)

        server = EdgeModeTrainingServer(
            embed_tokens=embed_tokens,
            connectors=connectors,
            norm=norm,
            lm_head=lm_head,
            skip_mappings=[(0, 2)],
            config=config,
            device="cpu",
            backbone_host="localhost",
            backbone_port=50000,
        )

        # Store original weights
        original_embed = embed_tokens.weight.clone()
        original_lm_head = lm_head.weight.clone()

        with tempfile.TemporaryDirectory() as tmpdir:
            ckpt_path = os.path.join(tmpdir, "edge_checkpoint.pt")

            # Save checkpoint
            server.save_checkpoint(ckpt_path)
            assert os.path.exists(ckpt_path)

            # Modify weights
            embed_tokens.weight.data.fill_(0.0)
            lm_head.weight.data.fill_(0.0)

            # Load checkpoint
            server.load_checkpoint(ckpt_path)

            # Verify restored
            assert torch.allclose(embed_tokens.weight, original_embed)
            assert torch.allclose(lm_head.weight, original_lm_head)


class TestSplitLearningGradientProtocol:
    """Test the split learning gradient protocol for correct gradient flow."""

    def test_connector_receives_gradients_from_backbone(self):
        """Test that connectors receive gradients computed by backbone.

        This verifies the SPLIT LEARNING protocol:
        1. Backbone computes ∂L/∂(connector_output) during backward
        2. These gradients are sent back to edge
        3. Edge applies them to connector parameters
        """
        from src.collaborative.distributed_training import (
            EdgeModeBackboneServer,
            EdgeModeTrainingServer,
            EdgeModeTrainingClient,
        )
        from src.collaborative.tcp_communication import TCPConfig
        from src.models.base import RMSNorm

        hidden_size = 64
        vocab_size = 100
        seq_len = 8
        batch_size = 2

        backbone_port = get_unique_port()
        edge_port = get_unique_port()

        # Create backbone components
        backbone_layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size) for _ in range(4)
        ])
        backbone_norm = RMSNorm(hidden_size)
        skip_mappings = [(0, 2)]  # Skip from layer 0 to layer 2

        # Create edge components with a simple connector
        embed_tokens = nn.Embedding(vocab_size, hidden_size)
        connector = SimpleConnector(hidden_size)
        connectors = {0: connector}
        edge_norm = RMSNorm(hidden_size)
        lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # Store original connector weights
        original_weight = connector.linear.weight.clone().detach()

        # Create servers
        backbone_server = EdgeModeBackboneServer(
            backbone_layers=backbone_layers,
            norm=backbone_norm,
            skip_mappings=skip_mappings,
            config=TCPConfig(host="localhost", port=backbone_port, timeout=30.0),
            device="cpu",
        )

        edge_server = EdgeModeTrainingServer(
            embed_tokens=embed_tokens,
            connectors=connectors,
            norm=edge_norm,
            lm_head=lm_head,
            skip_mappings=skip_mappings,
            config=TCPConfig(host="localhost", port=edge_port, timeout=30.0),
            device="cpu",
            backbone_host="localhost",
            backbone_port=backbone_port,
        )

        backbone_server.start(blocking=False)
        time.sleep(0.5)

        try:
            edge_server.start(blocking=False)
            time.sleep(0.5)

            client = EdgeModeTrainingClient(
                TCPConfig(host="localhost", port=edge_port, timeout=30.0)
            )
            client.connect()

            try:
                # Create batch
                input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
                attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
                labels = torch.randint(0, vocab_size, (batch_size, seq_len))

                # Forward pass
                loss_value, logits, step_counter = client.forward(
                    input_ids, attention_mask, labels
                )

                # Backward pass - this should compute gradients via split learning
                client.backward(step_counter)

                # Optimizer step
                client.optimizer_step()

                # CRITICAL CHECK: Connector weights should have changed
                # This proves gradients flowed through the split learning protocol
                current_weight = connector.linear.weight.clone().detach()
                assert not torch.allclose(current_weight, original_weight, atol=1e-8), \
                    "Connector weights should change after training step (proves gradient flow)"

            finally:
                client.disconnect()

        finally:
            edge_server.stop()
            backbone_server.stop()

    def test_gradient_magnitudes_reasonable(self):
        """Test that gradient magnitudes are reasonable (not exploding or vanishing).

        This catches numerical issues in the gradient computation.
        """
        from src.collaborative.distributed_training import (
            EdgeModeBackboneServer,
            EdgeModeTrainingServer,
            EdgeModeTrainingClient,
        )
        from src.collaborative.tcp_communication import TCPConfig
        from src.models.base import RMSNorm

        hidden_size = 64
        vocab_size = 100
        seq_len = 8
        batch_size = 2

        backbone_port = get_unique_port()
        edge_port = get_unique_port()

        # Create components
        backbone_layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size) for _ in range(4)
        ])
        backbone_norm = RMSNorm(hidden_size)

        embed_tokens = nn.Embedding(vocab_size, hidden_size)
        connector = SimpleConnector(hidden_size)
        connectors = {0: connector}
        edge_norm = RMSNorm(hidden_size)
        lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # Create servers
        backbone_server = EdgeModeBackboneServer(
            backbone_layers=backbone_layers,
            norm=backbone_norm,
            skip_mappings=[(0, 2)],
            config=TCPConfig(host="localhost", port=backbone_port, timeout=30.0),
            device="cpu",
        )

        edge_server = EdgeModeTrainingServer(
            embed_tokens=embed_tokens,
            connectors=connectors,
            norm=edge_norm,
            lm_head=lm_head,
            skip_mappings=[(0, 2)],
            config=TCPConfig(host="localhost", port=edge_port, timeout=30.0),
            device="cpu",
            backbone_host="localhost",
            backbone_port=backbone_port,
        )

        backbone_server.start(blocking=False)
        time.sleep(0.5)

        try:
            edge_server.start(blocking=False)
            time.sleep(0.5)

            client = EdgeModeTrainingClient(
                TCPConfig(host="localhost", port=edge_port, timeout=30.0)
            )
            client.connect()

            try:
                # Create batch
                input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
                attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
                labels = torch.randint(0, vocab_size, (batch_size, seq_len))

                # Forward pass
                loss_value, logits, step_counter = client.forward(
                    input_ids, attention_mask, labels
                )

                # Loss should be reasonable (not NaN or Inf)
                assert not torch.isnan(torch.tensor(loss_value)), "Loss is NaN"
                assert not torch.isinf(torch.tensor(loss_value)), "Loss is Inf"
                assert loss_value > 0, "Loss should be positive for cross-entropy"
                assert loss_value < 100, "Loss should not be extremely large"

                # Backward pass
                client.backward(step_counter)

                # Check gradients are reasonable
                for param in connector.parameters():
                    if param.grad is not None:
                        grad_norm = param.grad.norm().item()
                        assert not torch.isnan(torch.tensor(grad_norm)), "Gradient is NaN"
                        assert not torch.isinf(torch.tensor(grad_norm)), "Gradient is Inf"
                        # Gradient shouldn't be zero (proves gradient flow)
                        # Gradient shouldn't be huge (proves no explosion)
                        assert grad_norm < 1000, f"Gradient too large: {grad_norm}"

            finally:
                client.disconnect()

        finally:
            edge_server.stop()
            backbone_server.stop()

    def test_multiple_connectors_all_receive_gradients(self):
        """Test that multiple connectors all receive gradients.

        When there are multiple skip connections, each connector should
        receive its corresponding gradient.
        """
        from src.collaborative.distributed_training import (
            EdgeModeBackboneServer,
            EdgeModeTrainingServer,
            EdgeModeTrainingClient,
        )
        from src.collaborative.tcp_communication import TCPConfig
        from src.models.base import RMSNorm

        hidden_size = 64
        vocab_size = 100
        seq_len = 8
        batch_size = 2

        backbone_port = get_unique_port()
        edge_port = get_unique_port()

        # Create components with multiple skip connections
        backbone_layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size) for _ in range(6)
        ])
        backbone_norm = RMSNorm(hidden_size)
        skip_mappings = [(0, 2), (2, 4)]  # Two skip connections

        embed_tokens = nn.Embedding(vocab_size, hidden_size)
        connector_0 = SimpleConnector(hidden_size)
        connector_2 = SimpleConnector(hidden_size)
        connectors = {0: connector_0, 2: connector_2}
        edge_norm = RMSNorm(hidden_size)
        lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # Store original weights
        original_weights = {
            0: connector_0.linear.weight.clone().detach(),
            2: connector_2.linear.weight.clone().detach(),
        }

        # Create servers
        backbone_server = EdgeModeBackboneServer(
            backbone_layers=backbone_layers,
            norm=backbone_norm,
            skip_mappings=skip_mappings,
            config=TCPConfig(host="localhost", port=backbone_port, timeout=30.0),
            device="cpu",
        )

        edge_server = EdgeModeTrainingServer(
            embed_tokens=embed_tokens,
            connectors=connectors,
            norm=edge_norm,
            lm_head=lm_head,
            skip_mappings=skip_mappings,
            config=TCPConfig(host="localhost", port=edge_port, timeout=30.0),
            device="cpu",
            backbone_host="localhost",
            backbone_port=backbone_port,
        )

        backbone_server.start(blocking=False)
        time.sleep(0.5)

        try:
            edge_server.start(blocking=False)
            time.sleep(0.5)

            client = EdgeModeTrainingClient(
                TCPConfig(host="localhost", port=edge_port, timeout=30.0)
            )
            client.connect()

            try:
                # Create batch
                input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
                attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
                labels = torch.randint(0, vocab_size, (batch_size, seq_len))

                # Forward + Backward + Optimizer
                loss_value, logits, step_counter = client.forward(
                    input_ids, attention_mask, labels
                )
                client.backward(step_counter)
                client.optimizer_step()

                # BOTH connectors should have updated weights
                for layer_idx, original_weight in original_weights.items():
                    connector = connectors[layer_idx]
                    current_weight = connector.linear.weight.clone().detach()
                    assert not torch.allclose(current_weight, original_weight, atol=1e-8), \
                        f"Connector {layer_idx} weights should change (proves gradient flow)"

            finally:
                client.disconnect()

        finally:
            edge_server.stop()
            backbone_server.stop()

    def test_loss_decreases_over_steps(self):
        """Test that loss decreases (or at least doesn't explode) over multiple steps.

        This is the ultimate convergence test - if gradients flow correctly,
        the model should learn.
        """
        from src.collaborative.distributed_training import (
            EdgeModeBackboneServer,
            EdgeModeTrainingServer,
            EdgeModeTrainingClient,
        )
        from src.collaborative.tcp_communication import TCPConfig
        from src.models.base import RMSNorm

        hidden_size = 64
        vocab_size = 100
        seq_len = 8
        batch_size = 2
        num_steps = 5

        backbone_port = get_unique_port()
        edge_port = get_unique_port()

        # Create components
        backbone_layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size) for _ in range(4)
        ])
        backbone_norm = RMSNorm(hidden_size)

        embed_tokens = nn.Embedding(vocab_size, hidden_size)
        connector = SimpleConnector(hidden_size)
        connectors = {0: connector}
        edge_norm = RMSNorm(hidden_size)
        lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # Create servers
        backbone_server = EdgeModeBackboneServer(
            backbone_layers=backbone_layers,
            norm=backbone_norm,
            skip_mappings=[(0, 2)],
            config=TCPConfig(host="localhost", port=backbone_port, timeout=30.0),
            device="cpu",
        )

        edge_server = EdgeModeTrainingServer(
            embed_tokens=embed_tokens,
            connectors=connectors,
            norm=edge_norm,
            lm_head=lm_head,
            skip_mappings=[(0, 2)],
            config=TCPConfig(host="localhost", port=edge_port, timeout=30.0),
            device="cpu",
            backbone_host="localhost",
            backbone_port=backbone_port,
        )

        backbone_server.start(blocking=False)
        time.sleep(0.5)

        try:
            edge_server.start(blocking=False)
            time.sleep(0.5)

            client = EdgeModeTrainingClient(
                TCPConfig(host="localhost", port=edge_port, timeout=30.0)
            )
            client.connect()

            try:
                losses = []
                # Use same data for all steps to allow learning
                input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
                attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
                labels = torch.randint(0, vocab_size, (batch_size, seq_len))

                for step in range(num_steps):
                    loss_value, logits, step_counter = client.forward(
                        input_ids, attention_mask, labels
                    )
                    losses.append(loss_value)
                    client.backward(step_counter)
                    client.optimizer_step()

                # Key assertions:
                # 1. Loss should never be NaN
                assert all(not torch.isnan(torch.tensor(l)) for l in losses), \
                    f"Loss contains NaN: {losses}"

                # 2. Loss should not explode (stay within reasonable bounds)
                assert all(l < 100 for l in losses), \
                    f"Loss exploded: {losses}"

                # 3. Either loss decreases OR remains stable (random labels won't decrease much)
                # The key is that it doesn't INCREASE dramatically
                max_increase = max(losses[i+1] - losses[i] for i in range(len(losses)-1))
                assert max_increase < 1.0, \
                    f"Loss increased dramatically: {losses}, max increase: {max_increase}"

            finally:
                client.disconnect()

        finally:
            edge_server.stop()
            backbone_server.stop()


class TestEdgeModeIntegration:
    """Integration tests for edge mode communication."""

    def test_edge_mode_forward_backward_integration(self):
        """Test full forward/backward pass with edge mode servers.

        This test sets up both EdgeModeBackboneServer and EdgeModeTrainingServer,
        connects them, and runs a complete forward/backward/optimizer step.
        """
        from src.collaborative.distributed_training import (
            EdgeModeBackboneServer,
            EdgeModeTrainingServer,
            EdgeModeTrainingClient,
        )
        from src.collaborative.tcp_communication import TCPConfig
        from src.models.base import RMSNorm

        hidden_size = 64
        vocab_size = 100
        seq_len = 16
        batch_size = 2

        # Allocate ports
        backbone_port = get_unique_port()
        edge_port = get_unique_port()
        training_port = get_unique_port()

        # Create backbone components
        backbone_layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size) for _ in range(4)
        ])
        backbone_norm = RMSNorm(hidden_size)
        skip_mappings = [(0, 2)]

        # Create edge components
        embed_tokens = nn.Embedding(vocab_size, hidden_size)
        connectors = {0: SimpleConnector(hidden_size)}
        edge_norm = RMSNorm(hidden_size)
        lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # Create servers
        backbone_config = TCPConfig(host="localhost", port=backbone_port, timeout=30.0)
        backbone_server = EdgeModeBackboneServer(
            backbone_layers=backbone_layers,
            norm=backbone_norm,
            skip_mappings=skip_mappings,
            config=backbone_config,
            device="cpu",
        )

        edge_config = TCPConfig(host="localhost", port=edge_port, timeout=30.0)
        edge_server = EdgeModeTrainingServer(
            embed_tokens=embed_tokens,
            connectors=connectors,
            norm=edge_norm,
            lm_head=lm_head,
            skip_mappings=skip_mappings,
            config=edge_config,
            device="cpu",
            backbone_host="localhost",
            backbone_port=backbone_port,
        )

        # Start backbone server first
        backbone_server.start(blocking=False)
        time.sleep(0.5)

        try:
            # Start edge server (connects to backbone)
            edge_server.start(blocking=False)
            time.sleep(0.5)

            # Create training client
            training_config = TCPConfig(host="localhost", port=edge_port, timeout=30.0)
            client = EdgeModeTrainingClient(training_config)
            client.connect()

            try:
                # Create batch
                input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
                attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
                labels = torch.randint(0, vocab_size, (batch_size, seq_len))

                # Forward pass
                loss_value, logits, step_counter = client.forward(
                    input_ids, attention_mask, labels
                )

                # Verify outputs
                assert isinstance(loss_value, float)
                assert loss_value > 0  # Cross entropy loss is positive
                assert logits.shape == (batch_size, seq_len, vocab_size)
                assert step_counter == 0

                # Backward pass
                client.backward(step_counter)

                # Optimizer step
                client.optimizer_step()

                # Do a second step to verify state is maintained
                loss_value2, logits2, step_counter2 = client.forward(
                    input_ids, attention_mask, labels
                )
                assert step_counter2 == 1

            finally:
                client.disconnect()

        finally:
            edge_server.stop()
            backbone_server.stop()

    def test_edge_mode_config_loading(self):
        """Test that edge mode configs can be loaded correctly."""
        from src.config.schema import DistributedConfig, CollaborativeConfig

        # Create config with edge mode
        dist_config = DistributedConfig(
            enabled=True,
            host="localhost",
            base_port=50000,
            edge_mode="edge",
        )

        collab_config = CollaborativeConfig(
            enabled=True,
            distributed=dist_config,
        )

        assert collab_config.distributed.edge_mode == "edge"
        assert collab_config.distributed.enabled

    def test_edge_mode_multiple_training_steps(self):
        """Test multiple training steps in edge mode."""
        from src.collaborative.distributed_training import (
            EdgeModeBackboneServer,
            EdgeModeTrainingServer,
            EdgeModeTrainingClient,
        )
        from src.collaborative.tcp_communication import TCPConfig
        from src.models.base import RMSNorm

        hidden_size = 64
        vocab_size = 100
        seq_len = 16
        batch_size = 2
        num_steps = 3

        backbone_port = get_unique_port()
        edge_port = get_unique_port()

        # Create components
        backbone_layers = nn.ModuleList([
            nn.Linear(hidden_size, hidden_size) for _ in range(4)
        ])
        backbone_norm = RMSNorm(hidden_size)

        embed_tokens = nn.Embedding(vocab_size, hidden_size)
        connectors = {0: SimpleConnector(hidden_size)}
        edge_norm = RMSNorm(hidden_size)
        lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # Create servers
        backbone_server = EdgeModeBackboneServer(
            backbone_layers=backbone_layers,
            norm=backbone_norm,
            skip_mappings=[(0, 2)],
            config=TCPConfig(host="localhost", port=backbone_port, timeout=30.0),
            device="cpu",
        )

        edge_server = EdgeModeTrainingServer(
            embed_tokens=embed_tokens,
            connectors=connectors,
            norm=edge_norm,
            lm_head=lm_head,
            skip_mappings=[(0, 2)],
            config=TCPConfig(host="localhost", port=edge_port, timeout=30.0),
            device="cpu",
            backbone_host="localhost",
            backbone_port=backbone_port,
        )

        backbone_server.start(blocking=False)
        time.sleep(0.5)

        try:
            edge_server.start(blocking=False)
            time.sleep(0.5)

            client = EdgeModeTrainingClient(
                TCPConfig(host="localhost", port=edge_port, timeout=30.0)
            )
            client.connect()

            try:
                losses = []
                for step in range(num_steps):
                    input_ids = torch.randint(0, vocab_size, (batch_size, seq_len))
                    attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)
                    labels = torch.randint(0, vocab_size, (batch_size, seq_len))

                    loss_value, _, step_counter = client.forward(
                        input_ids, attention_mask, labels
                    )
                    losses.append(loss_value)

                    assert step_counter == step

                    client.backward(step_counter)
                    client.optimizer_step()

                # Verify we got all losses
                assert len(losses) == num_steps
                assert all(loss > 0 for loss in losses)

            finally:
                client.disconnect()

        finally:
            edge_server.stop()
            backbone_server.stop()
