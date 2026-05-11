"""Tests for configuration system."""

import pytest
import tempfile
from pathlib import Path

from src.config import (
    ExperimentConfig,
    LoRAConnectorConfig,
    FFNConnectorConfig,
    TransformerConnectorConfig,
    load_config,
    save_config,
    merge_configs,
)


class TestConfigSchema:
    """Test configuration schema classes."""

    def test_lora_connector_config(self):
        """Test LoRA connector configuration."""
        config = LoRAConnectorConfig(rank=4, alpha=8.0, dropout=0.1)
        assert config.rank == 4
        assert config.alpha == 8.0
        assert config.get_scaling() == 2.0  # alpha/rank = 8/4

    def test_ffn_connector_config(self):
        """Test FFN connector configuration."""
        config = FFNConnectorConfig(
            hidden_dim=512,
            activation="silu",
            use_glu=True,
            dropout=0.1,
        )
        assert config.hidden_dim == 512
        assert config.activation == "silu"
        assert config.use_glu is True

    def test_ffn_invalid_activation(self):
        """Test FFN connector with invalid activation."""
        with pytest.raises(ValueError, match="Invalid activation"):
            FFNConnectorConfig(activation="invalid")

    def test_transformer_connector_config(self):
        """Test Transformer connector configuration."""
        config = TransformerConnectorConfig(
            num_heads=8,
            head_dim=64,
            has_ffn=True,
        )
        assert config.num_heads == 8
        assert config.head_dim == 64
        # Should auto-create FFN config
        assert config.ffn_config is not None
        assert isinstance(config.ffn_config, FFNConnectorConfig)

    def test_experiment_config_defaults(self):
        """Test ExperimentConfig with defaults."""
        config = ExperimentConfig()
        assert config.model.name == "qwen3"
        assert config.training.learning_rate == 1e-4
        assert config.connectors.type == "lora"
        assert config.data.dataset == "wikitext"

    def test_experiment_config_validation(self):
        """Test configuration validation."""
        config = ExperimentConfig()
        errors = config.validate()
        assert len(errors) == 0  # Should be valid

        # Invalid model
        config.model.name = "invalid"
        errors = config.validate()
        assert len(errors) > 0
        assert any("model name" in err.lower() for err in errors)


class TestConnectorConfig:
    """Test connector configuration with different strategies."""

    def test_uniform_lora_strategy(self):
        """Test uniform LoRA strategy."""
        from src.config.schema import ConnectorConfig

        config = ConnectorConfig(
            type="lora",
            skip_distance=2,
            strategy="uniform",
            config={"rank": 4, "alpha": 8.0},
        )

        # Should parse config dict to LoRAConnectorConfig
        assert isinstance(config.config, LoRAConnectorConfig)
        assert config.config.rank == 4

        # All layers should get the same config
        connector_info = config.get_config_for_layer(0)
        assert connector_info is not None
        assert connector_info[0] == "lora"
        assert connector_info[1].rank == 4

    def test_uniform_ffn_strategy(self):
        """Test uniform FFN strategy."""
        from src.config.schema import ConnectorConfig

        config = ConnectorConfig(
            type="ffn",
            strategy="uniform",
            config={
                "hidden_dim": 512,
                "activation": "silu",
                "use_glu": True,
            },
        )

        assert isinstance(config.config, FFNConnectorConfig)
        assert config.config.hidden_dim == 512

    def test_mixed_strategy(self):
        """Test mixed connector strategy."""
        from src.config.schema import ConnectorConfig

        config = ConnectorConfig(
            type="lora",  # Default, overridden by layers
            strategy="mixed",
            skip_distance=2,
            layers=[
                {
                    "start": 0,
                    "end": 11,
                    "type": "lora",
                    "config": {"rank": 2, "alpha": 4.0},
                },
                {
                    "start": 12,
                    "end": 23,
                    "type": "ffn",
                    "config": {"hidden_dim": 512, "use_glu": True},
                },
            ],
        )

        # Layer 5 should use LoRA
        connector_info = config.get_config_for_layer(5)
        assert connector_info[0] == "lora"
        assert connector_info[1].rank == 2

        # Layer 15 should use FFN
        connector_info = config.get_config_for_layer(15)
        assert connector_info[0] == "ffn"
        assert connector_info[1].hidden_dim == 512

        # Layer 30 should have no connector
        connector_info = config.get_config_for_layer(30)
        assert connector_info is None


class TestConfigParser:
    """Test configuration file parsing."""

    def test_load_yaml(self):
        """Test YAML loading."""
        from src.config.parser import load_yaml

        # Create temp config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("""
model:
  name: qwen3
training:
  learning_rate: 0.0002
""")
            config_path = f.name

        try:
            config = load_yaml(config_path)
            assert config["model"]["name"] == "qwen3"
            assert config["training"]["learning_rate"] == 0.0002
        finally:
            Path(config_path).unlink()

    def test_merge_configs(self):
        """Test configuration merging."""
        base = {
            "model": {"name": "qwen3"},
            "training": {"learning_rate": 1e-4, "epochs": 3},
        }
        override = {
            "training": {"learning_rate": 2e-4},
            "data": {"max_length": 512},
        }

        merged = merge_configs(base, override)
        assert merged["model"]["name"] == "qwen3"
        assert merged["training"]["learning_rate"] == 2e-4  # Overridden
        assert merged["training"]["epochs"] == 3  # Kept from base
        assert merged["data"]["max_length"] == 512  # New key

    def test_load_config_from_file(self):
        """Test loading config from YAML file."""
        # Create temp config file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("""
model:
  name: qwen3

training:
  learning_rate: 0.0001
  epochs: 3
  batch_size: 4

connectors:
  type: lora
  skip_distance: 2
  config:
    rank: 4
    alpha: 8.0

data:
  dataset: aya-sft
  max_length: 512
""")
            config_path = f.name

        try:
            config = load_config(config_path)
            assert isinstance(config, ExperimentConfig)
            assert config.model.name == "qwen3"
            assert config.training.learning_rate == 0.0001
            assert config.connectors.type == "lora"
            assert isinstance(config.connectors.config, LoRAConnectorConfig)
            assert config.connectors.config.rank == 4
        finally:
            Path(config_path).unlink()

    def test_save_and_load_config(self):
        """Test saving and loading configuration."""
        config = ExperimentConfig()
        config.training.learning_rate = 2e-4
        config.connectors.config = LoRAConnectorConfig(rank=8, alpha=16.0)

        with tempfile.NamedTemporaryFile(suffix='.yaml', delete=False) as f:
            save_path = f.name

        try:
            save_config(config, save_path)
            loaded_config = load_config(save_path)

            assert loaded_config.training.learning_rate == 2e-4
            assert loaded_config.connectors.config.rank == 8
        finally:
            Path(save_path).unlink()


class TestConfigValidation:
    """Test configuration validation."""

    def test_valid_config(self):
        """Test that valid config passes validation."""
        config = ExperimentConfig()
        errors = config.validate()
        assert len(errors) == 0

    def test_invalid_learning_rate(self):
        """Test negative learning rate."""
        config = ExperimentConfig()
        config.training.learning_rate = -0.1
        errors = config.validate()
        assert len(errors) > 0
        assert any("learning rate" in err.lower() for err in errors)

    def test_invalid_batch_size(self):
        """Test invalid batch size."""
        config = ExperimentConfig()
        config.training.batch_size = 0
        errors = config.validate()
        assert len(errors) > 0
        assert any("batch size" in err.lower() for err in errors)

    def test_invalid_dataset(self):
        """Test invalid dataset name."""
        config = ExperimentConfig()
        config.data.dataset = "invalid_dataset"
        errors = config.validate()
        assert len(errors) > 0
        assert any("dataset" in err.lower() for err in errors)


class TestReferenceEvalConfig:
    """Test reference evaluation configuration."""

    def test_reference_eval_defaults(self):
        """Test ReferenceEvalConfig default values."""
        from src.config.schema import ReferenceEvalConfig

        config = ReferenceEvalConfig()
        assert config.datasets == ["wikitext", "c4"]
        assert config.max_samples == 1024
        assert config.max_length == 512
        assert config.batch_size == 4
        assert config.eval_at_start is True
        assert config.eval_interval is None
        assert config.eval_at_end is True

    def test_reference_eval_custom_values(self):
        """Test ReferenceEvalConfig with custom values."""
        from src.config.schema import ReferenceEvalConfig

        config = ReferenceEvalConfig(
            datasets=["wikitext"],
            max_samples=512,
            eval_at_start=False,
            eval_interval=100,
            eval_at_end=True,
        )
        assert config.datasets == ["wikitext"]
        assert config.max_samples == 512
        assert config.eval_at_start is False
        assert config.eval_interval == 100
        assert config.eval_at_end is True

    def test_reference_eval_in_experiment_config(self):
        """Test ReferenceEvalConfig integration with ExperimentConfig."""
        config = ExperimentConfig()
        config.reference_eval.eval_interval = 50
        config.reference_eval.eval_at_start = True

        assert config.reference_eval.eval_interval == 50
        assert config.reference_eval.eval_at_start is True

    def test_reference_eval_from_yaml(self):
        """Test loading ReferenceEvalConfig from YAML."""
        import tempfile

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("""
model:
  name: qwen3

reference_eval:
  datasets: [wikitext, c4]
  max_samples: 2048
  eval_at_start: true
  eval_interval: 200
  eval_at_end: true
""")
            config_path = f.name

        try:
            config = load_config(config_path)
            assert config.reference_eval.datasets == ["wikitext", "c4"]
            assert config.reference_eval.max_samples == 2048
            assert config.reference_eval.eval_at_start is True
            assert config.reference_eval.eval_interval == 200
            assert config.reference_eval.eval_at_end is True
        finally:
            Path(config_path).unlink()


class TestDistributedConfig:
    """Test distributed training configuration."""

    def test_distributed_config_defaults(self):
        """Test DistributedConfig default values."""
        from src.config.schema import DistributedConfig

        config = DistributedConfig()
        assert config.enabled is False
        assert config.host == "localhost"
        assert config.base_port == 50000
        assert config.added_latency_ms == 0.0
        assert config.edge_mode == "server"  # Default is server mode
        assert config.async_mode is False  # Default is synchronous
        assert config.timeout == 60.0  # Default is 60s

    def test_distributed_config_latency(self):
        """Test DistributedConfig with added latency."""
        from src.config.schema import DistributedConfig

        config = DistributedConfig(
            enabled=True,
            added_latency_ms=20.0,
            async_mode=True,
        )
        assert config.added_latency_ms == 20.0
        assert config.async_mode is True

    def test_distributed_config_validation(self):
        """Test DistributedConfig validation."""
        from src.config.schema import DistributedConfig

        # Valid config - validation happens in __post_init__
        config = DistributedConfig(added_latency_ms=100.0)
        assert config.added_latency_ms == 100.0  # Should be created successfully

        # Invalid negative latency - raises in __post_init__
        with pytest.raises(ValueError, match="added_latency_ms must be non-negative"):
            DistributedConfig(added_latency_ms=-10.0)

    def test_distributed_config_edge_modes(self):
        """Test DistributedConfig edge_mode options."""
        from src.config.schema import DistributedConfig

        # Edge mode
        config_edge = DistributedConfig(edge_mode="edge")
        assert config_edge.edge_mode == "edge"

        # Server mode
        config_server = DistributedConfig(edge_mode="server")
        assert config_server.edge_mode == "server"

    def test_distributed_config_from_yaml(self):
        """Test loading DistributedConfig from YAML."""
        import tempfile

        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml', delete=False) as f:
            f.write("""
model:
  name: qwen3

collaborative:
  enabled: true
  distributed:
    enabled: true
    host: localhost
    base_port: 50000
    added_latency_ms: 100.0
    edge_mode: server
    async_mode: true
    timeout: 600.0
""")
            config_path = f.name

        try:
            config = load_config(config_path)
            dist = config.collaborative.distributed
            assert dist.enabled is True
            assert dist.added_latency_ms == 100.0
            assert dist.edge_mode == "server"
            assert dist.async_mode is True
            assert dist.timeout == 600.0
        finally:
            Path(config_path).unlink()
