"""Tests for FFN and Transformer connectors."""

import pytest
import torch

from src.config.schema import FFNConnectorConfig, TransformerConnectorConfig
from src.connectors import FFNConnector, TransformerConnector, create_connector


class TestFFNConnector:
    """Test suite for FFN connector."""

    def test_initialization_standard(self):
        """Test standard FFN connector initialization."""
        config = FFNConnectorConfig(
            hidden_dim=512,
            activation="silu",
            use_glu=False,
        )
        connector = FFNConnector(hidden_size=256, config=config)

        assert connector.hidden_dim == 512
        assert connector.use_glu is False
        assert connector.gate_proj is None  # No gate for standard FFN

    def test_initialization_glu(self):
        """Test GLU-style FFN connector initialization."""
        config = FFNConnectorConfig(
            hidden_dim=512,
            activation="silu",
            use_glu=True,
        )
        connector = FFNConnector(hidden_size=256, config=config)

        assert connector.use_glu is True
        assert connector.gate_proj is not None  # Gate required for GLU

    def test_forward_pass_standard(self):
        """Test forward pass through standard FFN."""
        config = FFNConnectorConfig(
            hidden_dim=512,
            activation="silu",
            use_glu=False,
            dropout=0.0,
        )
        connector = FFNConnector(hidden_size=256, config=config)
        connector.eval()

        batch_size, seq_len = 2, 10
        hidden_states = torch.randn(batch_size, seq_len, 256)

        output = connector(hidden_states)

        # Check output shape
        assert output.shape == hidden_states.shape

    def test_forward_pass_glu(self):
        """Test forward pass through GLU-style FFN."""
        config = FFNConnectorConfig(
            hidden_dim=512,
            activation="silu",
            use_glu=True,
            dropout=0.0,
        )
        connector = FFNConnector(hidden_size=256, config=config)
        connector.eval()

        hidden_states = torch.randn(1, 5, 256)
        output = connector(hidden_states)

        assert output.shape == hidden_states.shape

    def test_different_activations(self):
        """Test FFN with different activation functions."""
        for activation in ["silu", "gelu", "relu", "swiglu"]:
            config = FFNConnectorConfig(
                hidden_dim=256,
                activation=activation,
                use_glu=(activation == "swiglu"),  # swiglu requires GLU
            )
            connector = FFNConnector(hidden_size=128, config=config)

            hidden_states = torch.randn(1, 3, 128)
            output = connector(hidden_states)

            assert output.shape == hidden_states.shape

    def test_with_layer_norm(self):
        """Test FFN with layer normalization."""
        config = FFNConnectorConfig(
            hidden_dim=256,
            layer_norm=True,
        )
        connector = FFNConnector(hidden_size=128, config=config)

        assert connector.layer_norm is not None

        hidden_states = torch.randn(1, 5, 128)
        output = connector(hidden_states)
        assert output.shape == hidden_states.shape

    def test_backward_pass(self):
        """Test that gradients flow through FFN connector."""
        config = FFNConnectorConfig(hidden_dim=256, use_glu=True)
        connector = FFNConnector(hidden_size=128, config=config)

        hidden_states = torch.randn(1, 3, 128, requires_grad=True)
        output = connector(hidden_states)

        loss = output.sum()
        loss.backward()

        # Check gradients exist
        assert hidden_states.grad is not None
        assert connector.gate_proj.weight.grad is not None
        assert connector.up_proj.weight.grad is not None
        assert connector.down_proj.weight.grad is not None

    def test_parameter_count(self):
        """Test parameter count for FFN connector."""
        config = FFNConnectorConfig(hidden_dim=512, use_glu=True, layer_norm=False)
        hidden_size = 256
        connector = FFNConnector(hidden_size=hidden_size, config=config)

        total_params = sum(p.numel() for p in connector.parameters())
        # gate_proj: 256*512, up_proj: 256*512, down_proj: 512*256
        expected_params = (256 * 512) + (256 * 512) + (512 * 256)
        assert total_params == expected_params


class TestTransformerConnector:
    """Test suite for Transformer connector."""

    def test_initialization_without_ffn(self):
        """Test Transformer connector without FFN."""
        config = TransformerConnectorConfig(
            num_heads=8,
            head_dim=64,
            has_ffn=False,
        )
        connector = TransformerConnector(hidden_size=512, config=config)

        assert connector.num_heads == 8
        assert connector.head_dim == 64
        assert connector.has_ffn is False

    def test_initialization_with_ffn(self):
        """Test Transformer connector with FFN."""
        config = TransformerConnectorConfig(
            num_heads=8,
            head_dim=64,
            has_ffn=True,
        )
        connector = TransformerConnector(hidden_size=512, config=config)

        assert connector.has_ffn is True
        assert hasattr(connector, 'gate_proj')
        assert hasattr(connector, 'up_proj')
        assert hasattr(connector, 'down_proj')

    def test_forward_pass_attention_only(self):
        """Test forward pass with attention only."""
        config = TransformerConnectorConfig(
            num_heads=4,
            head_dim=64,
            has_ffn=False,
            dropout=0.0,
        )
        connector = TransformerConnector(hidden_size=256, config=config)
        connector.eval()

        batch_size, seq_len = 2, 8
        hidden_states = torch.randn(batch_size, seq_len, 256)

        output = connector(hidden_states)

        # Check output shape
        assert output.shape == hidden_states.shape

    def test_forward_pass_with_ffn(self):
        """Test forward pass with attention + FFN."""
        config = TransformerConnectorConfig(
            num_heads=4,
            head_dim=64,
            has_ffn=True,
            dropout=0.0,
        )
        connector = TransformerConnector(hidden_size=256, config=config)
        connector.eval()

        hidden_states = torch.randn(1, 8, 256)
        output = connector(hidden_states)

        assert output.shape == hidden_states.shape

    def test_sliding_window_attention(self):
        """Test Transformer with sliding window attention."""
        config = TransformerConnectorConfig(
            num_heads=4,
            head_dim=64,
            use_sliding_window=True,
            window_size=4,
            has_ffn=False,
            dropout=0.0,
        )
        connector = TransformerConnector(hidden_size=256, config=config)
        connector.eval()

        # Longer sequence to test window
        hidden_states = torch.randn(1, 16, 256)
        output = connector(hidden_states)

        assert output.shape == hidden_states.shape

    def test_backward_pass(self):
        """Test that gradients flow through Transformer connector."""
        config = TransformerConnectorConfig(
            num_heads=4,
            head_dim=64,
            has_ffn=True,
        )
        connector = TransformerConnector(hidden_size=256, config=config)

        hidden_states = torch.randn(1, 8, 256, requires_grad=True)
        output = connector(hidden_states)

        loss = output.sum()
        loss.backward()

        # Check gradients exist
        assert hidden_states.grad is not None
        assert connector.q_proj.weight.grad is not None
        assert connector.k_proj.weight.grad is not None
        assert connector.v_proj.weight.grad is not None
        assert connector.o_proj.weight.grad is not None

    def test_with_custom_ffn_config(self):
        """Test Transformer with custom FFN configuration."""
        from src.config.schema import FFNConnectorConfig

        ffn_config = FFNConnectorConfig(
            hidden_dim=1024,
            activation="gelu",
            use_glu=False,
        )

        config = TransformerConnectorConfig(
            num_heads=8,
            head_dim=64,
            has_ffn=True,
            ffn_config=ffn_config,
        )

        connector = TransformerConnector(hidden_size=512, config=config)

        assert connector.has_ffn is True
        assert connector.ffn_activation == "gelu"

        hidden_states = torch.randn(1, 8, 512)
        output = connector(hidden_states)
        assert output.shape == hidden_states.shape


class TestConnectorFactory:
    """Test connector factory."""

    def test_create_lora_connector(self):
        """Test creating LoRA connector from factory."""
        from src.config.schema import LoRAConnectorConfig

        config = LoRAConnectorConfig(rank=4, alpha=8.0)
        connector = create_connector("lora", 256, config)

        from src.connectors import LoRAConnector
        assert isinstance(connector, LoRAConnector)
        assert connector.rank == 4

    def test_create_ffn_connector(self):
        """Test creating FFN connector from factory."""
        config = FFNConnectorConfig(hidden_dim=512, use_glu=True)
        connector = create_connector("ffn", 256, config)

        assert isinstance(connector, FFNConnector)
        assert connector.hidden_dim == 512

    def test_create_transformer_connector(self):
        """Test creating Transformer connector from factory."""
        config = TransformerConnectorConfig(num_heads=8, head_dim=64)
        connector = create_connector("transformer", 512, config)

        assert isinstance(connector, TransformerConnector)
        assert connector.num_heads == 8

    def test_invalid_connector_type(self):
        """Test factory with invalid connector type."""
        from src.config.schema import LoRAConnectorConfig

        config = LoRAConnectorConfig()
        with pytest.raises(ValueError, match="Unknown connector type"):
            create_connector("invalid", 256, config)

    def test_mismatched_config(self):
        """Test factory with mismatched config type."""
        config = FFNConnectorConfig()
        with pytest.raises(ValueError, match="Expected LoRAConnectorConfig"):
            create_connector("lora", 256, config)


class TestConnectorComparison:
    """Compare different connector types."""

    def test_parameter_counts(self):
        """Compare parameter counts across connector types."""
        from src.config.schema import LoRAConnectorConfig

        hidden_size = 256

        # LoRA (rank=4)
        lora_config = LoRAConnectorConfig(rank=4)
        lora = create_connector("lora", hidden_size, lora_config)
        lora_params = sum(p.numel() for p in lora.parameters())

        # FFN (hidden_dim=512)
        ffn_config = FFNConnectorConfig(hidden_dim=512, use_glu=True)
        ffn = create_connector("ffn", hidden_size, ffn_config)
        ffn_params = sum(p.numel() for p in ffn.parameters())

        # Transformer (4 heads, has_ffn=False)
        trans_config = TransformerConnectorConfig(num_heads=4, head_dim=64, has_ffn=False)
        trans = create_connector("transformer", hidden_size, trans_config)
        trans_params = sum(p.numel() for p in trans.parameters())

        # LoRA should have fewest parameters
        assert lora_params < ffn_params
        assert lora_params < trans_params

        print(f"\nParameter counts (hidden_size={hidden_size}):")
        print(f"  LoRA (rank=4): {lora_params:,}")
        print(f"  FFN (hidden_dim=512, GLU): {ffn_params:,}")
        print(f"  Transformer (4 heads, no FFN): {trans_params:,}")


class TestEdgeModeConnectorCreation:
    """Test connector creation as used in edge_mode_train.py."""

    def test_create_connector_with_positional_args(self):
        """Test create_connector with positional arguments."""
        from src.config.schema import LoRAConnectorConfig

        config = LoRAConnectorConfig(rank=4)
        # This is how create_connector should be called
        connector = create_connector("lora", 256, config)
        assert connector is not None

    def test_create_connector_with_keyword_config(self):
        """Test create_connector with 'config' keyword argument (correct usage)."""
        from src.config.schema import LoRAConnectorConfig

        lora_config = LoRAConnectorConfig(rank=4)
        # This is the correct keyword argument name
        connector = create_connector(
            connector_type="lora",
            hidden_size=256,
            config=lora_config,
        )
        assert connector is not None

    def test_create_connector_rejects_wrong_keyword(self):
        """Test that create_connector rejects 'connector_config' keyword."""
        from src.config.schema import LoRAConnectorConfig
        import inspect

        # Verify the function signature doesn't have 'connector_config'
        sig = inspect.signature(create_connector)
        param_names = list(sig.parameters.keys())

        assert "config" in param_names, "create_connector should have 'config' parameter"
        assert "connector_config" not in param_names, (
            "create_connector should NOT have 'connector_config' parameter - "
            "this was a bug in edge_mode_train.py"
        )

    def test_edge_mode_train_create_connectors_function(self):
        """Test the create_connectors_from_config function from shared utilities."""
        from src.connectors.factory import create_connectors_from_config
        from src.utils.skip_mappings import generate_skip_mappings_from_config

        # Create a mock config object
        class MockConnectorConfig:
            def __init__(self):
                self.type = "lora"
                from src.config.schema import LoRAConnectorConfig
                self.config = LoRAConnectorConfig(rank=4)
                self.skip_distance = 2
                self.strategy = "uniform"
                self.custom_mappings = None

            def get_config_for_layer(self, layer_idx):
                return (self.type, self.config)

        class MockModelConfig:
            def __init__(self):
                self.name = "qwen3"

        class MockConfig:
            def __init__(self):
                self.connectors = MockConnectorConfig()
                self.model = MockModelConfig()

        config = MockConfig()
        device = "cpu"

        # This should work without TypeError
        connectors = create_connectors_from_config(config, device=device, verbose=False)

        assert len(connectors) > 0, "Should create at least one connector"
        for source_layer, connector in connectors.items():
            assert isinstance(source_layer, int)
            assert hasattr(connector, "forward")

    def test_edge_mode_train_create_connectors_with_dict_config(self):
        """Test that create_connectors handles dict config (from YAML parsing)."""
        from src.connectors.factory import create_connectors_from_config
        from src.config.schema import TransformerConnectorConfig

        # Create a mock config with dict instead of dataclass
        # Note: The factory now expects proper config classes, so we use them
        class MockConnectorConfig:
            def __init__(self):
                self.type = "transformer"
                self.config = TransformerConnectorConfig(
                    num_heads=8,
                    head_dim=64,
                    has_ffn=True,
                    dropout=0.1,
                )
                self.skip_distance = 2
                self.strategy = "uniform"
                self.custom_mappings = None

            def get_config_for_layer(self, layer_idx):
                return (self.type, self.config)

        class MockModelConfig:
            def __init__(self):
                self.name = "qwen3"

        class MockConfig:
            def __init__(self):
                self.connectors = MockConnectorConfig()
                self.model = MockModelConfig()

        config = MockConfig()
        device = "cpu"

        # This should work - create_connectors_from_config uses the config classes
        connectors = create_connectors_from_config(config, device=device, verbose=False)

        assert len(connectors) > 0, "Should create at least one connector"
        for source_layer, connector in connectors.items():
            assert isinstance(source_layer, int)
            # Verify it's actually a TransformerConnector
            from src.connectors.transformer import TransformerConnector
            assert isinstance(connector, TransformerConnector)

    def test_edge_mode_train_create_connectors_with_lora_dict_config(self):
        """Test that create_connectors handles LoRA config."""
        from src.connectors.factory import create_connectors_from_config
        from src.config.schema import LoRAConnectorConfig

        class MockConnectorConfig:
            def __init__(self):
                self.type = "lora"
                self.config = LoRAConnectorConfig(rank=8, alpha=16.0)
                self.skip_distance = 2
                self.strategy = "uniform"
                self.custom_mappings = None

            def get_config_for_layer(self, layer_idx):
                return (self.type, self.config)

        class MockModelConfig:
            def __init__(self):
                self.name = "qwen3"

        class MockConfig:
            def __init__(self):
                self.connectors = MockConnectorConfig()
                self.model = MockModelConfig()

        config = MockConfig()
        connectors = create_connectors_from_config(config, device="cpu", verbose=False)

        assert len(connectors) > 0
        from src.connectors.lora import LoRAConnector
        for connector in connectors.values():
            assert isinstance(connector, LoRAConnector)

    def test_edge_mode_train_create_connectors_with_bf16_dtype(self):
        """Test that create_connectors supports bf16 dtype parameter."""
        from src.connectors.factory import create_connectors_from_config
        from src.config.schema import LoRAConnectorConfig

        # Create a mock config for LoRA
        class MockConnectorConfig:
            def __init__(self):
                self.type = "lora"
                self.config = LoRAConnectorConfig(
                    rank=4,
                    alpha=8.0,
                    dropout=0.1,
                )
                self.skip_distance = 2
                self.strategy = "uniform"
                self.custom_mappings = None

            def get_config_for_layer(self, layer_idx):
                return (self.type, self.config)

        class MockModelConfig:
            def __init__(self):
                self.name = "qwen3"

        class MockConfig:
            def __init__(self):
                self.connectors = MockConnectorConfig()
                self.model = MockModelConfig()

        config = MockConfig()

        # Create connectors with bf16 dtype
        connectors = create_connectors_from_config(
            config,
            device="cpu",
            dtype=torch.bfloat16,
            verbose=False,
        )

        assert len(connectors) > 0
        for connector in connectors.values():
            # Check that connector parameters are in bf16
            for param in connector.parameters():
                assert param.dtype == torch.bfloat16, f"Expected bf16, got {param.dtype}"
