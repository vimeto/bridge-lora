"""Smoke tests for edge mode with actual Qwen3 model components.

These tests verify the full edge mode pipeline works correctly with
real transformer layers and connectors.

To run these tests, you need the HF_TOKEN environment variable set:
    export HF_TOKEN=your_token
    pytest tests/test_edge_mode_smoke.py -v -s
"""

import os
import pytest
import threading
import time
import torch
import torch.nn as nn

# Skip if no GPU or no HF_TOKEN
pytestmark = [
    pytest.mark.skipif(
        not torch.cuda.is_available() and not torch.backends.mps.is_available(),
        reason="Requires GPU (CUDA or MPS)"
    ),
]


class TestEdgeModeWithSimulatedQwen3:
    """Test edge mode with simulated Qwen3-like components."""

    @pytest.fixture
    def setup_components(self):
        """Set up Qwen3-like components for testing."""
        # Use smaller dimensions for faster testing
        hidden_size = 128
        num_layers = 4
        vocab_size = 1000
        intermediate_size = 256
        num_heads = 4
        head_dim = hidden_size // num_heads

        device = "cuda:0" if torch.cuda.is_available() else "mps"

        # Simple transformer layer
        class SimpleQwen3Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.attention = nn.MultiheadAttention(
                    hidden_size, num_heads, batch_first=True
                )
                self.mlp = nn.Sequential(
                    nn.Linear(hidden_size, intermediate_size),
                    nn.SiLU(),
                    nn.Linear(intermediate_size, hidden_size),
                )
                self.norm1 = nn.LayerNorm(hidden_size)
                self.norm2 = nn.LayerNorm(hidden_size)

            def forward(self, x, attention_mask=None, position_ids=None):
                # Self-attention with residual
                normed = self.norm1(x)
                attn_out, _ = self.attention(normed, normed, normed)
                x = x + attn_out
                # MLP with residual
                normed = self.norm2(x)
                x = x + self.mlp(normed)
                return x, None

        layers = nn.ModuleList([SimpleQwen3Layer() for _ in range(num_layers)])
        norm = nn.LayerNorm(hidden_size)
        embed_tokens = nn.Embedding(vocab_size, hidden_size)
        lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

        # Simple LoRA-like connector
        class SimpleLoRAConnector(nn.Module):
            def __init__(self, hidden_size, rank=4):
                super().__init__()
                self.down = nn.Linear(hidden_size, rank, bias=False)
                self.up = nn.Linear(rank, hidden_size, bias=False)
                nn.init.normal_(self.down.weight, std=0.01)
                nn.init.zeros_(self.up.weight)

            def forward(self, x):
                return self.up(self.down(x))

        # Skip mappings: 0->2, 2->4 (but we only have 4 layers, so 0->2)
        skip_mappings = [(0, 2)]
        connectors = {0: SimpleLoRAConnector(hidden_size)}

        return {
            "layers": layers,
            "norm": norm,
            "embed_tokens": embed_tokens,
            "lm_head": lm_head,
            "connectors": connectors,
            "skip_mappings": skip_mappings,
            "hidden_size": hidden_size,
            "vocab_size": vocab_size,
            "device": device,
        }

    def test_edge_mode_forward_pass(self, setup_components):
        """Test complete forward pass through edge mode."""
        from src.collaborative.edge_mode import (
            EdgeModeBackboneServer,
            EdgeModeTrainer,
        )

        components = setup_components
        device = components["device"]

        # Move layers to device
        layers = components["layers"].to(device)
        norm = components["norm"].to(device)
        embed_tokens = components["embed_tokens"].to(device)
        lm_head = components["lm_head"].to(device)
        connectors = {k: v.to(device) for k, v in components["connectors"].items()}

        # Create edge trainer first (it will start connector servers)
        trainer = EdgeModeTrainer(
            embed_tokens=embed_tokens,
            connectors=connectors,
            lm_head=lm_head,
            skip_mappings=components["skip_mappings"],
            device=device,
            backbone_host="localhost",
            backbone_port=50201,
            connector_base_port=50200,
            timeout=30.0,
        )
        trainer.start_servers()
        time.sleep(0.5)

        # Start backbone server
        backbone_server = EdgeModeBackboneServer(
            backbone_layers=layers,
            norm=norm,
            skip_mappings=components["skip_mappings"],
            host="localhost",
            port=50201,
            connector_base_port=50200,
            device=device,
            timeout=30.0,
        )

        server_thread = threading.Thread(target=backbone_server.start, kwargs={"blocking": True})
        server_thread.daemon = True
        server_thread.start()
        time.sleep(1.0)

        try:

            # Create dummy input
            batch_size = 2
            seq_len = 16
            input_ids = torch.randint(0, components["vocab_size"], (batch_size, seq_len), device=device)
            attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long, device=device)
            labels = input_ids.clone()

            # Forward pass
            loss, logits = trainer.forward(input_ids, attention_mask, labels)

            print(f"Loss: {loss.item():.4f}")
            print(f"Logits shape: {logits.shape}")

            assert loss.item() > 0, "Loss should be positive"
            assert logits.shape == (batch_size, seq_len, components["vocab_size"])

            trainer.shutdown()

        finally:
            backbone_server.stop()
            trainer.shutdown()

    def test_edge_mode_training_step(self, setup_components):
        """Test training step with gradient updates."""
        from src.collaborative.edge_mode import (
            EdgeModeBackboneServer,
            EdgeModeTrainer,
        )

        components = setup_components
        device = components["device"]

        layers = components["layers"].to(device)
        norm = components["norm"].to(device)
        embed_tokens = components["embed_tokens"].to(device)
        lm_head = components["lm_head"].to(device)
        connectors = {k: v.to(device) for k, v in components["connectors"].items()}

        # Record initial connector weights
        initial_weights = {}
        for k, v in connectors.items():
            initial_weights[k] = {
                name: param.clone().detach()
                for name, param in v.named_parameters()
            }

        trainer = EdgeModeTrainer(
            embed_tokens=embed_tokens,
            connectors=connectors,
            lm_head=lm_head,
            skip_mappings=components["skip_mappings"],
            device=device,
            backbone_host="localhost",
            backbone_port=50203,
            connector_base_port=50202,
            timeout=30.0,
            learning_rate=0.1,  # High LR to see changes
        )
        trainer.start_servers()
        time.sleep(0.5)

        backbone_server = EdgeModeBackboneServer(
            backbone_layers=layers,
            norm=norm,
            skip_mappings=components["skip_mappings"],
            host="localhost",
            port=50203,
            connector_base_port=50202,
            device=device,
            timeout=30.0,
        )

        server_thread = threading.Thread(target=backbone_server.start, kwargs={"blocking": True})
        server_thread.daemon = True
        server_thread.start()
        time.sleep(1.0)

        try:

            batch_size = 2
            seq_len = 16
            input_ids = torch.randint(0, components["vocab_size"], (batch_size, seq_len), device=device)
            attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long, device=device)
            labels = input_ids.clone()

            # Training step
            loss = trainer.train_step(input_ids, attention_mask, labels)
            print(f"Training loss: {loss:.4f}")

            # Check that connector weights changed
            weights_changed = False
            for k, v in connectors.items():
                for name, param in v.named_parameters():
                    if not torch.allclose(param, initial_weights[k][name]):
                        weights_changed = True
                        print(f"Connector {k}.{name} weights changed")
                        break

            assert weights_changed, "Connector weights should have changed after training step"

            trainer.shutdown()

        finally:
            backbone_server.stop()
            trainer.shutdown()

    def test_local_vs_distributed_output_equivalence(self, setup_components):
        """Test that local and distributed computations produce same output."""
        from src.collaborative.edge_mode import (
            EdgeModeBackboneServer,
            ConnectorServer,
            EdgeModeMessageType,
            _send_msg,
            _recv_msg,
        )
        from src.collaborative.tcp_communication import _serialize_tensor_quantized, _deserialize_tensor_quantized
        import pickle
        import socket

        components = setup_components
        device = components["device"]

        # Use same seed for reproducibility
        torch.manual_seed(42)
        layers_local = nn.ModuleList([
            nn.Sequential(
                nn.Linear(components["hidden_size"], components["hidden_size"]),
                nn.ReLU(),
            ) for _ in range(4)
        ]).to(device)
        connector_local = nn.Linear(components["hidden_size"], components["hidden_size"]).to(device)
        norm_local = nn.LayerNorm(components["hidden_size"]).to(device)

        torch.manual_seed(42)
        layers_dist = nn.ModuleList([
            nn.Sequential(
                nn.Linear(components["hidden_size"], components["hidden_size"]),
                nn.ReLU(),
            ) for _ in range(4)
        ]).to(device)
        connector_dist = nn.Linear(components["hidden_size"], components["hidden_size"]).to(device)
        norm_dist = nn.LayerNorm(components["hidden_size"]).to(device)

        skip_mappings = [(0, 2)]
        skip_targets = {2: [0]}

        # Input
        torch.manual_seed(123)
        embeddings = torch.randn(2, 8, components["hidden_size"], device=device)
        attention_mask = torch.ones(2, 8, dtype=torch.long, device=device)

        # Local computation
        skip_cache = {}
        h_local = embeddings.clone()
        with torch.no_grad():
            for layer_idx in range(4):
                h_local = layers_local[layer_idx](h_local)
                if layer_idx in skip_targets:
                    for src in skip_targets[layer_idx]:
                        if src in skip_cache:
                            h_local = h_local + connector_local(skip_cache[src])
                if layer_idx == 0:
                    skip_cache[0] = h_local.clone()
            output_local = norm_local(h_local)

        # Distributed computation
        # Create wrapper layer to match expected interface
        class SimpleLayerWrapper(nn.Module):
            def __init__(self, layer):
                super().__init__()
                self.layer = layer
            def forward(self, x, attention_mask=None, position_ids=None):
                return self.layer(x), None

        wrapped_layers = nn.ModuleList([SimpleLayerWrapper(l) for l in layers_dist])

        conn_server = ConnectorServer(
            connector_dist,
            source_layer=0,
            target_layer=2,
            host="localhost",
            port=50204,
            device=device,
            timeout=30.0,
        )
        conn_server.start(blocking=False)
        time.sleep(0.5)

        backbone_server = EdgeModeBackboneServer(
            backbone_layers=wrapped_layers,
            norm=norm_dist,
            skip_mappings=skip_mappings,
            host="localhost",
            port=50205,
            connector_base_port=50204,
            device=device,
            timeout=30.0,
        )

        server_thread = threading.Thread(target=backbone_server.start, kwargs={"blocking": True})
        server_thread.daemon = True
        server_thread.start()
        time.sleep(1.0)

        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            sock.settimeout(30.0)
            sock.connect(("localhost", 50205))

            data = pickle.dumps((
                _serialize_tensor_quantized(embeddings.cpu(), quantize=False),
                _serialize_tensor_quantized(attention_mask.cpu(), quantize=False),
            ))
            _send_msg(sock, EdgeModeMessageType.EMBEDDINGS, data)

            msg_type, response = _recv_msg(sock)
            hidden_states_data, _ = pickle.loads(response)
            output_dist = _deserialize_tensor_quantized(hidden_states_data, device=device)

            sock.close()

            diff = (output_local - output_dist).abs().max().item()
            print(f"Max difference: {diff}")
            print(f"Local output sample: {output_local[0, 0, :4]}")
            print(f"Dist output sample: {output_dist[0, 0, :4]}")

            assert diff < 1e-4, f"Outputs differ too much: {diff}"

        finally:
            backbone_server.stop()
            conn_server.stop()


if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])
