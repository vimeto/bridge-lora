#!/usr/bin/env python3
"""Local smoke test for async edge mode distributed training.

Tests the AsyncEdgeModeBackboneClient with a mock backbone server.
Run with: python scripts/test_async_edge_mode_smoke.py
"""

import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
from typing import Dict, List, Tuple

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.collaborative.tcp_communication import TCPConfig
from src.collaborative.distributed_training import EdgeModeBackboneServer
from src.collaborative.async_distributed_training import AsyncEdgeModeBackboneClient
from src.connectors.lora import LoRAConnector
from src.config.schema import LoRAConnectorConfig


class MockTransformerLayer(nn.Module):
    """Simple mock transformer layer for testing."""

    def __init__(self, hidden_size: int):
        super().__init__()
        self.hidden_size = hidden_size
        self.linear = nn.Linear(hidden_size, hidden_size)
        # Initialize as identity-ish for predictable outputs
        nn.init.eye_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor = None,
        position_ids: torch.Tensor = None,
    ) -> torch.Tensor:
        return self.linear(hidden_states) + hidden_states * 0.1  # Slight modification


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


def test_async_edge_mode_basic():
    """Test basic async edge mode communication."""
    print("\n" + "=" * 60)
    print("Test 1: Basic Async Edge Mode Communication")
    print("=" * 60)

    hidden_size = 128
    num_layers = 8
    skip_distance = 2
    port = 53000

    # Create skip mappings (layer 0->2, 2->4, 4->6)
    skip_mappings = [(i, i + skip_distance) for i in range(0, num_layers - skip_distance, skip_distance)]
    print(f"  Skip mappings: {skip_mappings}")

    # Create mock backbone
    layers, norm = create_mock_backbone(hidden_size, num_layers)

    # Create TCP config
    tcp_config = TCPConfig(
        host="localhost",
        port=port,
        timeout=30.0,
        tcp_nodelay=True,
    )

    # Create backbone server
    server = EdgeModeBackboneServer(
        backbone_layers=layers,
        norm=norm,
        skip_mappings=skip_mappings,
        config=tcp_config,
        device="cpu",
    )
    server.start(blocking=False)
    time.sleep(1.0)

    try:
        # Create async client
        async_client = AsyncEdgeModeBackboneClient(config=tcp_config)
        async_client.connect()
        print("  Connected to backbone server")

        # Test forward pass
        batch_size, seq_len = 2, 16
        embeddings = torch.randn(batch_size, seq_len, hidden_size)
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

        # Start async forward
        start = time.perf_counter()
        async_client.send_embeddings_async(embeddings, attention_mask)
        async_init_time = time.perf_counter() - start
        print(f"  Async send_embeddings took: {async_init_time*1000:.2f}ms (should be fast)")

        # Get result
        start = time.perf_counter()
        hidden_states, skip_activations, step_counter = async_client.get_backbone_result()
        result_time = time.perf_counter() - start
        print(f"  get_backbone_result took: {result_time*1000:.1f}ms")

        # Verify outputs
        assert hidden_states.shape == embeddings.shape, \
            f"Output shape mismatch: {hidden_states.shape} vs {embeddings.shape}"
        assert len(skip_activations) == len(skip_mappings), \
            f"Skip activations count mismatch: {len(skip_activations)} vs {len(skip_mappings)}"

        for source_layer in skip_activations:
            assert skip_activations[source_layer].shape == embeddings.shape, \
                f"Skip activation shape mismatch at layer {source_layer}"

        print(f"  Hidden states shape: {hidden_states.shape}")
        print(f"  Skip activations for layers: {list(skip_activations.keys())}")
        print(f"  Step counter: {step_counter}")

        # Verify async start is fast
        assert async_init_time < 0.1, f"Async init too slow: {async_init_time*1000:.1f}ms"

        print("PASSED")

    finally:
        async_client.shutdown()
        server.stop()


def test_async_edge_mode_multiple_steps():
    """Test multiple forward passes in sequence."""
    print("\n" + "=" * 60)
    print("Test 2: Multiple Forward Passes")
    print("=" * 60)

    hidden_size = 128
    num_layers = 8
    skip_distance = 2
    port = 53100

    skip_mappings = [(i, i + skip_distance) for i in range(0, num_layers - skip_distance, skip_distance)]
    layers, norm = create_mock_backbone(hidden_size, num_layers)

    tcp_config = TCPConfig(host="localhost", port=port, timeout=30.0)
    server = EdgeModeBackboneServer(
        backbone_layers=layers, norm=norm, skip_mappings=skip_mappings,
        config=tcp_config, device="cpu",
    )
    server.start(blocking=False)
    time.sleep(1.0)

    try:
        async_client = AsyncEdgeModeBackboneClient(config=tcp_config)
        async_client.connect()

        num_steps = 10
        batch_size, seq_len = 2, 16

        for step in range(num_steps):
            embeddings = torch.randn(batch_size, seq_len, hidden_size)
            attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

            # Start async forward
            async_client.send_embeddings_async(embeddings, attention_mask)

            # Get result
            hidden_states, skip_activations, step_counter = async_client.get_backbone_result()

            # Verify step counter increments
            assert step_counter == step, f"Step counter mismatch: {step_counter} vs {step}"

            if (step + 1) % 5 == 0:
                print(f"  Step {step + 1}/{num_steps} complete")

        print("PASSED")

    finally:
        async_client.shutdown()
        server.stop()


def test_async_edge_mode_with_connectors():
    """Test async edge mode with actual connector application."""
    print("\n" + "=" * 60)
    print("Test 3: With Connector Application")
    print("=" * 60)

    hidden_size = 128
    num_layers = 8
    skip_distance = 2
    port = 53200

    skip_mappings = [(i, i + skip_distance) for i in range(0, num_layers - skip_distance, skip_distance)]
    layers, norm = create_mock_backbone(hidden_size, num_layers)

    # Create connectors for each skip mapping
    lora_config = LoRAConnectorConfig(rank=4, alpha=8.0, dropout=0.0)
    connectors: Dict[int, nn.Module] = {}
    for source_layer, _ in skip_mappings:
        connectors[source_layer] = LoRAConnector(hidden_size, lora_config)

    total_params = sum(p.numel() for c in connectors.values() for p in c.parameters())
    print(f"  Total connector parameters: {total_params:,}")

    tcp_config = TCPConfig(host="localhost", port=port, timeout=30.0)
    server = EdgeModeBackboneServer(
        backbone_layers=layers, norm=norm, skip_mappings=skip_mappings,
        config=tcp_config, device="cpu",
    )
    server.start(blocking=False)
    time.sleep(1.0)

    try:
        async_client = AsyncEdgeModeBackboneClient(config=tcp_config)
        async_client.connect()

        batch_size, seq_len = 2, 16
        embeddings = torch.randn(batch_size, seq_len, hidden_size)
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

        # Start async forward
        async_client.send_embeddings_async(embeddings, attention_mask)

        # Get result
        hidden_states, skip_activations, step_counter = async_client.get_backbone_result()

        # Apply connectors (like edge_mode_train.py does)
        for source_layer, skip_activation in skip_activations.items():
            if source_layer in connectors:
                connector = connectors[source_layer]
                skip_activation = skip_activation.detach().requires_grad_(True)
                connector_output = connector(skip_activation)
                hidden_states = hidden_states + connector_output

        # Now hidden_states includes connector outputs
        print(f"  Final hidden states shape: {hidden_states.shape}")

        # Test backward through connectors
        loss = hidden_states.sum()
        loss.backward()

        # Check gradients exist
        for source_layer, connector in connectors.items():
            has_grad = any(p.grad is not None for p in connector.parameters())
            assert has_grad, f"No gradient for connector at layer {source_layer}"

        print("  Gradients computed successfully")
        print("PASSED")

    finally:
        async_client.shutdown()
        server.stop()


def test_async_vs_sync_timing():
    """Compare async start vs sync behavior."""
    print("\n" + "=" * 60)
    print("Test 4: Async Timing Verification")
    print("=" * 60)

    hidden_size = 128
    num_layers = 8
    skip_distance = 2
    port = 53300

    # Add latency to make timing differences visible
    added_latency_ms = 50.0

    skip_mappings = [(i, i + skip_distance) for i in range(0, num_layers - skip_distance, skip_distance)]
    layers, norm = create_mock_backbone(hidden_size, num_layers)

    tcp_config = TCPConfig(
        host="localhost",
        port=port,
        timeout=30.0,
        added_latency_ms=added_latency_ms,
    )
    server = EdgeModeBackboneServer(
        backbone_layers=layers, norm=norm, skip_mappings=skip_mappings,
        config=tcp_config, device="cpu",
    )
    server.start(blocking=False)
    time.sleep(1.0)

    try:
        async_client = AsyncEdgeModeBackboneClient(config=tcp_config)
        async_client.connect()

        batch_size, seq_len = 2, 16
        embeddings = torch.randn(batch_size, seq_len, hidden_size)
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long)

        # Measure sync call (send + receive)
        start = time.perf_counter()
        hidden_states, skip_activations, step_counter = async_client.send_embeddings(
            embeddings, attention_mask
        )
        sync_time = time.perf_counter() - start

        # Measure async start time
        start = time.perf_counter()
        async_client.send_embeddings_async(embeddings, attention_mask)
        async_start_time = time.perf_counter() - start

        # Measure async finish time
        start = time.perf_counter()
        hidden_states, skip_activations, step_counter = async_client.get_backbone_result()
        async_finish_time = time.perf_counter() - start

        print(f"  Added latency: {added_latency_ms}ms per round-trip")
        print(f"  Sync call time: {sync_time*1000:.1f}ms")
        print(f"  Async start time: {async_start_time*1000:.2f}ms (should be instant)")
        print(f"  Async finish time: {async_finish_time*1000:.1f}ms")

        # Verify async start is fast
        assert async_start_time < 0.01, f"Async start too slow: {async_start_time*1000:.1f}ms"

        print("PASSED")

    finally:
        async_client.shutdown()
        server.stop()


def main():
    print("=" * 60)
    print("ASYNC EDGE MODE SMOKE TEST")
    print("=" * 60)

    tests = [
        ("Basic Communication", test_async_edge_mode_basic),
        ("Multiple Forward Passes", test_async_edge_mode_multiple_steps),
        ("With Connector Application", test_async_edge_mode_with_connectors),
        ("Async Timing Verification", test_async_vs_sync_timing),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"\n FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 60)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("=" * 60)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    exit(main())
