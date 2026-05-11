#!/usr/bin/env python3
"""Local smoke test for async distributed training.

Tests async infrastructure with realistic transformer blocks and multi-layer models.
Run with: python scripts/test_async_smoke.py
"""

import time
import torch
import torch.nn as nn

from src.collaborative.tcp_communication import TCPConfig
from src.collaborative.distributed_training import (
    TrainingEdgeServer,
    MultiConnectorTrainingServer,
)
from src.collaborative.async_distributed_training import (
    AsyncTrainingEdgeClient,
    AsyncDistributedConnector,
)
from src.connectors.transformer import TransformerConnector, TransformerConnectorConfig


def test_async_with_transformer_connectors():
    """Test async with realistic transformer connectors."""
    print("\n" + "=" * 60)
    print("Test 1: Async with Transformer Connectors")
    print("=" * 60)

    hidden_size = 256
    config = TransformerConnectorConfig(
        num_heads=4,
        head_dim=64,
        has_ffn=True,
        dropout=0.0,
    )

    connectors = {
        0: TransformerConnector(hidden_size, config),
        2: TransformerConnector(hidden_size, config),
        4: TransformerConnector(hidden_size, config),
    }

    total_params = sum(
        p.numel() for c in connectors.values() for p in c.parameters()
    )
    print(f"Total connector parameters: {total_params:,}")

    base_port = 52000
    server = MultiConnectorTrainingServer(
        connectors=connectors,
        base_port=base_port,
        host="localhost",
        device="cpu",
    )
    server.start(blocking=False)
    time.sleep(1.0)

    try:
        clients = {}
        async_connectors = {}
        for source_layer in [0, 2, 4]:
            tcp_config = TCPConfig(
                host="localhost",
                port=base_port + source_layer,
                timeout=30.0,
            )
            client = AsyncTrainingEdgeClient(tcp_config, source_layer, source_layer + 2)
            client.connect()
            clients[source_layer] = client
            async_connectors[source_layer] = AsyncDistributedConnector(client, source_layer)

        # Run multiple training steps
        num_steps = 10
        batch_size, seq_len = 2, 64

        for step in range(num_steps):
            activations = {
                layer: torch.randn(batch_size, seq_len, hidden_size)
                for layer in [0, 2, 4]
            }

            # Start all async forwards
            for layer, connector in async_connectors.items():
                connector.start_forward(activations[layer])

            # Finish all forwards
            outputs = {}
            for layer, connector in async_connectors.items():
                outputs[layer] = connector.finish_forward()

            # Backward passes
            for layer in [0, 2, 4]:
                client = clients[layer]
                grad_output = torch.randn_like(outputs[layer])
                step_counter = async_connectors[layer].get_step_counter()
                client.send_backward(grad_output, step_counter)

            # Optimizer step
            for client in clients.values():
                client.send_optimizer_step()

            if (step + 1) % 5 == 0:
                print(f"  Step {step + 1}/{num_steps} complete")

        print("✓ Transformer connector test passed")

    finally:
        for client in clients.values():
            client.shutdown()
        server.stop()


def test_async_vs_sync_timing():
    """Compare async vs sync timing with latency."""
    print("\n" + "=" * 60)
    print("Test 2: Async vs Sync Timing Comparison")
    print("=" * 60)

    hidden_size = 256
    config = TransformerConnectorConfig(num_heads=4, head_dim=64)
    connector = TransformerConnector(hidden_size, config)

    added_latency_ms = 50.0  # 50ms simulated network latency

    tcp_config = TCPConfig(
        host="localhost",
        port=52100,
        timeout=30.0,
        added_latency_ms=added_latency_ms,
    )

    server = TrainingEdgeServer(connector, tcp_config, device="cpu")
    server.start(blocking=False)
    time.sleep(0.5)

    try:
        client = AsyncTrainingEdgeClient(tcp_config, source_layer=0, target_layer=2)
        client.connect()

        batch_size, seq_len = 2, 64
        num_calls = 5

        # Measure sync time
        activations = torch.randn(batch_size, seq_len, hidden_size)
        start = time.perf_counter()
        for _ in range(num_calls):
            output, _ = client.send_forward(activations)
        sync_time = time.perf_counter() - start

        # Measure async initiation time (how fast does start_forward return)
        async_connector = AsyncDistributedConnector(client, source_layer=0)
        start = time.perf_counter()
        async_connector.start_forward(activations)
        async_init_time = time.perf_counter() - start

        # Wait for result
        start = time.perf_counter()
        output = async_connector.finish_forward()
        async_wait_time = time.perf_counter() - start

        print(f"  Added latency: {added_latency_ms}ms per round-trip")
        print(f"  Sync: {num_calls} calls took {sync_time*1000:.1f}ms ({sync_time*1000/num_calls:.1f}ms each)")
        print(f"  Async start_forward: {async_init_time*1000:.2f}ms (should be ~instant)")
        print(f"  Async finish_forward: {async_wait_time*1000:.1f}ms (includes network time)")

        # Verify async start is fast (< 10ms)
        assert async_init_time < 0.01, f"Async init too slow: {async_init_time*1000:.1f}ms"
        print("✓ Async timing test passed")

    finally:
        client.shutdown()
        server.stop()


def test_memory_stability():
    """Test memory doesn't grow over many steps."""
    print("\n" + "=" * 60)
    print("Test 3: Memory Stability")
    print("=" * 60)

    hidden_size = 256
    config = TransformerConnectorConfig(num_heads=4, head_dim=64, has_ffn=True)
    connector = TransformerConnector(hidden_size, config)

    tcp_config = TCPConfig(host="localhost", port=52200, timeout=30.0)
    server = TrainingEdgeServer(connector, tcp_config, device="cpu")
    server.start(blocking=False)
    time.sleep(0.5)

    try:
        client = AsyncTrainingEdgeClient(tcp_config, source_layer=0, target_layer=2)
        client.connect()

        batch_size, seq_len = 4, 128
        num_steps = 50

        import gc
        gc.collect()

        # Measure initial memory (approximate using tensor count)
        initial_tensors = len(gc.get_objects())

        for step in range(num_steps):
            activations = torch.randn(batch_size, seq_len, hidden_size)

            # Async forward
            client.send_forward_async(activations)
            output, step_counter = client.get_forward_result()

            # Backward
            grad_output = torch.randn_like(output)
            client.send_backward(grad_output, step_counter)

            # Optimizer step every 4 steps
            if (step + 1) % 4 == 0:
                client.send_optimizer_step()

            if (step + 1) % 25 == 0:
                gc.collect()
                current_tensors = len(gc.get_objects())
                print(f"  Step {step + 1}: ~{current_tensors - initial_tensors:+d} objects since start")

        # Check server cache is empty
        cache_size = len(server._forward_cache)
        print(f"  Server forward cache size: {cache_size}")
        assert cache_size == 0, f"Cache not cleared: {cache_size} entries"

        print("✓ Memory stability test passed")

    finally:
        client.shutdown()
        server.stop()


def test_gradient_flow():
    """Test gradients flow correctly through async path."""
    print("\n" + "=" * 60)
    print("Test 4: Gradient Flow Verification")
    print("=" * 60)

    hidden_size = 64
    connector = nn.Linear(hidden_size, hidden_size)
    nn.init.normal_(connector.weight, std=0.1)
    original_weight = connector.weight.clone()

    tcp_config = TCPConfig(host="localhost", port=52300, timeout=30.0)
    server = TrainingEdgeServer(connector, tcp_config, device="cpu")
    server.start(blocking=False)
    time.sleep(0.5)

    try:
        client = AsyncTrainingEdgeClient(tcp_config, source_layer=0, target_layer=2)
        client.connect()

        # Forward pass
        activations = torch.randn(2, 4, hidden_size, requires_grad=True)
        client.send_forward_async(activations)
        output, step_counter = client.get_forward_result()

        # Compute "loss" gradient
        grad_output = torch.ones_like(output)

        # Backward pass
        grad_input = client.send_backward(grad_output, step_counter)

        # Check gradient exists and has correct shape
        assert grad_input.shape == activations.shape
        print(f"  Gradient input shape: {grad_input.shape}")

        # Optimizer step
        client.send_optimizer_step()

        # Verify weights changed
        weight_diff = (connector.weight - original_weight).abs().mean()
        print(f"  Mean weight change: {weight_diff:.6f}")
        assert weight_diff > 1e-6, "Weights didn't change after optimizer step"

        print("✓ Gradient flow test passed")

    finally:
        client.shutdown()
        server.stop()


def main():
    print("=" * 60)
    print("ASYNC DISTRIBUTED TRAINING SMOKE TEST")
    print("=" * 60)

    tests = [
        ("Transformer Connectors", test_async_with_transformer_connectors),
        ("Async vs Sync Timing", test_async_vs_sync_timing),
        ("Memory Stability", test_memory_stability),
        ("Gradient Flow", test_gradient_flow),
    ]

    passed = 0
    failed = 0

    for name, test_fn in tests:
        try:
            test_fn()
            passed += 1
        except Exception as e:
            print(f"\n✗ {name} FAILED: {e}")
            import traceback
            traceback.print_exc()
            failed += 1

    print("\n" + "=" * 60)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("=" * 60)

    return 0 if failed == 0 else 1


if __name__ == "__main__":
    exit(main())
