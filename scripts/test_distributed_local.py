#!/usr/bin/env python3
"""Local end-to-end test for distributed edge-server communication.

This script tests the TCP communication by:
1. Creating connector modules
2. Starting edge server in a background thread
3. Running a simulated forward pass with TCP communication
4. Verifying outputs and timing metrics

Usage:
    python scripts/test_distributed_local.py

This test does NOT require loading the full model weights, making it fast
for local verification of the distributed infrastructure.
"""

import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn

from src.collaborative import (
    MultiConnectorTCPServer,
    DistributedLayerSplitter,
    DistributedLayerSplitConfig,
    CommunicationTracker,
)
from src.connectors.lora import LoRAConnector
from src.connectors.config import LoRAConfig


def create_test_connectors(hidden_size: int = 256, num_connectors: int = 4, skip_distance: int = 2):
    """Create test connectors for each skip position."""
    lora_config = LoRAConfig(rank=4, alpha=8.0)
    connectors = {}

    for i in range(num_connectors):
        source_layer = i * skip_distance
        connectors[source_layer] = LoRAConnector(hidden_size, lora_config)

    return connectors


def run_test():
    """Run the end-to-end distributed test."""
    print("=" * 60)
    print("Distributed Edge-Server Communication Test")
    print("=" * 60)

    # Configuration
    hidden_size = 256
    num_connectors = 4
    skip_distance = 2
    batch_size = 2
    seq_len = 64
    base_port = 56000  # Use high port to avoid conflicts

    print(f"\nConfiguration:")
    print(f"  Hidden size: {hidden_size}")
    print(f"  Num connectors: {num_connectors}")
    print(f"  Skip distance: {skip_distance}")
    print(f"  Batch size: {batch_size}")
    print(f"  Sequence length: {seq_len}")
    print(f"  Base port: {base_port}")

    # Create connectors
    print("\n1. Creating connectors...")
    connectors = create_test_connectors(hidden_size, num_connectors, skip_distance)
    print(f"   Created {len(connectors)} connectors at layers: {list(connectors.keys())}")

    # Start edge server
    print("\n2. Starting edge server...")
    server = MultiConnectorTCPServer(
        connectors=connectors,
        base_port=base_port,
        host="localhost",
        device="cpu",  # Use CPU for testing
        added_latency_ms=0.0,
    )
    server.start(blocking=False)
    time.sleep(1.0)  # Wait for servers to start
    print("   Edge server started!")

    try:
        # Create distributed layer splitter
        print("\n3. Creating distributed layer splitter...")
        splitter_config = DistributedLayerSplitConfig(
            host="localhost",
            base_port=base_port,
        )
        splitter = DistributedLayerSplitter(splitter_config)

        # Setup skip mappings
        skip_mappings = [
            (source, source + skip_distance, None)
            for source in connectors.keys()
        ]
        splitter.setup_connectors(skip_mappings)
        print(f"   Setup {len(skip_mappings)} skip mappings")

        # Create communication tracker
        comm_tracker = CommunicationTracker()

        # Simulate forward pass
        print("\n4. Running simulated forward pass...")
        num_steps = 5

        for step in range(num_steps):
            comm_tracker.start_step()

            # Simulate activations at each source layer
            for source_layer in connectors.keys():
                activations = torch.randn(batch_size, seq_len, hidden_size)

                # Send to edge server via TCP
                output, timing = splitter.process_connector(source_layer, activations)

                # Track communication
                comm_tracker.record_edge_transfer(
                    device_id=source_layer,
                    timing=timing,
                    tensor_bytes=timing.get("tensor_bytes", 0),
                )

                # Verify output shape
                assert output.shape == activations.shape, \
                    f"Output shape mismatch: {output.shape} vs {activations.shape}"

            step_metrics = comm_tracker.end_step()
            print(f"   Step {step + 1}/{num_steps}: "
                  f"network={step_metrics['collab/step_network_time_ms']:.2f}ms, "
                  f"compute={step_metrics['collab/step_compute_time_ms']:.2f}ms")

        # Print statistics
        print("\n5. Communication Statistics:")
        print("-" * 40)

        stats = splitter.get_all_stats()
        print(f"   Total network time: {stats['total_network_time_ms']:.2f}ms")
        print(f"   Total compute time: {stats['total_compute_time_ms']:.2f}ms")
        print(f"   Total transfers: {stats['total_transfers']}")
        print(f"   Network overhead ratio: {stats['network_overhead_ratio']:.2%}")

        wandb_metrics = comm_tracker.get_wandb_metrics()
        print(f"\n   Latency p50: {wandb_metrics['collab/latency_p50_ms']:.2f}ms")
        print(f"   Latency p95: {wandb_metrics['collab/latency_p95_ms']:.2f}ms")
        print(f"   Latency p99: {wandb_metrics['collab/latency_p99_ms']:.2f}ms")
        print(f"   Total bytes transferred: {wandb_metrics['collab/total_bytes_transferred_gb']:.4f}GB")

        # Per-device stats
        print("\n   Per-device statistics:")
        for source_layer, device_stats in stats['per_device_stats'].items():
            print(f"     Layer {source_layer}: "
                  f"{device_stats['num_transfers']} transfers, "
                  f"avg {device_stats['avg_transfer_time_ms']:.2f}ms, "
                  f"bandwidth {device_stats['avg_bandwidth_mbps']:.2f}Mbps")

        print("\n" + "=" * 60)
        print("TEST PASSED!")
        print("=" * 60)
        return True

    except Exception as e:
        print(f"\nTEST FAILED: {e}")
        import traceback
        traceback.print_exc()
        return False

    finally:
        print("\n6. Stopping edge server...")
        server.stop()
        print("   Done!")


if __name__ == "__main__":
    success = run_test()
    sys.exit(0 if success else 1)
