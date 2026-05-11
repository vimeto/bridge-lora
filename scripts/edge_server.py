#!/usr/bin/env python3
"""Edge server process for distributed collaborative inference.

This script runs the edge device process that handles connector computations.
It loads the connector modules and starts TCP servers to receive activations
from the backbone process.

Usage:
    # Start edge server with config file
    python scripts/edge_server.py --config configs/experiments/distributed/example.yaml

    # Start with explicit settings
    python scripts/edge_server.py \\
        --config configs/experiments/aya_lora_rank4.yaml \\
        --device cuda:7 \\
        --host localhost \\
        --base-port 50000

    # Load pretrained connectors
    python scripts/edge_server.py \\
        --config configs/experiments/aya_lora_rank4.yaml \\
        --checkpoint checkpoints/connectors.pt

Architecture:
    This process runs on GPU 7 (or specified device) and:
    1. Creates connector modules based on config
    2. Starts TCP servers (one per connector, port = base_port + source_layer)
    3. Waits for activation tensors from backbone process
    4. Runs connector forward pass
    5. Sends results back

    The backbone process (train.py or inference script) connects to these
    servers when collaborative.distributed.enabled=True.
"""

import argparse
import signal
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from src.config.parser import load_config
from src.config.schema import ExperimentConfig
from src.connectors.factory import create_connector
from src.collaborative.tcp_communication import (
    MultiConnectorTCPServer,
    TCPConfig,
    TCPEdgeServer,
)


def get_model_hidden_size(model_name: str) -> int:
    """Get hidden size for a model."""
    if model_name == "qwen3":
        return 2560
    elif model_name == "llama":
        return 3072
    else:
        raise ValueError(f"Unknown model: {model_name}")


def get_num_layers(model_name: str) -> int:
    """Get number of layers for a model."""
    if model_name == "qwen3":
        return 36
    elif model_name == "llama":
        return 28
    else:
        raise ValueError(f"Unknown model: {model_name}")


def create_connectors_from_config(
    config: ExperimentConfig,
) -> dict[int, torch.nn.Module]:
    """Create connector modules from experiment config.

    Args:
        config: Experiment configuration

    Returns:
        Dict mapping source layer index to connector module
    """
    hidden_size = get_model_hidden_size(config.model.name)
    num_layers = get_num_layers(config.model.name)
    skip_distance = config.connectors.skip_distance

    # Determine source layers based on strategy
    if config.connectors.strategy == "uniform":
        # Uniform placement: connectors at 0, skip_distance, 2*skip_distance, ...
        max_source_layer = num_layers - skip_distance
        source_layers = list(range(0, max_source_layer, skip_distance))
    elif config.connectors.custom_mappings:
        # Custom mappings
        source_layers = [m["source"] for m in config.connectors.custom_mappings]
    else:
        raise ValueError(f"Unsupported strategy: {config.connectors.strategy}")

    # Create connectors
    connectors = {}
    for source_layer in source_layers:
        # Get config for this layer
        layer_config = config.connectors.get_config_for_layer(source_layer)
        if layer_config is None:
            continue

        connector_type, connector_cfg = layer_config
        connector = create_connector(connector_type, hidden_size, connector_cfg)
        connectors[source_layer] = connector
        print(f"[EdgeServer] Created {connector_type} connector for layer {source_layer}")

    return connectors


def load_connector_weights(
    connectors: dict[int, torch.nn.Module],
    checkpoint_path: str,
) -> None:
    """Load pretrained connector weights.

    Args:
        connectors: Dict of connector modules
        checkpoint_path: Path to checkpoint file
    """
    print(f"[EdgeServer] Loading weights from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

    # Handle different checkpoint formats
    if "connectors" in checkpoint:
        state_dict = checkpoint["connectors"]
    elif "model_state_dict" in checkpoint:
        # Extract connector weights from full model checkpoint
        state_dict = {}
        for key, value in checkpoint["model_state_dict"].items():
            if "skip_connectors" in key:
                # Extract layer index and param name
                # e.g., "model.skip_connectors.0.lora_A.weight" -> (0, "lora_A.weight")
                parts = key.split("skip_connectors.")[1].split(".", 1)
                layer_idx = int(parts[0])
                param_name = parts[1]
                if layer_idx not in state_dict:
                    state_dict[layer_idx] = {}
                state_dict[layer_idx][param_name] = value
    else:
        state_dict = checkpoint

    # Load weights into connectors
    for layer_idx, connector in connectors.items():
        if layer_idx in state_dict:
            connector.load_state_dict(state_dict[layer_idx])
            print(f"[EdgeServer] Loaded weights for layer {layer_idx}")
        elif str(layer_idx) in state_dict:
            connector.load_state_dict(state_dict[str(layer_idx)])
            print(f"[EdgeServer] Loaded weights for layer {layer_idx}")


def main():
    parser = argparse.ArgumentParser(
        description="Edge server for distributed collaborative inference",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to experiment config YAML file",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run computations on (default: from config or cuda:0)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Host address to bind to (default: from config or localhost)",
    )
    parser.add_argument(
        "--base-port",
        type=int,
        default=None,
        help="Base port number (default: from config or 50000)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to connector checkpoint file",
    )
    parser.add_argument(
        "--added-latency-ms",
        type=float,
        default=None,
        help="Additional simulated latency in ms (default: from config)",
    )

    args = parser.parse_args()

    # Load config
    print(f"[EdgeServer] Loading config from {args.config}")
    config = load_config(args.config)

    # Get distributed settings (prefer CLI args over config)
    dist_config = config.collaborative.distributed
    device = args.device or dist_config.edge_device or "cuda:0"
    host = args.host or dist_config.host or "localhost"
    base_port = args.base_port or dist_config.base_port or 50000
    added_latency_ms = (
        args.added_latency_ms
        if args.added_latency_ms is not None
        else dist_config.added_latency_ms
    )

    print(f"[EdgeServer] Device: {device}")
    print(f"[EdgeServer] Host: {host}")
    print(f"[EdgeServer] Base port: {base_port}")
    print(f"[EdgeServer] Added latency: {added_latency_ms}ms")

    # Check device availability
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            print("[EdgeServer] CUDA not available, falling back to CPU")
            device = "cpu"
        else:
            # Parse device index
            if ":" in device:
                device_idx = int(device.split(":")[1])
                if device_idx >= torch.cuda.device_count():
                    print(
                        f"[EdgeServer] CUDA device {device_idx} not available "
                        f"(only {torch.cuda.device_count()} devices), using cuda:0"
                    )
                    device = "cuda:0"

    # Create connectors
    connectors = create_connectors_from_config(config)

    if not connectors:
        print("[EdgeServer] No connectors to serve, exiting")
        return

    # Load checkpoint if provided
    if args.checkpoint:
        load_connector_weights(connectors, args.checkpoint)

    # Create and start server
    server = MultiConnectorTCPServer(
        connectors=connectors,
        base_port=base_port,
        host=host,
        device=device,
        added_latency_ms=added_latency_ms,
    )

    # Handle graceful shutdown
    def signal_handler(signum, frame):
        print("\n[EdgeServer] Shutting down...")
        server.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Start server (blocking)
    print(f"[EdgeServer] Starting servers for {len(connectors)} connectors...")
    server.start(blocking=True)


if __name__ == "__main__":
    main()
