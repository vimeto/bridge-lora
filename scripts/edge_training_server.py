#!/usr/bin/env python3
"""Edge training server for distributed collaborative training.

This script runs the edge device process that handles connector training:
1. Loads connector modules based on config
2. Creates optimizer for connector parameters
3. Starts TCP servers for each connector
4. Handles forward/backward passes and optimizer steps

The edge server maintains state (forward cache, gradients) and runs the
optimizer when signaled by the server process.

Usage:
    # Start edge training server with config
    python scripts/edge_training_server.py --config configs/experiments/aya_lora_rank4.yaml

    # With explicit settings
    python scripts/edge_training_server.py \\
        --config configs/experiments/aya_lora_rank4.yaml \\
        --device cuda:7 \\
        --host localhost \\
        --base-port 50000 \\
        --lr 1e-4

    # Resume from checkpoint
    python scripts/edge_training_server.py \\
        --config configs/experiments/aya_lora_rank4.yaml \\
        --checkpoint checkpoints/connectors.pt

Architecture:
    This process runs on GPU 7 (or specified device) and:
    1. Creates connector modules based on config
    2. Creates shared optimizer for all connectors
    3. Starts TCP servers (one per connector, port = base_port + source_layer)
    4. Handles forward pass: caches input, returns output
    5. Handles backward pass: computes gradients, accumulates on parameters
    6. Handles optimizer step: runs optimizer.step(), clears gradients
"""

import argparse
import signal
import sys
from pathlib import Path
from typing import Dict, Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from src.config.parser import load_config
from src.config.schema import ExperimentConfig
from src.connectors.factory import create_connector
from src.collaborative.distributed_training import MultiConnectorTrainingServer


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
) -> Dict[int, torch.nn.Module]:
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
        max_source_layer = num_layers - skip_distance
        source_layers = list(range(0, max_source_layer, skip_distance))
    elif config.connectors.custom_mappings:
        source_layers = [m["source"] for m in config.connectors.custom_mappings]
    else:
        raise ValueError(f"Unsupported strategy: {config.connectors.strategy}")

    # Create connectors
    connectors = {}
    for source_layer in source_layers:
        layer_config = config.connectors.get_config_for_layer(source_layer)
        if layer_config is None:
            continue

        connector_type, connector_cfg = layer_config
        connector = create_connector(connector_type, hidden_size, connector_cfg)
        connectors[source_layer] = connector
        print(f"[EdgeTrainingServer] Created {connector_type} connector for layer {source_layer}")

    return connectors


def main():
    parser = argparse.ArgumentParser(
        description="Edge training server for distributed collaborative training",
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
        "--lr",
        type=float,
        default=None,
        help="Learning rate (default: from config)",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=0.01,
        help="Weight decay for AdamW (default: 0.01)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume from",
    )
    parser.add_argument(
        "--save-checkpoint",
        type=str,
        default=None,
        help="Path to save final checkpoint",
    )

    args = parser.parse_args()

    # Load config
    print(f"[EdgeTrainingServer] Loading config from {args.config}")
    config = load_config(args.config)

    # Get settings (prefer CLI args over config)
    dist_config = config.collaborative.distributed
    device = args.device or dist_config.edge_device or "cuda:0"
    host = args.host or dist_config.host or "localhost"
    base_port = args.base_port or dist_config.base_port or 50000
    lr = args.lr or config.training.learning_rate

    print(f"[EdgeTrainingServer] Device: {device}")
    print(f"[EdgeTrainingServer] Host: {host}")
    print(f"[EdgeTrainingServer] Base port: {base_port}")
    print(f"[EdgeTrainingServer] Learning rate: {lr}")

    # Check device availability
    if device.startswith("cuda"):
        if not torch.cuda.is_available():
            print("[EdgeTrainingServer] CUDA not available, falling back to CPU")
            device = "cpu"
        else:
            if ":" in device:
                device_idx = int(device.split(":")[1])
                if device_idx >= torch.cuda.device_count():
                    print(
                        f"[EdgeTrainingServer] CUDA device {device_idx} not available "
                        f"(only {torch.cuda.device_count()} devices), using cuda:0"
                    )
                    device = "cuda:0"

    # Determine dtype from config
    precision = config.hardware.precision
    if precision == "bf16":
        dtype = torch.bfloat16
    elif precision == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32
    print(f"[EdgeTrainingServer] Precision: {precision} (dtype={dtype})")

    # Create connectors
    connectors = create_connectors_from_config(config)

    if not connectors:
        print("[EdgeTrainingServer] No connectors to serve, exiting")
        return

    # Convert connectors to correct dtype
    for layer_idx, connector in connectors.items():
        connectors[layer_idx] = connector.to(dtype)

    # Count parameters
    total_params = sum(
        p.numel() for c in connectors.values() for p in c.parameters()
    )
    trainable_params = sum(
        p.numel() for c in connectors.values() for p in c.parameters() if p.requires_grad
    )
    print(f"[EdgeTrainingServer] Total connector parameters: {total_params:,}")
    print(f"[EdgeTrainingServer] Trainable parameters: {trainable_params:,}")

    # Create server with shared optimizer
    server = MultiConnectorTrainingServer(
        connectors=connectors,
        base_port=base_port,
        host=host,
        device=device,
        optimizer_class=torch.optim.AdamW,
        optimizer_kwargs={"lr": lr, "weight_decay": args.weight_decay},
    )

    # Load checkpoint if provided
    if args.checkpoint:
        print(f"[EdgeTrainingServer] Loading checkpoint from {args.checkpoint}")
        server.load_checkpoint(args.checkpoint)

    # Handle graceful shutdown
    save_on_exit = args.save_checkpoint

    def signal_handler(signum, frame):
        print("\n[EdgeTrainingServer] Shutting down...")
        if save_on_exit:
            print(f"[EdgeTrainingServer] Saving checkpoint to {save_on_exit}")
            server.save_checkpoint(save_on_exit)
        server.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    # Start server (blocking)
    print(f"[EdgeTrainingServer] Starting servers for {len(connectors)} connectors...")
    try:
        server.start(blocking=True)
    finally:
        if save_on_exit:
            print(f"[EdgeTrainingServer] Saving checkpoint to {save_on_exit}")
            server.save_checkpoint(save_on_exit)


if __name__ == "__main__":
    main()
