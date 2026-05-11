#!/usr/bin/env python
"""Backbone server for edge mode distributed training.

This server runs only the backbone transformer layers (frozen) and communicates
with the edge training server. The edge server handles embedding, connectors,
LM head, and loss computation.

Architecture (edge mode):
    Backbone Server (this script): frozen transformer layers
    Edge Server: embedding, connectors, LM head, loss computation, optimizer

Usage:
    python scripts/backbone_server.py --config configs/experiments/distributed/lora_gap2_edge_distributed.yaml

The backbone server must be started BEFORE the edge training server.
"""

import argparse
import signal
import sys
from pathlib import Path

import torch

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.insert(0, str(project_root))

from src.config.parser import load_config
from src.collaborative.distributed_training import EdgeModeBackboneServer
from src.collaborative.tcp_communication import TCPConfig
from src.collaborative.quantization import QuantizationConfig, TopKConfig

# Use shared utilities
from src.utils.skip_mappings import generate_skip_mappings_from_config, get_hf_model_id


def get_dtype(precision: str) -> torch.dtype:
    """Convert precision string to torch dtype."""
    if precision == "bf16":
        return torch.bfloat16
    elif precision == "fp16":
        return torch.float16
    else:
        return torch.float32


def load_backbone_model(config, device: str):
    """Load the backbone model (transformer layers only)."""
    from src.models.qwen3 import Qwen3Model
    from src.models.llama import LlamaModel
    from src.models.config import Qwen3Config, LlamaConfig
    from src.models.utils import load_weights_from_hf

    # Get dtype from config
    dtype = get_dtype(config.hardware.precision)
    print(f"[BackboneServer] Loading {config.model.name} backbone in {config.hardware.precision}...")

    # Use shared utility for HF model ID
    hf_model_name = get_hf_model_id(config.model.name)

    if config.model.name == "qwen3":
        model_config = Qwen3Config()
        model = Qwen3Model(model_config)
    else:
        model_config = LlamaConfig()
        model = LlamaModel(model_config)

    # Load pretrained weights with specified dtype
    model = load_weights_from_hf(model, hf_model_name, device=device, dtype=dtype)

    # Freeze all parameters
    for param in model.parameters():
        param.requires_grad = False

    model.eval()
    model.to(device)

    print(f"[BackboneServer] Loaded {config.model.name} with {sum(p.numel() for p in model.parameters())/1e9:.2f}B parameters")

    return model


def main():
    parser = argparse.ArgumentParser(description="Backbone server for edge mode distributed training")
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to config file",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to run backbone on (default: from config or cuda:0)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Host address to bind to (default: from config)",
    )
    parser.add_argument(
        "--base-port",
        type=int,
        default=None,
        help="Base port for TCP communication (default: from config)",
    )
    args = parser.parse_args()

    # Load config
    config = load_config(args.config)

    # Verify edge mode is enabled
    if config.collaborative.distributed.edge_mode != "edge":
        print(f"[BackboneServer] Warning: edge_mode is '{config.collaborative.distributed.edge_mode}', expected 'edge'")
        print("[BackboneServer] This script is for edge mode only. Use edge_training_server.py for server mode.")
        sys.exit(1)

    # Get device
    if args.device:
        device = args.device
    elif config.hardware.device == "auto":
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    else:
        device = config.hardware.device

    # Get host and port (CLI args override config)
    host = args.host or config.collaborative.distributed.host
    base_port = args.base_port or config.collaborative.distributed.base_port

    print(f"[BackboneServer] Using device: {device}")
    print(f"[BackboneServer] Using host: {host}, base_port: {base_port}")

    # Load backbone model
    model = load_backbone_model(config, device)

    # Get skip mappings using shared utility
    skip_mappings = generate_skip_mappings_from_config(config)
    print(f"[BackboneServer] Skip mappings: {skip_mappings}")

    # Create TCP config for main communication
    tcp_config = TCPConfig(
        host=host,
        port=base_port,
        timeout=config.collaborative.distributed.timeout,
        tcp_nodelay=config.collaborative.distributed.tcp_nodelay,
    )

    # Get quantization config from YAML config
    quant_cfg = config.collaborative.distributed.quantization
    quantization_config = QuantizationConfig(
        enabled=quant_cfg.enabled,
        quantize_activations=quant_cfg.quantize_activations,
        quantize_gradients=quant_cfg.quantize_gradients,
    )
    quant_status = "ENABLED" if quant_cfg.enabled else "DISABLED"
    print(f"[BackboneServer] INT8 quantization: {quant_status}")

    # Get Top-K config from YAML config
    topk_cfg = config.collaborative.distributed.topk
    topk_config = TopKConfig(
        enabled=topk_cfg.enabled,
        k=topk_cfg.k,
        residual_accumulation=topk_cfg.residual_accumulation,
    )
    topk_status = f"ENABLED (k={topk_cfg.k})" if topk_cfg.enabled else "DISABLED"
    print(f"[BackboneServer] Top-K compression: {topk_status}")

    # Create and start backbone server
    server = EdgeModeBackboneServer(
        backbone_layers=model.layers,
        norm=model.norm,
        skip_mappings=skip_mappings,
        config=tcp_config,
        device=device,
        quantization_config=quantization_config,
        topk_config=topk_config,
    )

    # Handle shutdown signals
    def signal_handler(signum, frame):
        print("\n[BackboneServer] Received shutdown signal, stopping...")
        server.stop()
        sys.exit(0)

    signal.signal(signal.SIGINT, signal_handler)
    signal.signal(signal.SIGTERM, signal_handler)

    print(f"[BackboneServer] Starting backbone server on {tcp_config.host}:{tcp_config.port}")
    print("[BackboneServer] Press Ctrl+C to stop")

    try:
        server.start(blocking=True)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        print("[BackboneServer] Shutdown complete")


if __name__ == "__main__":
    main()
