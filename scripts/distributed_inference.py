#!/usr/bin/env python3
"""Distributed inference script for testing edge-server communication.

This script runs inference with the backbone on one process while connectors
run on a separate edge server process via TCP.

Usage:
    # Terminal 1: Start edge server
    python scripts/edge_server.py --config configs/experiments/aya_lora_rank4.yaml

    # Terminal 2: Run distributed inference
    python scripts/distributed_inference.py --config configs/experiments/aya_lora_rank4.yaml

    # With custom settings
    python scripts/distributed_inference.py \\
        --config configs/experiments/aya_lora_rank4.yaml \\
        --input "Hello, how are you?" \\
        --max-tokens 50 \\
        --host localhost \\
        --base-port 50000
"""

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch

from src.config.parser import load_config
from src.models.qwen3 import Qwen3ForCausalLM
from src.models.llama import LlamaForCausalLM
from src.models.config import Qwen3Config, LlamaConfig
from src.collaborative import (
    DistributedLayerSplitter,
    DistributedLayerSplitConfig,
    CommunicationTracker,
)


# HuggingFace model ID mapping
HF_MODEL_MAPPING = {
    "qwen3": "Qwen/Qwen3-4B",
    "llama": "meta-llama/Llama-3.2-3B",
}


def load_weights_from_safetensors(model, model_name: str, target_dtype=None):
    """Load pretrained weights from safetensors files.

    This avoids using AutoModelForCausalLM which may not support newer models
    on older transformers versions. Uses the same approach as train.py which
    is proven to work on LUMI.
    """
    # Import inside function (same pattern as train.py)
    from safetensors import safe_open
    from huggingface_hub import snapshot_download

    hf_model_id = HF_MODEL_MAPPING.get(model_name)
    if not hf_model_id:
        raise ValueError(f"Unknown model: {model_name}")

    print(f"  Downloading/loading from: {hf_model_id}")

    # Get path to cached model files
    model_path = snapshot_download(
        hf_model_id,
        local_files_only=True,
        allow_patterns=["*.safetensors", "*.json"],
    )
    print(f"  Model path: {model_path}")

    # Find safetensor files
    safetensor_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if not safetensor_files:
        raise RuntimeError(f"No safetensors files found in {model_path}")

    print(f"  Found {len(safetensor_files)} safetensors files")

    # Load tensors from all safetensors files (same approach as train.py)
    our_state_dict = {}
    for sf_file in safetensor_files:
        print(f"    Loading {Path(sf_file).name}...")
        with safe_open(sf_file, framework="pt", device="cpu") as f:
            for key in f.keys():
                # Remove "model." prefix if present (HuggingFace format)
                clean_key = key[6:] if key.startswith("model.") else key
                tensor = f.get_tensor(key)

                # Convert dtype if requested
                if target_dtype is not None and tensor.is_floating_point():
                    tensor = tensor.to(target_dtype)

                our_state_dict[clean_key] = tensor

    # Load into model
    missing, unexpected = model.load_state_dict(our_state_dict, strict=False)
    if missing:
        print(f"  Warning: Missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"  Warning: Unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")

    print(f"  Loaded {len(our_state_dict)} tensors")
    return model


def get_model_class(model_name: str):
    """Get model class and config for a model name."""
    if model_name == "qwen3":
        return Qwen3ForCausalLM, Qwen3Config()
    elif model_name == "llama":
        return LlamaForCausalLM, LlamaConfig()
    else:
        raise ValueError(f"Unknown model: {model_name}")


def get_skip_mappings(model_name: str, skip_distance: int):
    """Get skip mappings for a model."""
    if model_name == "qwen3":
        num_layers = 36
    elif model_name == "llama":
        num_layers = 28
    else:
        raise ValueError(f"Unknown model: {model_name}")

    max_source_layer = num_layers - skip_distance
    source_layers = list(range(0, max_source_layer, skip_distance))

    # Return (source, target, None) tuples - connector is on edge server
    return [(s, s + skip_distance, None) for s in source_layers]


def run_inference_with_tcp(
    model,
    tokenizer,
    input_text: str,
    splitter: DistributedLayerSplitter,
    comm_tracker: CommunicationTracker,
    skip_targets: dict,
    max_tokens: int = 50,
    device: str = "cuda:0",
):
    """
    Run inference with distributed connectors.

    This is a simplified inference that demonstrates the TCP communication.
    For each forward pass, activations at skip source layers are sent to
    the edge server, processed through connectors, and added back.
    """
    model.eval()

    # Tokenize input
    input_ids = tokenizer.encode(input_text, return_tensors="pt").to(device)
    generated_ids = input_ids.clone()

    print(f"\nInput: {input_text}")
    print(f"Generating {max_tokens} tokens with distributed connectors...")

    total_inference_time = 0.0

    with torch.no_grad():
        for step in range(max_tokens):
            comm_tracker.start_step()
            step_start = time.perf_counter()

            # Get embeddings
            hidden_states = model.model.embed_tokens(generated_ids)

            # Prepare attention mask
            batch_size, seq_len = generated_ids.shape
            attention_mask = torch.ones(batch_size, seq_len, device=device)

            # Convert to 4D mask
            from src.models.base import prepare_causal_mask
            attention_mask = prepare_causal_mask(attention_mask, batch_size, seq_len, seq_len)

            # Store hidden states for skip connections
            skip_cache = {}

            # Forward through layers with distributed connectors
            for layer_idx, layer in enumerate(model.model.layers):
                hidden_states, _ = layer(hidden_states, attention_mask=attention_mask)

                # Apply skip connector via TCP if this is a target layer
                if layer_idx in skip_targets:
                    for source_layer_idx in skip_targets[layer_idx]:
                        if source_layer_idx in skip_cache:
                            activations = skip_cache[source_layer_idx]

                            # Send to edge server via TCP
                            skip_output, timing = splitter.process_connector(
                                source_layer_idx, activations
                            )

                            # Track communication
                            comm_tracker.record_edge_transfer(
                                device_id=source_layer_idx,
                                timing=timing,
                                tensor_bytes=timing.get("tensor_bytes", 0),
                            )

                            # Add skip connection
                            hidden_states = hidden_states + skip_output

                # Cache for skip connections
                if splitter.has_connector(layer_idx):
                    skip_cache[layer_idx] = hidden_states.clone()

            # Final norm and LM head
            hidden_states = model.model.norm(hidden_states)
            logits = model.lm_head(hidden_states)

            # Get next token
            next_token_logits = logits[:, -1, :]
            next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            # Append to generated
            generated_ids = torch.cat([generated_ids, next_token], dim=1)

            step_time = time.perf_counter() - step_start
            total_inference_time += step_time

            step_metrics = comm_tracker.end_step()

            # Check for EOS
            if next_token.item() == tokenizer.eos_token_id:
                break

    # Decode output
    output_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

    return output_text, total_inference_time


def main():
    parser = argparse.ArgumentParser(
        description="Distributed inference with edge-server TCP communication",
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
        "--input",
        type=str,
        default="Hello, how are you today?",
        help="Input text for generation",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=50,
        help="Maximum number of tokens to generate",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=None,
        help="Edge server host (default: from config)",
    )
    parser.add_argument(
        "--base-port",
        type=int,
        default=None,
        help="Base port for edge servers (default: from config)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device for backbone inference",
    )
    parser.add_argument(
        "--output-stats",
        type=str,
        default=None,
        help="Path to save communication statistics (JSON)",
    )

    args = parser.parse_args()

    # Load config
    print(f"Loading config from {args.config}")
    config = load_config(args.config)

    # Get distributed settings
    dist_config = config.collaborative.distributed
    host = args.host or dist_config.host or "localhost"
    base_port = args.base_port or dist_config.base_port or 50000

    print(f"Connecting to edge servers at {host}:{base_port}+")

    # Check device
    device = args.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = "cpu"

    # Load tokenizer
    print(f"Loading {config.model.name} tokenizer...")
    from transformers import AutoTokenizer

    hf_model_id = HF_MODEL_MAPPING[config.model.name]
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id, local_files_only=True)

    # Load model (backbone only, no connectors needed here)
    print(f"Loading {config.model.name} backbone model...")
    model_class, model_config = get_model_class(config.model.name)
    model = model_class(model_config)

    # Load pretrained weights from safetensors (avoids transformers version issues)
    print("Loading pretrained weights...")
    model = load_weights_from_safetensors(model, config.model.name)

    model = model.to(device)
    model.eval()

    # Get skip mappings
    skip_distance = config.connectors.skip_distance
    skip_mappings = get_skip_mappings(config.model.name, skip_distance)

    # Build skip_targets dict (layer_idx -> list of source layers)
    skip_targets = {}
    for source, target, _ in skip_mappings:
        if target not in skip_targets:
            skip_targets[target] = []
        skip_targets[target].append(source)

    print(f"Skip distance: {skip_distance}")
    print(f"Number of connectors: {len(skip_mappings)}")

    # Create distributed layer splitter
    splitter_config = DistributedLayerSplitConfig(
        host=host,
        base_port=base_port,
        added_latency_ms=dist_config.added_latency_ms,
        timeout=dist_config.timeout,
        tcp_nodelay=dist_config.tcp_nodelay,
    )
    splitter = DistributedLayerSplitter(splitter_config)
    splitter.setup_connectors(skip_mappings)

    # Create communication tracker
    comm_tracker = CommunicationTracker()

    # Run inference
    print("\n" + "=" * 60)
    output, inference_time = run_inference_with_tcp(
        model=model,
        tokenizer=tokenizer,
        input_text=args.input,
        splitter=splitter,
        comm_tracker=comm_tracker,
        skip_targets=skip_targets,
        max_tokens=args.max_tokens,
        device=device,
    )

    print("=" * 60)
    print(f"\nOutput: {output}")
    print(f"\nTotal inference time: {inference_time:.2f}s")

    # Print communication statistics
    stats = splitter.get_all_stats()
    print("\n" + "=" * 60)
    print("Communication Statistics:")
    print("=" * 60)
    print(f"Total network time: {stats['total_network_time_ms']:.2f}ms")
    print(f"Total compute time: {stats['total_compute_time_ms']:.2f}ms")
    print(f"Total transfers: {stats['total_transfers']}")
    print(f"Network overhead ratio: {stats['network_overhead_ratio']:.2%}")

    wandb_metrics = comm_tracker.get_wandb_metrics()
    print(f"\nLatency p50: {wandb_metrics['collab/latency_p50_ms']:.2f}ms")
    print(f"Latency p95: {wandb_metrics['collab/latency_p95_ms']:.2f}ms")
    print(f"Latency p99: {wandb_metrics['collab/latency_p99_ms']:.2f}ms")

    # Save stats if requested
    if args.output_stats:
        full_report = {
            "config": {
                "model": config.model.name,
                "skip_distance": skip_distance,
                "num_connectors": len(skip_mappings),
                "host": host,
                "base_port": base_port,
            },
            "inference": {
                "input": args.input,
                "output": output,
                "max_tokens": args.max_tokens,
                "total_time_s": inference_time,
            },
            "communication": stats,
            "wandb_metrics": wandb_metrics,
        }
        with open(args.output_stats, "w") as f:
            json.dump(full_report, f, indent=2)
        print(f"\nStatistics saved to {args.output_stats}")


if __name__ == "__main__":
    main()
