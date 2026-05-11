#!/usr/bin/env python3
"""Distributed training script for real TCP-based collaborative training.

This script runs the server process (backbone) that communicates with the
edge training server via TCP for connector forward/backward passes.

Unlike train.py which uses simulated latency (time.sleep), this script
uses real TCP communication with edge_training_server.py for actual
distributed training experiments.

Usage:
    # Terminal 1: Start edge training server
    python scripts/edge_training_server.py --config configs/experiments/aya_lora_rank4.yaml

    # Terminal 2: Run distributed training
    python scripts/distributed_train.py --config configs/experiments/aya_lora_rank4.yaml

    # With custom settings
    python scripts/distributed_train.py \\
        --config configs/experiments/aya_lora_rank4.yaml \\
        --host localhost \\
        --base-port 50000 \\
        --max-steps 1000

Architecture:
    Server Process (this script):
    - Loads frozen backbone model
    - Connects to edge training server via TCP
    - Runs forward pass (sending activations to edge, receiving skip outputs)
    - Computes loss and runs backward pass (gradients flow through TCP)
    - Signals edge to run optimizer step

    Edge Process (edge_training_server.py):
    - Loads trainable connectors
    - Handles forward/backward pass requests
    - Accumulates gradients and runs optimizer
"""

import argparse
import glob
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.utils.hf_cache import configure_hf_cache

# Optional WandB import - check that it's actually functional
WANDB_AVAILABLE = False
try:
    import wandb
    # Verify wandb is actually functional (not a stub or broken install)
    if hasattr(wandb, 'init') and callable(wandb.init):
        WANDB_AVAILABLE = True
    else:
        print("Warning: wandb module found but not functional (missing init). Disabling wandb.")
except ImportError:
    print("Warning: wandb not available. Install with: pip install wandb")

# Configure cache BEFORE importing transformers
if os.environ.get("HF_SCRATCH_DIR"):
    configure_hf_cache(os.environ.get("HF_SCRATCH_DIR"))

from transformers import AutoTokenizer

from src.config.parser import load_config
from src.config.schema import ExperimentConfig
from src.models.config import Qwen3Config, LlamaConfig
from src.models.distributed_collaborative import (
    DistributedCollaborativeQwen3ForCausalLM,
    DistributedCollaborativeLlamaForCausalLM,
    AsyncDistributedCollaborativeQwen3ForCausalLM,
)
from src.data.sft_loaders import load_aya_sft_train_val, SFTDataCollator


# HuggingFace model ID mapping
HF_MODEL_MAPPING = {
    "qwen3": "Qwen/Qwen3-4B",
    "llama": "meta-llama/Llama-3.2-3B",
}


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="Distributed training with real TCP communication",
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
        "--host",
        type=str,
        default=None,
        help="Edge server host (default: from config or localhost)",
    )
    parser.add_argument(
        "--base-port",
        type=int,
        default=None,
        help="Base port for edge servers (default: from config or 50000)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda:0",
        help="Device for backbone inference (default: cuda:0)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum training steps (default: from config)",
    )
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Log every N steps (default: 10)",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=500,
        help="Save checkpoint every N steps (default: 500)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="distributed_results",
        help="Output directory for checkpoints and logs",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Disable WandB logging even if available",
    )

    return parser.parse_args()


def setup_wandb(config, disabled: bool = False):
    """Initialize WandB logging."""
    if not WANDB_AVAILABLE or disabled:
        return None

    # Check if wandb is enabled in config
    if not config.logging.use_wandb:
        return None

    try:
        # Get distributed config settings
        dist_config = config.collaborative.distributed

        # Calculate effective batch size and grad accum
        batch_size = config.training.batch_size
        effective_batch_size = config.training.effective_batch_size
        grad_accum_steps = max(1, effective_batch_size // batch_size)

        # Get topk settings if available
        topk_enabled = False
        topk_ratio = None
        if hasattr(dist_config, 'topk') and dist_config.topk:
            topk_enabled = dist_config.topk.enabled
            topk_ratio = dist_config.topk.k if topk_enabled else None

        wandb_config = {
            # Model info
            "model": config.model.name,
            "training_mode": "distributed_collaborative",
            # Connector info
            "connector_type": config.connectors.type,
            "skip_distance": config.connectors.skip_distance,
            # Training settings
            "learning_rate": config.training.learning_rate,
            "batch_size": config.training.batch_size,
            "effective_batch_size": effective_batch_size,
            "grad_accumulation_steps": grad_accum_steps,
            "max_steps": config.training.max_steps,
            "epochs": config.training.epochs,
            # Dataset
            "dataset": config.data.dataset,
            # Distributed settings
            "async_mode": dist_config.async_mode,
            "edge_mode": dist_config.edge_mode,
            "simulated_latency_ms": dist_config.added_latency_ms,
            # Top-K compression
            "topk_enabled": topk_enabled,
            "topk_ratio": topk_ratio,
            # Quantization
            "quantization_enabled": dist_config.quantization.enabled if dist_config.quantization else False,
        }

        wandb.init(
            project=config.logging.wandb_project,
            name=config.logging.experiment_name + "_distributed",
            config=wandb_config,
            tags=[config.connectors.type, config.model.name, "distributed"],
        )
        return wandb
    except Exception as e:
        print(f"Warning: Failed to initialize wandb: {e}. Continuing without wandb.")
        return None


def compute_perplexity(loss: float) -> float:
    """Compute perplexity from loss."""
    return math.exp(min(loss, 100))  # Cap to avoid overflow


def get_model_class(model_name: str, async_mode: bool = False):
    """Get distributed model class and config for a model name."""
    if model_name == "qwen3":
        if async_mode:
            return AsyncDistributedCollaborativeQwen3ForCausalLM, Qwen3Config()
        return DistributedCollaborativeQwen3ForCausalLM, Qwen3Config()
    elif model_name == "llama":
        if async_mode:
            raise NotImplementedError("Async mode not yet implemented for Llama")
        return DistributedCollaborativeLlamaForCausalLM, LlamaConfig()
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

    # Return (source, target) tuples
    return [(s, s + skip_distance) for s in source_layers]


def load_pretrained_weights(model, model_name: str, target_dtype=None):
    """Load pretrained weights from safetensors files."""
    from safetensors import safe_open
    from huggingface_hub import snapshot_download

    hf_model_id = HF_MODEL_MAPPING.get(model_name)
    if not hf_model_id:
        raise ValueError(f"Unknown model: {model_name}")

    print(f"  Loading pretrained weights from: {hf_model_id}")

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

    # Load tensors from all safetensors files
    our_state_dict = {}
    for sf_file in safetensor_files:
        print(f"    Loading {Path(sf_file).name}...")
        with safe_open(sf_file, framework="pt", device="cpu") as f:
            for key in f.keys():
                # Remove "model." prefix if present
                clean_key = key[6:] if key.startswith("model.") else key
                tensor = f.get_tensor(key)

                if target_dtype is not None and tensor.is_floating_point():
                    tensor = tensor.to(target_dtype)

                our_state_dict[clean_key] = tensor

    # Load into model (into the .model attribute for ForCausalLM)
    target = model.model if hasattr(model, "model") else model
    missing, unexpected = target.load_state_dict(our_state_dict, strict=False)
    if missing:
        print(f"  Warning: Missing keys: {missing[:5]}{'...' if len(missing) > 5 else ''}")
    if unexpected:
        print(f"  Warning: Unexpected keys: {unexpected[:5]}{'...' if len(unexpected) > 5 else ''}")

    print(f"  Loaded {len(our_state_dict)} tensors")
    return model


def train(
    model,
    dataloader: DataLoader,
    config: ExperimentConfig,
    device: torch.device,
    max_steps: int,
    grad_accum_steps: int,
    log_interval: int,
    save_interval: int,
    output_dir: str,
    wb=None,
):
    """Run distributed training loop with gradient accumulation.

    Args:
        model: The distributed model
        dataloader: Training data loader
        config: Experiment configuration
        device: Device to run on
        max_steps: Maximum number of OPTIMIZER steps (not batch steps)
        grad_accum_steps: Number of batches to accumulate before optimizer step
        log_interval: Log every N optimizer steps
        save_interval: Save checkpoint every N optimizer steps
        output_dir: Output directory for checkpoints
        wb: WandB instance or None
    """
    model.eval()  # Backbone is frozen, always in eval mode

    # Training state - track OPTIMIZER steps, not batch steps
    optimizer_step = 0
    micro_step = 0  # Track micro-batches within gradient accumulation
    accum_loss = 0.0  # Loss accumulated over gradient accumulation steps
    total_loss_for_logging = 0.0  # Loss accumulated for logging interval
    optimizer_step_times = []  # Time per optimizer step
    current_opt_step_start = None
    start_time = time.time()

    print(f"\nStarting distributed training...")
    print(f"  Max optimizer steps: {max_steps}")
    print(f"  Batch size: {config.training.batch_size}")
    print(f"  Gradient accumulation steps: {grad_accum_steps}")
    print(f"  Effective batch size: {config.training.batch_size * grad_accum_steps}")
    print(f"  Log interval: {log_interval} optimizer steps")
    print(f"  Save interval: {save_interval} optimizer steps")
    print(f"  WandB logging: {'enabled' if wb else 'disabled'}")

    os.makedirs(output_dir, exist_ok=True)

    for epoch in range(config.training.epochs):
        for batch in dataloader:
            # Start timing at beginning of gradient accumulation
            if micro_step == 0:
                current_opt_step_start = time.perf_counter()

            # Move batch to device
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = batch["labels"].to(device)

            # Forward pass (activations sent to edge via TCP)
            loss, logits = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                use_skip_connections=True,
            )

            # Scale loss for gradient accumulation
            scaled_loss = loss / grad_accum_steps

            # Backward pass (gradients sent to edge via TCP, accumulated there)
            scaled_loss.backward()

            # Track loss
            accum_loss += loss.item()
            micro_step += 1

            # Check if we should run optimizer step
            if micro_step >= grad_accum_steps:
                # Signal edge to run optimizer step (applies accumulated gradients)
                model.send_optimizer_step()

                # Track optimizer step timing
                opt_step_time = time.perf_counter() - current_opt_step_start
                optimizer_step_times.append(opt_step_time)

                # Update counters
                optimizer_step += 1
                avg_loss_this_step = accum_loss / grad_accum_steps
                total_loss_for_logging += avg_loss_this_step

                # Reset accumulation state
                micro_step = 0
                accum_loss = 0.0

                # Logging (based on optimizer steps)
                if optimizer_step % log_interval == 0:
                    avg_loss = total_loss_for_logging / log_interval
                    recent_times = optimizer_step_times[-log_interval:]
                    avg_time = sum(recent_times) / len(recent_times)
                    throughput = 1.0 / avg_time if avg_time > 0 else 0
                    perplexity = compute_perplexity(avg_loss)
                    elapsed = time.time() - start_time
                    steps_per_sec = optimizer_step / max(elapsed, 1e-8)

                    # Get communication metrics
                    comm_metrics = model.comm_tracker.get_wandb_metrics()
                    network_overhead = comm_metrics.get("collab/network_overhead_ratio", 0)

                    print(
                        f"Step {optimizer_step}/{max_steps} | "
                        f"Loss: {avg_loss:.4f} | "
                        f"PPL: {perplexity:.2f} | "
                        f"Time: {avg_time*1000:.1f}ms | "
                        f"Throughput: {throughput:.2f} steps/s | "
                        f"Network overhead: {network_overhead:.1%}"
                    )

                    # Log to wandb
                    if wb:
                        wandb.log(
                            {
                                "train/loss": avg_loss,
                                "train/perplexity": perplexity,
                                "train/step_time_ms": avg_time * 1000,
                                "train/throughput": throughput,
                                "train/steps_per_sec": steps_per_sec,
                                "train/optimizer_step": optimizer_step,
                                **comm_metrics,  # Include all communication metrics
                            },
                            step=optimizer_step,
                        )

                        # Log GPU memory if available
                        if torch.cuda.is_available():
                            mem_allocated = torch.cuda.memory_allocated(device) / 1024**3
                            mem_reserved = torch.cuda.memory_reserved(device) / 1024**3
                            wandb.log(
                                {
                                    "system/gpu_mem_allocated_gb": mem_allocated,
                                    "system/gpu_mem_reserved_gb": mem_reserved,
                                },
                                step=optimizer_step,
                            )

                    total_loss_for_logging = 0.0

                # Save checkpoint (based on optimizer steps)
                if save_interval and optimizer_step % save_interval == 0:
                    ckpt_path = os.path.join(output_dir, f"step_{optimizer_step}.pt")
                    # Note: connector weights are on edge server, signal save there
                    print(f"  Checkpoint at step {optimizer_step} (edge server has weights)")

                # Check max steps (optimizer steps)
                if optimizer_step >= max_steps:
                    print(f"\nReached max optimizer steps ({max_steps})")
                    return optimizer_step

    return optimizer_step


def main():
    args = parse_args()

    # Load config
    print(f"Loading config from {args.config}")
    config = load_config(args.config)

    # Setup WandB
    wb = setup_wandb(config, disabled=args.no_wandb)
    if wb:
        print(f"WandB initialized: project={config.logging.wandb_project}, name={config.logging.experiment_name}_distributed")

    # Get distributed settings
    dist_config = config.collaborative.distributed
    host = args.host or dist_config.host or "localhost"
    base_port = args.base_port or dist_config.base_port or 50000
    added_latency_ms = dist_config.added_latency_ms

    print(f"Connecting to edge servers at {host}:{base_port}+")
    if added_latency_ms > 0:
        print(f"Using simulated latency: {added_latency_ms}ms per message")

    # Check device
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        print("CUDA not available, using CPU")
        device = torch.device("cpu")

    # Load tokenizer
    print(f"\nLoading {config.model.name} tokenizer...")
    hf_model_id = HF_MODEL_MAPPING[config.model.name]
    tokenizer = AutoTokenizer.from_pretrained(hf_model_id, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Get skip mappings
    skip_distance = config.connectors.skip_distance
    skip_mappings = get_skip_mappings(config.model.name, skip_distance)

    print(f"Skip distance: {skip_distance}")
    print(f"Number of connectors: {len(skip_mappings)}")

    # Create distributed model
    async_mode = dist_config.async_mode
    print(f"\nCreating distributed {config.model.name} model (async={async_mode})...")
    model_class, model_config = get_model_class(config.model.name, async_mode=async_mode)
    model = model_class(
        config=model_config,
        skip_mappings=skip_mappings,
        host=host,
        base_port=base_port,
        added_latency_ms=added_latency_ms,
    )

    # Load pretrained weights
    print("Loading pretrained weights...")
    dtype = torch.bfloat16 if config.hardware.precision == "bf16" else None
    model = load_pretrained_weights(model, config.model.name, dtype)

    model = model.to(device)
    if dtype:
        model = model.to(dtype)

    # Connect to edge servers
    print("\nConnecting to edge training servers...")
    model.connect()
    print("Connected successfully!")

    # Load dataset
    print(f"\nLoading {config.data.dataset} dataset...")
    train_dataset, _ = load_aya_sft_train_val(
        tokenizer=tokenizer,
        max_length=config.data.max_length,
        val_split=config.data.val_split,
    )

    collator = SFTDataCollator(tokenizer)
    dataloader = DataLoader(
        train_dataset,
        batch_size=config.training.batch_size,
        shuffle=True,
        collate_fn=collator,
        num_workers=0,  # Avoid multiprocessing issues with TCP
    )

    print(f"Dataset size: {len(train_dataset)}")

    # Calculate gradient accumulation steps
    batch_size = config.training.batch_size
    effective_batch_size = config.training.effective_batch_size
    grad_accum_steps = max(1, effective_batch_size // batch_size)

    # Determine max OPTIMIZER steps (not batch steps)
    # Priority: CLI arg > config.training.max_steps > calculated from epochs
    batches_per_epoch = len(dataloader)
    optimizer_steps_per_epoch = batches_per_epoch // grad_accum_steps

    if args.max_steps:
        max_steps = args.max_steps
    elif config.training.max_steps:
        max_steps = config.training.max_steps
    else:
        max_steps = config.training.epochs * optimizer_steps_per_epoch

    print(f"\nTraining configuration:")
    print(f"  Batches per epoch: {batches_per_epoch}")
    print(f"  Gradient accumulation: {grad_accum_steps}")
    print(f"  Optimizer steps per epoch: {optimizer_steps_per_epoch}")
    print(f"  Max optimizer steps: {max_steps}")

    # Get log/save intervals from config if available
    log_interval = config.logging.log_interval if hasattr(config.logging, 'log_interval') else args.log_interval
    save_interval = config.logging.save_interval if hasattr(config.logging, 'save_interval') else args.save_interval

    try:
        # Run training
        total_steps = train(
            model=model,
            dataloader=dataloader,
            config=config,
            device=device,
            max_steps=max_steps,
            grad_accum_steps=grad_accum_steps,
            log_interval=log_interval,
            save_interval=save_interval,
            output_dir=args.output_dir,
            wb=wb,
        )

        print(f"\nTraining complete! Total steps: {total_steps}")

        # Print final communication stats
        comm_metrics = model.comm_tracker.get_wandb_metrics()
        print("\n" + "=" * 60)
        print("Communication Statistics:")
        print("=" * 60)
        print(f"Total network time: {comm_metrics.get('collab/total_network_time_ms', 0):.2f}ms")
        print(f"Network overhead: {comm_metrics.get('collab/network_overhead_ratio', 0):.1%}")

        # Log final stats to wandb
        if wb:
            wandb.log(
                {
                    "final/total_steps": total_steps,
                    "final/total_network_time_ms": comm_metrics.get('collab/total_network_time_ms', 0),
                    "final/network_overhead_ratio": comm_metrics.get('collab/network_overhead_ratio', 0),
                },
                step=total_steps,
            )

    finally:
        # Disconnect from edge servers
        print("\nDisconnecting from edge servers...")
        model.disconnect()

        # Finish wandb run
        if wb:
            wandb.finish()


if __name__ == "__main__":
    main()
