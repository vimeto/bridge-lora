"""Training script for LoRA skip connectors."""

import argparse
import os
import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from transformers import AutoTokenizer
from pathlib import Path
import time

from src.models.config import Qwen3Config, LlamaConfig
from src.models.skip_qwen3 import SkipQwen3ForCausalLM
from src.models.skip_llama import SkipLlamaForCausalLM
from src.connectors import LoRAConfig
from src.data import load_wikitext_dataset, create_dataloader
from src.data.sft_loaders import load_aya_sft_dataset, SFTDataCollator
from src.utils.device import get_device, get_device_name
from src.utils.hf_cache import configure_hf_cache


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train LoRA skip connectors")

    # Model arguments
    parser.add_argument(
        "--model",
        type=str,
        choices=["qwen3", "llama"],
        default="qwen3",
        help="Model to train (qwen3 or llama)",
    )
    parser.add_argument(
        "--rank",
        type=int,
        default=2,
        help="LoRA rank (default: 2)",
    )
    parser.add_argument(
        "--alpha",
        type=float,
        default=4.0,
        help="LoRA alpha scaling (default: 4.0)",
    )
    parser.add_argument(
        "--skip-distance",
        type=int,
        default=2,
        help="Skip distance in layers (default: 2)",
    )

    # Training arguments
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size (default: 2)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=1e-4,
        help="Learning rate (default: 1e-4)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of epochs (default: 1)",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Maximum number of training steps (overrides epochs if set)",
    )
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=100,
        help="Number of warmup steps (default: 100)",
    )
    parser.add_argument(
        "--gradient-clip",
        type=float,
        default=1.0,
        help="Gradient clipping value (default: 1.0)",
    )

    # Data arguments
    parser.add_argument(
        "--dataset",
        type=str,
        choices=["wikitext", "aya-sft"],
        default="wikitext",
        help="Dataset to use (wikitext or aya-sft)",
    )
    parser.add_argument(
        "--languages",
        type=str,
        nargs="+",
        default=["Finnish", "Swedish", "English", "Spanish"],
        help="Languages to use for Aya SFT dataset (default: Finnish, Swedish, English, Spanish)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Maximum number of training samples (default: None = all available)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length (default: 512 for SFT)",
    )
    parser.add_argument(
        "--streaming",
        action="store_true",
        help="Use streaming mode for datasets (more memory efficient)",
    )

    # Logging and checkpointing
    parser.add_argument(
        "--log-interval",
        type=int,
        default=10,
        help="Log every N steps (default: 10)",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default="./model_checkpoints",
        help="Directory to save checkpoints",
    )
    parser.add_argument(
        "--save-interval",
        type=int,
        default=None,
        help="Save checkpoint every N steps (default: None, only save final)",
    )

    # Device
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (auto, cuda, mps, cpu)",
    )

    return parser.parse_args()


def setup_model(args, device):
    """Initialize model with LoRA skip connectors."""
    # LoRA configuration
    lora_config = LoRAConfig(
        rank=args.rank,
        alpha=args.alpha,
        skip_distance=args.skip_distance,
    )

    # Create model
    if args.model == "qwen3":
        config = Qwen3Config()
        model = SkipQwen3ForCausalLM(config, lora_config)
        tokenizer_name = "Qwen/Qwen2.5-0.5B"  # Use smaller Qwen tokenizer
    else:  # llama
        config = LlamaConfig()
        model = SkipLlamaForCausalLM(config, lora_config)
        tokenizer_name = "meta-llama/Llama-3.2-1B"  # Use smaller Llama tokenizer

    model = model.to(device)

    # Print parameter info
    param_info = model.get_trainable_parameters()
    print(f"\nModel: {args.model}")
    print(f"Total parameters: {param_info['total']:,}")
    print(f"Trainable parameters: {param_info['trainable']:,} ({param_info['trainable_pct']:.4f}%)")
    print(f"Frozen parameters: {param_info['frozen']:,}")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer


def train_step(model, batch, device, is_sft=False):
    """Perform single training step."""
    input_ids = batch["input_ids"].to(device)
    attention_mask = batch["attention_mask"].to(device)

    # For SFT, labels are already in the batch; for regular LM, clone input_ids
    if is_sft and "labels" in batch:
        labels = batch["labels"].to(device)
    else:
        labels = input_ids.clone()

    # Forward pass
    loss, logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        use_skip_connections=True,
    )

    return loss


def train(args):
    """Main training loop."""
    cache_root = configure_hf_cache(os.environ.get("HF_SCRATCH_DIR"))
    print(f"✓ Using HuggingFace cache: {cache_root}")
    print(f"  - HF_DATASETS_CACHE: {os.environ['HF_DATASETS_CACHE']}")
    print(f"  - HUGGINGFACE_HUB_CACHE: {os.environ['HUGGINGFACE_HUB_CACHE']}")
    print(f"  - TRANSFORMERS_CACHE: {os.environ['TRANSFORMERS_CACHE']}")
    print(f"  - WANDB_DIR: {os.environ['WANDB_DIR']}")

    # Setup device
    if args.device == "auto":
        device = get_device()
    else:
        device = torch.device(args.device)

    print(f"Using device: {get_device_name()}")

    # Setup model and tokenizer
    model, tokenizer = setup_model(args, device)

    # Load dataset based on type
    is_sft = args.dataset == "aya-sft"

    if is_sft:
        print(f"\nLoading Aya SFT dataset...")
        print(f"Languages: {args.languages}")
        print(f"Max samples: {args.max_samples if args.max_samples else 'all'}")
        print(f"Max length: {args.max_length}")
        print(f"Streaming: {args.streaming}")

        train_dataset = load_aya_sft_dataset(
            tokenizer,
            languages=args.languages,
            max_samples=args.max_samples,
            max_length=args.max_length,
            split="train",
            streaming=args.streaming,
        )

        # For streaming datasets, we can't get the length
        if not args.streaming:
            print(f"Loaded {len(train_dataset)} training samples")

        # Use SFT collator for proper batching
        from torch.utils.data import DataLoader
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=not args.streaming,  # Can't shuffle streaming datasets
            collate_fn=SFTDataCollator(tokenizer),
            num_workers=0,
        )
    else:
        print(f"\nLoading WikiText-2 dataset (max {args.max_samples} samples)...")
        train_dataset = load_wikitext_dataset(
            tokenizer,
            split="train",
            max_samples=args.max_samples,
            max_length=args.max_length,
        )
        print(f"Loaded {len(train_dataset)} training samples")

        # Create dataloader
        train_loader = create_dataloader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
        )

    # Setup optimizer (only LoRA parameters)
    optimizer = AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate,
    )

    # Setup scheduler
    # For streaming datasets or when max_steps is set, use max_steps for scheduler
    if args.max_steps:
        total_steps = args.max_steps
    elif args.streaming:
        # For streaming, estimate total steps or use a large number
        total_steps = args.max_steps if args.max_steps else 10000
    else:
        total_steps = len(train_loader) * args.epochs

    scheduler = CosineAnnealingLR(optimizer, T_max=total_steps)

    # Training loop
    print(f"\nStarting training for {args.epochs} epoch(s)")
    if args.max_steps:
        print(f"Max steps: {args.max_steps}")
    else:
        print(f"Estimated total steps: {total_steps}")
    print(f"Batch size: {args.batch_size}, Learning rate: {args.learning_rate}")
    print(f"LoRA config: rank={args.rank}, alpha={args.alpha}, skip_distance={args.skip_distance}")
    print(f"Dataset: {args.dataset}\n")

    model.train()
    global_step = 0
    start_time = time.time()

    for epoch in range(args.epochs):
        epoch_loss = 0.0
        num_batches = 0

        for batch_idx, batch in enumerate(train_loader):
            # Forward pass
            loss = train_step(model, batch, device, is_sft=is_sft)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            if args.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for p in model.parameters() if p.requires_grad],
                    args.gradient_clip,
                )

            # Optimizer step
            optimizer.step()
            scheduler.step()

            # Logging
            epoch_loss += loss.item()
            num_batches += 1
            global_step += 1

            if global_step % args.log_interval == 0:
                avg_loss = epoch_loss / num_batches
                elapsed = time.time() - start_time
                steps_per_sec = global_step / elapsed

                # Format step info
                if args.max_steps:
                    step_info = f"Step {global_step}/{args.max_steps}"
                else:
                    step_info = f"Step {global_step}/{total_steps}"

                print(
                    f"Epoch {epoch+1}/{args.epochs} | "
                    f"{step_info} | "
                    f"Loss: {loss.item():.4f} | "
                    f"Avg Loss: {avg_loss:.4f} | "
                    f"LR: {scheduler.get_last_lr()[0]:.2e} | "
                    f"{steps_per_sec:.2f} steps/s"
                )

            # Save checkpoint
            if args.save_interval and global_step % args.save_interval == 0:
                save_checkpoint(model, args, global_step)

            # Stop if max_steps reached
            if args.max_steps and global_step >= args.max_steps:
                break

        if args.max_steps and global_step >= args.max_steps:
            break

        print(f"\nEpoch {epoch+1} finished. Average loss: {epoch_loss / num_batches:.4f}\n")

    # Save final checkpoint
    save_checkpoint(model, args, global_step, final=True)

    total_time = time.time() - start_time
    print(f"\nTraining completed in {total_time:.2f}s ({total_time/60:.2f}m)")
    print(f"Final loss: {loss.item():.4f}")


def save_checkpoint(model, args, step, final=False):
    """Save model checkpoint."""
    save_dir = Path(args.save_dir)

    # If HF_SCRATCH_DIR is set and save_dir is relative, prepend it
    scratch_dir = os.environ.get("HF_SCRATCH_DIR")
    if scratch_dir and not save_dir.is_absolute():
        save_dir = Path(scratch_dir) / save_dir

    save_dir.mkdir(parents=True, exist_ok=True)

    if final:
        checkpoint_path = save_dir / f"{args.model}_lora_final.pt"
    else:
        checkpoint_path = save_dir / f"{args.model}_lora_step{step}.pt"

    # Save only LoRA parameters
    lora_state_dict = {
        name: param for name, param in model.named_parameters()
        if param.requires_grad
    }

    torch.save({
        "step": step,
        "lora_state_dict": lora_state_dict,
        "args": vars(args),
    }, checkpoint_path)

    print(f"Saved checkpoint to {checkpoint_path}")


if __name__ == "__main__":
    args = parse_args()
    train(args)
