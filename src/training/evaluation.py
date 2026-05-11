"""Evaluation utilities for skip-layer connector training."""

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
from typing import Dict, Optional, TYPE_CHECKING

from .utils import is_main_process, load_dataset_distributed

if TYPE_CHECKING:
    from src.config import ExperimentConfig


@torch.no_grad()
def evaluate(
    model,
    data_loader: DataLoader,
    device: torch.device,
    is_sft: bool,
    max_batches: Optional[int] = None,
) -> float:
    """Run evaluation and return average loss.

    Note: Network delays are always disabled during evaluation for speed.

    Args:
        model: Model to evaluate (may be wrapped in DDP)
        data_loader: DataLoader for evaluation data
        device: Device to run evaluation on
        is_sft: Whether this is SFT data (uses labels from batch) or LM (clones input_ids)
        max_batches: Maximum number of batches to evaluate (None for all)

    Returns:
        Average loss across all batches and processes
    """
    model.eval()

    # Disable network delays during evaluation for speed
    # Get the underlying model (unwrap DDP if needed)
    base_model = model.module if hasattr(model, "module") else model
    if hasattr(base_model, "model") and hasattr(base_model.model, "set_simulate_delays"):
        base_model.model.set_simulate_delays(False)

    total_loss = torch.tensor(0.0, device=device)
    total_batches = torch.tensor(0, device=device)

    for batch_idx, batch in enumerate(data_loader):
        if max_batches is not None and batch_idx >= max_batches:
            break
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = (
            batch["labels"].to(device)
            if is_sft and "labels" in batch
            else input_ids.clone()
        )

        # Mask padding tokens in labels (set to -100 so they're ignored by CrossEntropyLoss)
        if not is_sft:
            labels = labels.masked_fill(attention_mask == 0, -100)

        loss, _ = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=labels,
            use_skip_connections=True,
        )
        total_loss += loss
        total_batches += 1

    # Aggregate across processes
    if dist.is_initialized():
        dist.all_reduce(total_loss, op=dist.ReduceOp.SUM)
        dist.all_reduce(total_batches, op=dist.ReduceOp.SUM)

    model.train()
    return (total_loss / max(total_batches, 1)).item()


@torch.no_grad()
def evaluate_reference(
    model,
    tokenizer,
    config: "ExperimentConfig",
    device: torch.device,
) -> Dict[str, float]:
    """Evaluate on reference datasets to monitor catastrophic forgetting.

    Args:
        model: Model to evaluate
        tokenizer: Tokenizer for the model
        config: Experiment configuration
        device: Device to run evaluation on

    Returns:
        Dictionary of dataset_name -> loss mappings
    """
    # Import here to avoid circular imports
    from src.data.sft_loaders import load_aya_sft_dataset, SFTDataCollator
    from src.data.loaders import load_wikitext_dataset, load_c4_dataset, create_dataloader

    results = {}
    ref_cfg = config.reference_eval

    if is_main_process():
        print("[Reference Eval] Starting evaluation...", flush=True)

    for dataset_name in ref_cfg.datasets:
        if is_main_process():
            print(f"[Reference Eval] Evaluating on {dataset_name}...", flush=True)

        if dataset_name == "wikitext":
            ref_ds = load_dataset_distributed(
                lambda: load_wikitext_dataset(
                    tokenizer,
                    split="validation",
                    max_samples=ref_cfg.max_samples,
                    max_length=ref_cfg.max_length,
                )
            )
            sampler = (
                DistributedSampler(ref_ds, shuffle=False)
                if dist.is_initialized()
                else None
            )
            ref_loader = create_dataloader(
                ref_ds, batch_size=ref_cfg.batch_size, shuffle=False, sampler=sampler
            )
            results["wikitext2_val_loss"] = evaluate(
                model, ref_loader, device, is_sft=False
            )

        elif dataset_name == "c4":
            ref_ds = load_dataset_distributed(
                lambda: load_c4_dataset(
                    tokenizer,
                    split="validation",
                    max_samples=ref_cfg.max_samples,
                    max_length=ref_cfg.max_length,
                )
            )
            sampler = (
                DistributedSampler(ref_ds, shuffle=False)
                if dist.is_initialized()
                else None
            )
            ref_loader = create_dataloader(
                ref_ds, batch_size=ref_cfg.batch_size, shuffle=False, sampler=sampler
            )
            results["c4_val_loss"] = evaluate(model, ref_loader, device, is_sft=False)

        elif dataset_name == "aya-test":
            ref_ds = load_dataset_distributed(
                lambda: load_aya_sft_dataset(
                    tokenizer,
                    max_length=ref_cfg.max_length,
                    split="test",
                    streaming=False,
                )
            )
            sampler = (
                DistributedSampler(ref_ds, shuffle=False)
                if dist.is_initialized()
                else None
            )
            ref_loader = DataLoader(
                ref_ds,
                batch_size=ref_cfg.batch_size,
                shuffle=False,
                collate_fn=SFTDataCollator(tokenizer),
                num_workers=0,
                sampler=sampler,
            )
            results["aya_test_loss"] = evaluate(model, ref_loader, device, is_sft=True)

        else:
            if is_main_process():
                print(f"Warning: unknown reference dataset '{dataset_name}', skipping.")

    return results
