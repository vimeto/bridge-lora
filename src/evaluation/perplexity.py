"""Perplexity computation utilities for language model evaluation."""

import math
from typing import Optional, Dict, Any, Union
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm


def compute_perplexity(
    model: nn.Module,
    dataloader: DataLoader,
    device: torch.device,
    use_skip_connections: bool = True,
    max_batches: Optional[int] = None,
    verbose: bool = False,
) -> Dict[str, float]:
    """
    Compute perplexity on a dataset using standard batched evaluation.

    Args:
        model: The model to evaluate (should have forward method returning loss)
        dataloader: DataLoader with input_ids and attention_mask
        device: Device to run evaluation on
        use_skip_connections: Whether to use skip connections (for skip models)
        max_batches: Maximum number of batches to evaluate (None = all)
        verbose: Whether to show progress bar

    Returns:
        Dictionary with:
        - perplexity: The perplexity score
        - loss: The average cross-entropy loss
        - num_tokens: Total number of tokens evaluated
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    iterator = tqdm(dataloader, desc="Computing perplexity") if verbose else dataloader

    with torch.no_grad():
        for batch_idx, batch in enumerate(iterator):
            if max_batches is not None and batch_idx >= max_batches:
                break

            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)

            # Create labels (shifted internally by the model)
            labels = input_ids.clone()
            # Mask padding tokens
            labels = labels.masked_fill(attention_mask == 0, -100)

            # Forward pass
            if hasattr(model, "forward") and "use_skip_connections" in model.forward.__code__.co_varnames:
                result = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_skip_connections=use_skip_connections,
                )
            else:
                result = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                )

            # Extract loss
            if isinstance(result, tuple):
                loss = result[0]
            elif hasattr(result, "loss"):
                loss = result.loss
            else:
                loss = result

            # Count tokens (non-padding, non-ignored)
            num_tokens = (labels != -100).sum().item()
            # For language modeling, we predict tokens 1:seq_len given 0:seq_len-1
            # So actual predicted tokens = num_valid_tokens - 1 per sequence
            batch_size = input_ids.size(0)
            num_tokens = max(num_tokens - batch_size, 1)  # Subtract first token of each seq

            total_loss += loss.item() * num_tokens
            total_tokens += num_tokens

    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = math.exp(avg_loss)

    return {
        "perplexity": perplexity,
        "loss": avg_loss,
        "num_tokens": total_tokens,
    }


def compute_perplexity_sliding_window(
    model: nn.Module,
    input_ids: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    device: torch.device,
    stride: int = 512,
    max_length: int = 1024,
    use_skip_connections: bool = True,
    verbose: bool = False,
) -> Dict[str, float]:
    """
    Compute perplexity using sliding window approach for long documents.

    This method is more accurate for long sequences as it avoids the
    edge effects of breaking documents into fixed-length chunks.

    Args:
        model: The model to evaluate
        input_ids: Token IDs of shape (1, seq_len) or (seq_len,)
        attention_mask: Attention mask (optional, defaults to all 1s)
        device: Device to run evaluation on
        stride: Number of tokens to slide the window
        max_length: Maximum context window size
        use_skip_connections: Whether to use skip connections
        verbose: Whether to show progress

    Returns:
        Dictionary with perplexity, loss, and num_tokens
    """
    model.eval()

    # Ensure 2D input
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)

    if attention_mask is None:
        attention_mask = torch.ones_like(input_ids)
    elif attention_mask.dim() == 1:
        attention_mask = attention_mask.unsqueeze(0)

    seq_len = input_ids.size(1)
    total_loss = 0.0
    total_tokens = 0
    prev_end_pos = 0

    # Use sliding window
    num_windows = max(1, (seq_len - max_length) // stride + 1)
    iterator = range(0, seq_len - 1, stride)

    if verbose:
        iterator = tqdm(list(iterator), desc="Sliding window perplexity")

    with torch.no_grad():
        for begin_pos in iterator:
            end_pos = min(begin_pos + max_length, seq_len)

            # Extract window
            window_ids = input_ids[:, begin_pos:end_pos].to(device)
            window_mask = attention_mask[:, begin_pos:end_pos].to(device)

            # Create labels
            labels = window_ids.clone()
            labels = labels.masked_fill(window_mask == 0, -100)

            # Only compute loss for tokens after the previous window
            # (avoid counting tokens multiple times)
            target_start = max(0, prev_end_pos - begin_pos)
            if target_start > 0:
                labels[:, :target_start] = -100

            # Forward pass
            if hasattr(model, "forward") and "use_skip_connections" in model.forward.__code__.co_varnames:
                result = model(
                    input_ids=window_ids,
                    attention_mask=window_mask,
                    labels=labels,
                    use_skip_connections=use_skip_connections,
                )
            else:
                result = model(
                    input_ids=window_ids,
                    attention_mask=window_mask,
                    labels=labels,
                )

            # Extract loss and logits
            if isinstance(result, tuple):
                loss = result[0]
                logits = result[1] if len(result) > 1 else None
            elif hasattr(result, "loss"):
                loss = result.loss
                logits = result.logits if hasattr(result, "logits") else None
            else:
                loss = result
                logits = None

            # Count tokens evaluated in this window
            num_tokens = (labels != -100).sum().item()
            # Subtract 1 for the shift (we predict token i+1 from token i)
            num_tokens = max(num_tokens - 1, 0)

            if num_tokens > 0:
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens

            prev_end_pos = end_pos

            # Stop if we've covered the whole sequence
            if end_pos >= seq_len:
                break

    avg_loss = total_loss / max(total_tokens, 1)
    perplexity = math.exp(avg_loss)

    return {
        "perplexity": perplexity,
        "loss": avg_loss,
        "num_tokens": total_tokens,
    }


def evaluate_perplexity_on_dataset(
    model: nn.Module,
    tokenizer,
    dataset_name: str,
    device: torch.device,
    max_samples: Optional[int] = None,
    max_length: int = 512,
    batch_size: int = 4,
    use_skip_connections: bool = True,
    split: str = "validation",
    verbose: bool = True,
) -> Dict[str, float]:
    """
    Evaluate perplexity on a standard dataset.

    Args:
        model: The model to evaluate
        tokenizer: Tokenizer for the model
        dataset_name: Name of dataset ("wikitext", "wikitext-103", "c4")
        device: Device to run evaluation on
        max_samples: Maximum number of samples to evaluate
        max_length: Maximum sequence length
        batch_size: Batch size for evaluation
        use_skip_connections: Whether to use skip connections
        split: Dataset split ("validation", "test")
        verbose: Whether to show progress

    Returns:
        Dictionary with perplexity metrics
    """
    from ..data.loaders import load_wikitext_dataset, load_c4_dataset, create_dataloader

    # Load dataset
    if dataset_name in ["wikitext", "wikitext-2"]:
        dataset = load_wikitext_dataset(
            tokenizer,
            split=split,
            max_samples=max_samples,
            max_length=max_length,
        )
    elif dataset_name == "wikitext-103":
        dataset = load_wikitext_dataset(
            tokenizer,
            split=split,
            max_samples=max_samples,
            max_length=max_length,
            dataset_name="wikitext-103-v1",
        )
    elif dataset_name == "c4":
        dataset = load_c4_dataset(
            tokenizer,
            split=split,
            max_samples=max_samples,
            max_length=max_length,
        )
    else:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    # Create dataloader
    dataloader = create_dataloader(dataset, batch_size=batch_size, shuffle=False)

    # Compute perplexity
    results = compute_perplexity(
        model=model,
        dataloader=dataloader,
        device=device,
        use_skip_connections=use_skip_connections,
        verbose=verbose,
    )

    results["dataset"] = dataset_name
    results["split"] = split
    results["num_samples"] = len(dataset)

    return results
