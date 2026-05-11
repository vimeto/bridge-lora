"""Dataset loading utilities for training."""

import torch
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Dict, List
from transformers import AutoTokenizer
from datasets import load_dataset


class TextDataset(Dataset):
    """
    Simple text dataset for causal language modeling.

    Tokenizes text and creates sequences of fixed length for training.
    """

    def __init__(
        self,
        texts: List[str],
        tokenizer,
        max_length: int = 512,
        truncation: bool = True,
    ):
        """
        Initialize text dataset.

        Args:
            texts: List of text strings
            tokenizer: HuggingFace tokenizer
            max_length: Maximum sequence length
            truncation: Whether to truncate long sequences
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.truncation = truncation

        # Tokenize all texts
        self.encodings = self.tokenizer(
            texts,
            max_length=max_length,
            truncation=truncation,
            padding="max_length",
            return_tensors="pt",
        )

    def __len__(self):
        return len(self.encodings["input_ids"])

    def __getitem__(self, idx):
        return {
            "input_ids": self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
        }


def load_wikitext_dataset(
    tokenizer,
    split: str = "train",
    max_samples: Optional[int] = None,
    max_length: int = 512,
) -> TextDataset:
    """
    Load WikiText-2 dataset for language modeling.

    Args:
        tokenizer: HuggingFace tokenizer
        split: Dataset split ('train', 'validation', 'test')
        max_samples: Maximum number of samples to load (for quick testing)
        max_length: Maximum sequence length

    Returns:
        TextDataset instance
    """
    # Load dataset from HuggingFace
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split=split)

    # Extract texts
    texts = dataset["text"]

    # Filter out empty lines
    texts = [text.strip() for text in texts if len(text.strip()) > 0]

    # Limit samples if requested
    if max_samples is not None:
        texts = texts[:max_samples]

    return TextDataset(texts, tokenizer, max_length=max_length)


def load_c4_dataset(
    tokenizer,
    split: str = "train",
    max_samples: Optional[int] = None,
    max_length: int = 512,
) -> TextDataset:
    """
    Load C4 dataset for language modeling.

    Args:
        tokenizer: HuggingFace tokenizer
        split: Dataset split ('train', 'validation')
        max_samples: Maximum number of samples to load
        max_length: Maximum sequence length

    Returns:
        TextDataset instance
    """
    # Load C4 validation split from local snapshot if available (offline mode)
    # or download it if needed (online mode)
    try:
        from huggingface_hub import snapshot_download
        import glob

        # Find/Download only validation files
        # In offline mode, this will just return the path if already cached
        data_dir = snapshot_download(
            repo_id="allenai/c4",
            repo_type="dataset",
            allow_patterns=["en/c4-validation.*.json.gz"],
        )

        # Find the files
        data_files = glob.glob(f"{data_dir}/en/c4-validation.*.json.gz")
        if not data_files:
            raise FileNotFoundError("No C4 validation files found in cache")

        print(f"Loading C4 validation from {len(data_files)} local files...")
        dataset = load_dataset("json", data_files={"validation": data_files}, split="validation")

    except Exception as e:
        print(f"Warning: Failed to load C4 from snapshot ({e}). Falling back to standard load...")
        dataset = load_dataset("allenai/c4", "en", split=split, streaming=False)

    # Collect texts
    texts = []
    for i, item in enumerate(dataset):
        if max_samples is not None and i >= max_samples:
            break
        texts.append(item["text"])

    return TextDataset(texts, tokenizer, max_length=max_length)


def create_dataloader(
    dataset: Dataset,
    batch_size: int = 4,
    shuffle: bool = True,
    num_workers: int = 0,
    sampler = None,
) -> DataLoader:
    """
    Create DataLoader from dataset.

    Args:
        dataset: PyTorch dataset
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of data loading workers
        sampler: Optional sampler for distributed training

    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        sampler=sampler,
    )
