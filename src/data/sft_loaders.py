"""SFT (Supervised Fine-Tuning) dataset loaders."""

import torch
from torch.utils.data import Dataset, IterableDataset
from typing import Optional, List, Dict, Literal
from datasets import load_dataset
from transformers import PreTrainedTokenizer


# ============================================================================
# Prompt Templates for Instruct Models
# ============================================================================

# Qwen3 Chat Template
# NOTE: Qwen3 is a "thinking" model that can generate <think>...</think> blocks.
# - enable_thinking=True (default): Model generates thinking traces before response
# - enable_thinking=False: Inserts empty <think></think> to skip reasoning
#
# For SFT training:
# - If your dataset has chain-of-thought (like OpenThoughts), include thinking
# - If your dataset has direct answers, disable thinking with empty tags
#
# The template below DISABLES thinking by inserting empty <think></think>
# This aligns behavior with standard instruction-following (like Qwen2.5-Instruct)
# See: https://huggingface.co/blog/qwen-3-chat-template-deep-dive

QWEN3_CHAT_TEMPLATE_NO_THINK = """<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
<think>
</think>
{response}<|im_end|>"""

# Template WITH thinking enabled (for CoT datasets like OpenThoughts)
# The response should contain the full reasoning trace
QWEN3_CHAT_TEMPLATE_WITH_THINK = """<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
{response}<|im_end|>"""

LLAMA3_CHAT_TEMPLATE = """<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{response}<|eot_id|>"""


def format_for_instruct_model(
    instruction: str,
    response: str,
    model_type: Literal["qwen3", "llama"] = "qwen3",
    enable_thinking: bool = False,
) -> str:
    """
    Format instruction-response pair for instruct models.

    Args:
        instruction: The user instruction/question
        response: The assistant response
        model_type: Either "qwen3" or "llama"
        enable_thinking: For Qwen3, whether to enable thinking mode.
            - False (default): Inserts empty <think></think> to disable reasoning
            - True: Allows model to generate thinking traces (response should
                    contain <think>...</think> blocks if using CoT data)

    Returns:
        Formatted string with proper chat template
    """
    if model_type == "qwen3":
        if enable_thinking:
            return QWEN3_CHAT_TEMPLATE_WITH_THINK.format(
                instruction=instruction, response=response
            )
        else:
            return QWEN3_CHAT_TEMPLATE_NO_THINK.format(
                instruction=instruction, response=response
            )
    elif model_type == "llama":
        return LLAMA3_CHAT_TEMPLATE.format(instruction=instruction, response=response)
    else:
        raise ValueError(f"Unknown model type: {model_type}")


class AyaSFTDataset(Dataset):
    """
    Efficient SFT dataset for Aya multilingual instruction data.

    Supports filtering by language and formats data as instruction-response pairs.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        languages: Optional[List[str]] = None,
        max_samples: Optional[int] = None,
        max_length: int = 512,
        split: str = "train",
        preloaded_dataset=None,
    ):
        """
        Initialize Aya SFT dataset.

        Args:
            tokenizer: HuggingFace tokenizer
            languages: List of language codes to include (e.g., ['eng', 'fin', 'swe', 'spa'])
                      If None, includes all languages
            max_samples: Maximum number of samples to load
            max_length: Maximum sequence length (instruction + response)
            split: Dataset split (Aya only has 'train')
        """
        self.tokenizer = tokenizer
        self.max_length = max_length

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if preloaded_dataset is not None:
            dataset = preloaded_dataset
        else:
            print(f"Loading Aya dataset (split: {split})...")
            dataset = load_dataset("CohereLabs/aya_dataset", split=split)

        # Filter by language if specified
        if languages:
            print(f"Filtering for languages: {languages}")
            # Aya uses full language names like "English", "Finnish", etc.
            # Normalize to title case for matching
            lang_names = [lang.title() if isinstance(lang, str) else lang for lang in languages]

            # Filter dataset
            dataset = dataset.filter(
                lambda x: x['language'] in lang_names,
                desc="Filtering by language"
            )
            print(f"Filtered dataset size: {len(dataset)}")

        # Limit samples if requested
        if max_samples is not None and len(dataset) > max_samples:
            dataset = dataset.select(range(max_samples))
            print(f"Limited to {max_samples} samples")

        self.dataset = dataset
        print(f"Final dataset size: {len(self.dataset)}")

    def __len__(self):
        return len(self.dataset)

    def format_instruction(self, inputs: str, targets: str) -> str:
        """
        Format instruction-response pair into a single string.

        Uses a simple format:
        ### Instruction: {inputs}
        ### Response: {targets}
        """
        return f"### Instruction:\n{inputs}\n\n### Response:\n{targets}"

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        """
        Get formatted and tokenized instruction-response pair.

        Returns:
            Dictionary with 'input_ids', 'attention_mask', and 'labels'
        """
        item = self.dataset[idx]

        # Format the instruction-response pair
        text = self.format_instruction(item['inputs'], item['targets'])

        # Tokenize
        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt',
        )

        # Create labels (same as input_ids for causal LM)
        # In SFT, we typically mask the instruction part, but for simplicity
        # we'll train on the full sequence
        labels = encoding['input_ids'].clone()

        # Optionally: mask padding tokens in labels (-100 = ignore in loss)
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': labels.squeeze(0),
        }


class AyaSFTDatasetStreaming(IterableDataset):
    """
    Streaming version of Aya SFT dataset for very large datasets.
    More memory efficient but doesn't support random access.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        languages: Optional[List[str]] = None,
        max_samples: Optional[int] = None,
        max_length: int = 512,
        split: str = "train",
    ):
        """Initialize streaming Aya SFT dataset."""
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.max_samples = max_samples

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        # Load dataset in streaming mode
        print(f"Loading Aya dataset in streaming mode (split: {split})...")
        self.dataset = load_dataset("CohereLabs/aya_dataset", split=split, streaming=True)

        # Filter by language if specified
        if languages:
            print(f"Filtering for languages: {languages}")
            # Aya uses full language names, normalize to title case
            lang_names = [lang.title() if isinstance(lang, str) else lang for lang in languages]

            self.dataset = self.dataset.filter(lambda x: x['language'] in lang_names)
            print(f"Applied language filter for: {lang_names}")

    def format_instruction(self, inputs: str, targets: str) -> str:
        """Format instruction-response pair."""
        return f"### Instruction:\n{inputs}\n\n### Response:\n{targets}"

    def __iter__(self):
        """Iterate over dataset."""
        count = 0
        for item in self.dataset:
            if self.max_samples is not None and count >= self.max_samples:
                break

            # Format the instruction-response pair
            text = self.format_instruction(item['inputs'], item['targets'])

            # Tokenize
            encoding = self.tokenizer(
                text,
                max_length=self.max_length,
                truncation=True,
                padding='max_length',
                return_tensors='pt',
            )

            # Create labels
            labels = encoding['input_ids'].clone()
            labels[labels == self.tokenizer.pad_token_id] = -100

            yield {
                'input_ids': encoding['input_ids'].squeeze(0),
                'attention_mask': encoding['attention_mask'].squeeze(0),
                'labels': labels.squeeze(0),
            }

            count += 1


def load_aya_sft_dataset(
    tokenizer: PreTrainedTokenizer,
    languages: Optional[List[str]] = None,
    max_samples: Optional[int] = None,
    max_length: int = 512,
    split: str = "train",
    streaming: bool = False,
):
    """
    Load Aya SFT dataset with language filtering.

    Args:
        tokenizer: HuggingFace tokenizer
        languages: List of languages to include (e.g., ['Finnish', 'Swedish', 'English', 'Spanish'])
                  Can use full names or 3-letter codes
        max_samples: Maximum number of samples to load
        max_length: Maximum sequence length
        split: Dataset split ('train' for Aya)
        streaming: Use streaming mode (more memory efficient)

    Returns:
        AyaSFTDataset or AyaSFTDatasetStreaming instance

    Example:
        >>> tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
        >>> dataset = load_aya_sft_dataset(
        ...     tokenizer,
        ...     languages=['Finnish', 'Swedish', 'English', 'Spanish'],
        ...     max_samples=20000,
        ...     max_length=512,
        ... )
    """
    if streaming:
        return AyaSFTDatasetStreaming(
            tokenizer,
            languages=languages,
            max_samples=max_samples,
            max_length=max_length,
            split=split,
        )
    else:
        return AyaSFTDataset(
            tokenizer,
            languages=languages,
            max_samples=max_samples,
            max_length=max_length,
            split=split,
        )


def load_aya_sft_train_val(
    tokenizer: PreTrainedTokenizer,
    languages: Optional[List[str]] = None,
    max_samples: Optional[int] = None,
    max_length: int = 512,
    val_split: float = 0.05,
    seed: int = 123,
):
    """
    Load Aya SFT dataset and return train/validation splits.

    Note: streaming is not supported when creating splits.
    """
    if val_split <= 0 or val_split >= 0.5:
        raise ValueError("val_split should be in (0, 0.5) for reasonable splits")

    raw_dataset = load_dataset("CohereLabs/aya_dataset", split="train")

    if languages:
        lang_names = [lang.title() if isinstance(lang, str) else lang for lang in languages]
        raw_dataset = raw_dataset.filter(lambda x: x['language'] in lang_names, desc="Filtering val split")

    if max_samples is not None and len(raw_dataset) > max_samples:
        raw_dataset = raw_dataset.select(range(max_samples))

    split_ds = raw_dataset.train_test_split(test_size=val_split, seed=seed)
    train_ds = split_ds["train"]
    val_ds = split_ds["test"]

    train_dataset = AyaSFTDataset(
        tokenizer,
        languages=None,
        max_samples=None,
        max_length=max_length,
        split="train",
        preloaded_dataset=train_ds,
    )
    val_dataset = AyaSFTDataset(
        tokenizer,
        languages=None,
        max_samples=None,
        max_length=max_length,
        split="train",
        preloaded_dataset=val_ds,
    )
    return train_dataset, val_dataset


class SFTDataCollator:
    """
    Efficient data collator for SFT training.

    Handles batching with proper padding and label masking.
    """

    def __init__(self, tokenizer: PreTrainedTokenizer, padding: bool = True):
        """
        Initialize SFT data collator.

        Args:
            tokenizer: HuggingFace tokenizer
            padding: Whether to pad sequences in batch
        """
        self.tokenizer = tokenizer
        self.padding = padding

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def __call__(self, batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        """
        Collate batch of samples.

        Args:
            batch: List of dictionaries with 'input_ids', 'attention_mask', 'labels'

        Returns:
            Batched tensors
        """
        # Stack input_ids and attention_mask
        input_ids = torch.stack([item['input_ids'] for item in batch])
        attention_mask = torch.stack([item['attention_mask'] for item in batch])
        labels = torch.stack([item['labels'] for item in batch])

        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels,
        }


# ============================================================================
# Text Datasets (for base model fine-tuning)
# ============================================================================


class FineMathDataset(Dataset):
    """
    FineMath dataset for mathematical reasoning text.

    HuggingFace: HuggingFaceTB/finemath
    Uses the FineMath-4+ subset (highest quality, 9.6B tokens).

    This is a TEXT dataset (not instruction-following), suitable for
    continued pretraining or perplexity evaluation on base models.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_samples: int = 50000,
        max_length: int = 512,
        subset: str = "finemath-4plus",
        preloaded_dataset=None,
    ):
        """
        Initialize FineMath dataset.

        Args:
            tokenizer: HuggingFace tokenizer
            max_samples: Maximum number of samples to load (default: 50K)
            max_length: Maximum sequence length
            subset: Dataset subset ("finemath-4plus" or "finemath-3plus")
        """
        self.tokenizer = tokenizer
        self.max_length = max_length

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if preloaded_dataset is not None:
            dataset = preloaded_dataset
        else:
            print(f"Loading FineMath dataset (subset: {subset})...")
            # Load streaming to avoid downloading full dataset
            dataset = load_dataset(
                "HuggingFaceTB/finemath",
                subset,
                split="train",
                streaming=True,
            )

            # Take max_samples
            print(f"Taking {max_samples} samples...")
            samples = []
            for i, item in enumerate(dataset):
                if i >= max_samples:
                    break
                samples.append(item)

            # Convert to regular dataset
            from datasets import Dataset as HFDataset
            dataset = HFDataset.from_list(samples)
            print(f"Loaded {len(dataset)} samples")

        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        """Get tokenized text sample."""
        item = self.dataset[idx]
        text = item["text"]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt',
        )

        labels = encoding['input_ids'].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': labels.squeeze(0),
        }


class FineWeb2HQDataset(Dataset):
    """
    FineWeb2-HQ dataset for high-quality multilingual text.

    HuggingFace: epfml/FineWeb2-HQ
    Uses top 10% quality documents from FineWeb2.

    Available languages: rus_Cyrl, cmn_Hani, deu_Latn, spa_Latn, jpn_Jpan,
    fra_Latn, ita_Latn, por_Latn, pol_Latn, nld_Latn, ind_Latn, tur_Latn,
    ces_Latn, arb_Arab, fas_Arab, hun_Latn, swe_Latn, ell_Grek, dan_Latn, vie_Latn

    This is a TEXT dataset suitable for continued pretraining on base models.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_samples: int = 50000,
        max_length: int = 512,
        language: str = "spa_Latn",
        preloaded_dataset=None,
    ):
        """
        Initialize FineWeb2-HQ dataset.

        Args:
            tokenizer: HuggingFace tokenizer
            max_samples: Maximum number of samples to load (default: 50K)
            max_length: Maximum sequence length
            language: Language code.
        """
        self.tokenizer = tokenizer
        self.max_length = max_length

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if preloaded_dataset is not None:
            dataset = preloaded_dataset
        else:
            print(f"Loading FineWeb2-HQ dataset (language: {language})...")
            # Load streaming to avoid downloading full dataset
            dataset = load_dataset(
                "epfml/FineWeb2-HQ",
                language,
                split="train",
                streaming=True,
            )

            # Take max_samples
            print(f"Taking {max_samples} samples...")
            samples = []
            for i, item in enumerate(dataset):
                if i >= max_samples:
                    break
                samples.append(item)

            from datasets import Dataset as HFDataset
            dataset = HFDataset.from_list(samples)
            print(f"Loaded {len(dataset)} samples")

        self.dataset = dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        """Get tokenized text sample."""
        item = self.dataset[idx]
        text = item["text"]

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt',
        )

        labels = encoding['input_ids'].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': labels.squeeze(0),
        }


# ============================================================================
# SFT Datasets (for instruct model fine-tuning)
# ============================================================================


class OpenThoughtsDataset(Dataset):
    """
    OpenThoughts-114k dataset for chain-of-thought reasoning.

    HuggingFace: open-thoughts/OpenThoughts-114k
    Contains 114K high-quality reasoning examples (math, code, science, puzzles).

    This is an SFT dataset requiring instruct model with proper chat template.

    NOTE: OpenThoughts contains chain-of-thought reasoning traces. For Qwen3,
    we enable thinking mode (enable_thinking=True) by default since the responses
    already contain reasoning. The model will learn to generate similar traces.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_samples: int = 5000,
        max_length: int = 1024,
        model_type: Literal["qwen3", "llama"] = "qwen3",
        enable_thinking: bool = True,  # True for CoT datasets
        preloaded_dataset=None,
    ):
        """
        Initialize OpenThoughts dataset.

        Args:
            tokenizer: HuggingFace tokenizer
            max_samples: Maximum number of samples to load (default: 5K)
            max_length: Maximum sequence length (longer for reasoning traces)
            model_type: "qwen3" or "llama" for proper chat template
            enable_thinking: For Qwen3, whether to enable thinking mode.
                Default True for OpenThoughts since it contains CoT traces.
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.model_type = model_type
        self.enable_thinking = enable_thinking

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if preloaded_dataset is not None:
            dataset = preloaded_dataset
        else:
            print(f"Loading OpenThoughts-114k dataset...")
            dataset = load_dataset(
                "open-thoughts/OpenThoughts-114k",
                split="train",
            )

            # Limit samples
            if max_samples is not None and len(dataset) > max_samples:
                dataset = dataset.select(range(max_samples))
                print(f"Limited to {max_samples} samples")

        self.dataset = dataset
        print(f"Final dataset size: {len(self.dataset)}")
        print(f"Thinking mode: {'enabled' if self.enable_thinking else 'disabled'}")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        """Get tokenized instruction-response pair with proper chat template."""
        item = self.dataset[idx]

        # OpenThoughts has 'problem' (instruction) and 'solution' (response)
        instruction = item.get("problem", item.get("question", ""))
        response = item.get("solution", item.get("answer", ""))

        # Format with proper chat template for instruct model
        # enable_thinking=True since OpenThoughts has CoT traces in responses
        text = format_for_instruct_model(
            instruction, response, self.model_type, self.enable_thinking
        )

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt',
        )

        labels = encoding['input_ids'].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': labels.squeeze(0),
        }


class MagpieQwenDataset(Dataset):
    """
    Magpie-Qwen2.5-Pro-300K-Filtered dataset for instruction-following.

    HuggingFace: Magpie-Align/Magpie-Qwen2.5-Pro-300K-Filtered
    High-quality synthetic SFT data from Qwen2.5-72B (ICLR 2025).

    This is an SFT dataset requiring instruct model with proper chat template.

    NOTE: Magpie contains direct instruction-response pairs (not CoT reasoning).
    For Qwen3, we disable thinking mode (enable_thinking=False) by default.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizer,
        max_samples: int = 5000,
        max_length: int = 1024,
        model_type: Literal["qwen3", "llama"] = "qwen3",
        enable_thinking: bool = False,  # False for direct answer datasets
        preloaded_dataset=None,
    ):
        """
        Initialize Magpie-Qwen dataset.

        Args:
            tokenizer: HuggingFace tokenizer
            max_samples: Maximum number of samples to load (default: 5K)
            max_length: Maximum sequence length
            model_type: "qwen3" or "llama" for proper chat template
            enable_thinking: For Qwen3, whether to enable thinking mode.
                Default False for Magpie since it contains direct answers.
        """
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.model_type = model_type
        self.enable_thinking = enable_thinking

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if preloaded_dataset is not None:
            dataset = preloaded_dataset
        else:
            print(f"Loading Magpie-Qwen2.5-Pro-300K-Filtered dataset...")
            dataset = load_dataset(
                "Magpie-Align/Magpie-Qwen2.5-Pro-300K-Filtered",
                split="train",
            )

            # Limit samples
            if max_samples is not None and len(dataset) > max_samples:
                dataset = dataset.select(range(max_samples))
                print(f"Limited to {max_samples} samples")

        self.dataset = dataset
        print(f"Final dataset size: {len(self.dataset)}")
        print(f"Thinking mode: {'enabled' if self.enable_thinking else 'disabled'}")

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx) -> Dict[str, torch.Tensor]:
        """Get tokenized instruction-response pair with proper chat template."""
        item = self.dataset[idx]

        # Magpie has 'instruction' and 'response' fields
        instruction = item.get("instruction", item.get("prompt", ""))
        response = item.get("response", item.get("output", ""))

        # Format with proper chat template for instruct model
        # enable_thinking=False since Magpie has direct answers (not CoT)
        text = format_for_instruct_model(
            instruction, response, self.model_type, self.enable_thinking
        )

        encoding = self.tokenizer(
            text,
            max_length=self.max_length,
            truncation=True,
            padding='max_length',
            return_tensors='pt',
        )

        labels = encoding['input_ids'].clone()
        labels[labels == self.tokenizer.pad_token_id] = -100

        return {
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'labels': labels.squeeze(0),
        }


# ============================================================================
# Helper functions for loading datasets with train/val splits
# ============================================================================


def load_finemath_train_val(
    tokenizer: PreTrainedTokenizer,
    max_samples: int = 50000,
    max_length: int = 512,
    subset: str = "finemath-4plus",
    val_split: float = 0.05,
    seed: int = 123,
):
    """Load FineMath dataset with train/val splits."""
    print(f"Loading FineMath dataset (subset: {subset})...")
    dataset = load_dataset(
        "HuggingFaceTB/finemath",
        subset,
        split="train",
        streaming=True,
    )

    # Take max_samples
    samples = []
    for i, item in enumerate(dataset):
        if i >= max_samples:
            break
        samples.append(item)

    from datasets import Dataset as HFDataset
    raw_dataset = HFDataset.from_list(samples)
    print(f"Loaded {len(raw_dataset)} samples")

    # Split
    split_ds = raw_dataset.train_test_split(test_size=val_split, seed=seed)

    train_dataset = FineMathDataset(
        tokenizer, max_samples=None, max_length=max_length,
        preloaded_dataset=split_ds["train"]
    )
    val_dataset = FineMathDataset(
        tokenizer, max_samples=None, max_length=max_length,
        preloaded_dataset=split_ds["test"]
    )
    return train_dataset, val_dataset


def load_fineweb2hq_train_val(
    tokenizer: PreTrainedTokenizer,
    max_samples: int = 50000,
    max_length: int = 512,
    language: str = "spa_Latn",
    val_split: float = 0.05,
    seed: int = 123,
):
    """Load FineWeb2-HQ dataset with train/val splits.
    """
    print(f"Loading FineWeb2-HQ dataset (language: {language})...")
    dataset = load_dataset(
        "epfml/FineWeb2-HQ",
        language,
        split="train",
        streaming=True,
    )

    samples = []
    for i, item in enumerate(dataset):
        if i >= max_samples:
            break
        samples.append(item)

    from datasets import Dataset as HFDataset
    raw_dataset = HFDataset.from_list(samples)
    print(f"Loaded {len(raw_dataset)} samples")

    split_ds = raw_dataset.train_test_split(test_size=val_split, seed=seed)

    train_dataset = FineWeb2HQDataset(
        tokenizer, max_samples=None, max_length=max_length,
        preloaded_dataset=split_ds["train"]
    )
    val_dataset = FineWeb2HQDataset(
        tokenizer, max_samples=None, max_length=max_length,
        preloaded_dataset=split_ds["test"]
    )
    return train_dataset, val_dataset


def load_openthoughts_train_val(
    tokenizer: PreTrainedTokenizer,
    max_samples: int = 5000,
    max_length: int = 1024,
    model_type: Literal["qwen3", "llama"] = "qwen3",
    enable_thinking: bool = True,  # True for CoT datasets
    val_split: float = 0.05,
    seed: int = 123,
):
    """Load OpenThoughts dataset with train/val splits.

    Args:
        enable_thinking: For Qwen3, whether to enable thinking mode.
            Default True since OpenThoughts has chain-of-thought traces.
    """
    print(f"Loading OpenThoughts-114k dataset...")
    raw_dataset = load_dataset(
        "open-thoughts/OpenThoughts-114k",
        split="train",
    )

    if max_samples is not None and len(raw_dataset) > max_samples:
        raw_dataset = raw_dataset.select(range(max_samples))

    split_ds = raw_dataset.train_test_split(test_size=val_split, seed=seed)

    train_dataset = OpenThoughtsDataset(
        tokenizer, max_samples=None, max_length=max_length,
        model_type=model_type, enable_thinking=enable_thinking,
        preloaded_dataset=split_ds["train"]
    )
    val_dataset = OpenThoughtsDataset(
        tokenizer, max_samples=None, max_length=max_length,
        model_type=model_type, enable_thinking=enable_thinking,
        preloaded_dataset=split_ds["test"]
    )
    return train_dataset, val_dataset


def load_magpie_train_val(
    tokenizer: PreTrainedTokenizer,
    max_samples: int = 5000,
    max_length: int = 1024,
    model_type: Literal["qwen3", "llama"] = "qwen3",
    enable_thinking: bool = False,  # False for direct answer datasets
    val_split: float = 0.05,
    seed: int = 123,
):
    """Load Magpie-Qwen dataset with train/val splits.

    Args:
        enable_thinking: For Qwen3, whether to enable thinking mode.
            Default False since Magpie has direct answers (not CoT).
    """
    print(f"Loading Magpie-Qwen2.5-Pro-300K-Filtered dataset...")
    raw_dataset = load_dataset(
        "Magpie-Align/Magpie-Qwen2.5-Pro-300K-Filtered",
        split="train",
    )

    if max_samples is not None and len(raw_dataset) > max_samples:
        raw_dataset = raw_dataset.select(range(max_samples))

    split_ds = raw_dataset.train_test_split(test_size=val_split, seed=seed)

    train_dataset = MagpieQwenDataset(
        tokenizer, max_samples=None, max_length=max_length,
        model_type=model_type, enable_thinking=enable_thinking,
        preloaded_dataset=split_ds["train"]
    )
    val_dataset = MagpieQwenDataset(
        tokenizer, max_samples=None, max_length=max_length,
        model_type=model_type, enable_thinking=enable_thinking,
        preloaded_dataset=split_ds["test"]
    )
    return train_dataset, val_dataset
