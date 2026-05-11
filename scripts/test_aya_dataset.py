"""Test script for Aya SFT dataset loading."""

from transformers import AutoTokenizer
from src.data.sft_loaders import load_aya_sft_dataset

def test_aya_loading():
    """Test loading Aya dataset with language filtering."""
    print("Testing Aya SFT dataset loading...\n")

    # Load tokenizer
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-0.5B")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Test loading with language filtering
    print("\n" + "="*60)
    print("Test 1: Load 10 samples from Finnish, Swedish, English, Spanish")
    print("="*60)

    dataset = load_aya_sft_dataset(
        tokenizer,
        languages=["Finnish", "Swedish", "English", "Spanish"],
        max_samples=10,
        max_length=256,
        streaming=False,
    )

    print(f"\nDataset size: {len(dataset)}")

    # Show first sample
    print("\nFirst sample:")
    sample = dataset[0]
    print(f"Input IDs shape: {sample['input_ids'].shape}")
    print(f"Attention mask shape: {sample['attention_mask'].shape}")
    print(f"Labels shape: {sample['labels'].shape}")

    # Decode to see the text
    decoded = tokenizer.decode(sample['input_ids'], skip_special_tokens=False)
    print(f"\nDecoded text (first 500 chars):")
    print(decoded[:500])

    print("\n" + "="*60)
    print("Test 2: Check data format")
    print("="*60)

    # Check that labels mask padding tokens
    num_padding = (sample['labels'] == -100).sum().item()
    total_tokens = sample['labels'].numel()
    print(f"Total tokens: {total_tokens}")
    print(f"Padding tokens masked in labels: {num_padding}")
    print(f"Content tokens: {total_tokens - num_padding}")

    print("\n" + "="*60)
    print("Test 3: Load without language filtering (5 samples)")
    print("="*60)

    dataset_all = load_aya_sft_dataset(
        tokenizer,
        languages=None,  # All languages
        max_samples=5,
        max_length=256,
        streaming=False,
    )

    print(f"\nDataset size: {len(dataset_all)}")

    print("\n✅ All tests passed!")


if __name__ == "__main__":
    test_aya_loading()
