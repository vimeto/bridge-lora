#!/usr/bin/env python3
"""Download models to cache and perform inference."""

import os
import sys
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.device import get_device, print_device_info


# Model configurations
MODELS = {
    # Base models (for text datasets like finemath, fineweb2hq)
    "qwen3": {
        "hf_name": "Qwen/Qwen3-4B",
        "size_gb": 8,
        "gated": False,
        "is_instruct": False,
    },
    "llama": {
        "hf_name": "meta-llama/Llama-3.2-3B",
        "size_gb": 6,
        "gated": True,
        "note": "Requires accepting Meta's Llama 3.2 Community License on HuggingFace",
        "is_instruct": False,
    },
    # Instruct models (for SFT datasets like openthoughts, magpie)
    "qwen3-instruct": {
        "hf_name": "Qwen/Qwen3-4B-Instruct-2507",
        "size_gb": 8,
        "gated": False,
        "is_instruct": True,
    },
    "llama-instruct": {
        "hf_name": "meta-llama/Llama-3.2-3B-Instruct",
        "size_gb": 6,
        "gated": True,
        "note": "Requires accepting Meta's Llama 3.2 Community License on HuggingFace",
        "is_instruct": True,
    },
}


def download_model(model_key: str, cache_dir: Path):
    """
    Download model and tokenizer to cache directory.

    Args:
        model_key: Key from MODELS dict ('qwen3' or 'llama')
        cache_dir: Directory to cache models
    """
    model_info = MODELS[model_key]
    hf_name = model_info["hf_name"]

    print(f"\n{'='*60}")
    print(f"DOWNLOADING: {hf_name}")
    print(f"{'='*60}")
    print(f"Size: ~{model_info['size_gb']} GB")
    print(f"Gated: {model_info['gated']}")

    if model_info.get("gated"):
        print(f"\n⚠️  NOTE: {model_info.get('note', 'This model is gated')}")
        print("   You need to:")
        print(f"   1. Visit https://huggingface.co/{hf_name}")
        print("   2. Accept the license agreement")
        print("   3. Login: huggingface-cli login")

    # Get device
    device = get_device()
    print(f"\nDevice: {device}")

    # Set cache directory
    model_cache_dir = cache_dir / model_key
    model_cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"\nCache directory: {model_cache_dir}")
    print(f"\nDownloading tokenizer...")

    # Download tokenizer
    tokenizer = AutoTokenizer.from_pretrained(
        hf_name,
        cache_dir=str(model_cache_dir),
        trust_remote_code=True,
    )

    print(f"✓ Tokenizer downloaded")
    print(f"\nDownloading model (this may take several minutes)...")

    # Download model
    model = AutoModelForCausalLM.from_pretrained(
        hf_name,
        cache_dir=str(model_cache_dir),
        torch_dtype=torch.bfloat16 if device.type in ["cuda", "cpu"] else torch.float32,
        trust_remote_code=True,
        device_map="auto" if device.type == "cuda" else None,
    )

    if device.type != "cuda":
        model = model.to(device)

    print(f"✓ Model downloaded")

    return model, tokenizer


def run_inference(model, tokenizer, device):
    """
    Run simple inference demo.

    Args:
        model: Loaded model
        tokenizer: Loaded tokenizer
        device: Device to run on
    """
    print(f"\n{'='*60}")
    print("INFERENCE DEMO")
    print(f"{'='*60}")

    # Set model to eval mode
    model.eval()

    # Test prompts
    prompts = [
        "The capital of France is",
        "In a world where",
        "The meaning of life is",
    ]

    for i, prompt in enumerate(prompts, 1):
        print(f"\n[{i}/{len(prompts)}] Prompt: '{prompt}'")

        # Tokenize
        inputs = tokenizer(prompt, return_tensors="pt").to(device)

        # Generate
        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=30,
                temperature=0.7,
                do_sample=True,
                top_p=0.9,
                pad_token_id=tokenizer.eos_token_id,
            )

        # Decode
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        generated_only = generated_text[len(prompt):].strip()

        print(f"Generated: '{generated_only}'")

    print(f"\n✓ Inference complete!")


def main():
    """Main function."""
    print("="*60)
    print("MODEL DOWNLOAD AND INFERENCE SCRIPT")
    print("="*60)

    # Print device info
    print_device_info()

    # Set cache directory
    cache_dir = Path("cache")
    cache_dir.mkdir(exist_ok=True)

    print(f"\nCache directory: {cache_dir.absolute()}")
    print(f"\nAvailable models:")
    for key, info in MODELS.items():
        gated_marker = " [GATED]" if info["gated"] else ""
        print(f"  - {key}: {info['hf_name']} (~{info['size_gb']} GB){gated_marker}")

    # Ask which model to download
    print(f"\nWhich model would you like to download?")
    print("  Base models (for text datasets: finemath, fineweb2hq):")
    print("    1) qwen3           (Qwen/Qwen3-4B, ~8GB, no license needed)")
    print("    2) llama           (meta-llama/Llama-3.2-3B, ~6GB, requires license)")
    print("  Instruct models (for SFT datasets: openthoughts, magpie):")
    print("    3) qwen3-instruct  (Qwen/Qwen3-4B-Instruct, ~8GB, no license needed)")
    print("    4) llama-instruct  (meta-llama/Llama-3.2-3B-Instruct, ~6GB, requires license)")
    print("  Bundles:")
    print("    5) all-base        (both base models)")
    print("    6) all-instruct    (both instruct models)")
    print("    7) all             (all 4 models)")

    choice = input("\nEnter choice (1-7): ").strip()

    if choice == "1":
        models_to_download = ["qwen3"]
    elif choice == "2":
        models_to_download = ["llama"]
    elif choice == "3":
        models_to_download = ["qwen3-instruct"]
    elif choice == "4":
        models_to_download = ["llama-instruct"]
    elif choice == "5":
        models_to_download = ["qwen3", "llama"]
    elif choice == "6":
        models_to_download = ["qwen3-instruct", "llama-instruct"]
    elif choice == "7":
        models_to_download = ["qwen3", "llama", "qwen3-instruct", "llama-instruct"]
    else:
        print("Invalid choice. Exiting.")
        return

    device = get_device()

    # Download and test each model
    for model_key in models_to_download:
        try:
            # Check if already downloaded
            model_cache_dir = cache_dir / model_key
            if model_cache_dir.exists() and list(model_cache_dir.glob("*")):
                print(f"\n{'='*60}")
                print(f"Model '{model_key}' appears to be cached")
                print(f"{'='*60}")
                use_cache = input("Use cached version? (y/n): ").strip().lower()
                if use_cache != "y":
                    import shutil
                    shutil.rmtree(model_cache_dir)
                    print(f"Cleared cache for {model_key}")

            # Download
            model, tokenizer = download_model(model_key, cache_dir)

            # Run inference
            run_inference(model, tokenizer, device)

            # Clean up memory
            del model
            del tokenizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif torch.backends.mps.is_available():
                torch.mps.empty_cache()

        except Exception as e:
            print(f"\n❌ Error with {model_key}: {e}")
            if "gated" in str(e).lower() or "401" in str(e):
                print("\nThis model requires authentication.")
                print("Please:")
                print("  1. Visit the model page on HuggingFace")
                print("  2. Accept the license agreement")
                print("  3. Run: huggingface-cli login")
            continue

    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"✓ Models downloaded to: {cache_dir.absolute()}")
    print(f"✓ Inference demos completed")
    print(f"\nTo use these models later:")
    print(f"  from transformers import AutoModelForCausalLM, AutoTokenizer")
    print(f"  model = AutoModelForCausalLM.from_pretrained(")
    print(f"      'Qwen/Qwen3-4B',")
    print(f"      cache_dir='cache/qwen3',")
    print(f"  )")


if __name__ == "__main__":
    main()
