#!/usr/bin/env python3
"""
Download models and datasets to cache for offline usage on HPC systems.
Usage:
    python scripts/download_models.py
"""

import os
import sys
from pathlib import Path
import os
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.utils.hf_cache import configure_hf_cache

def get_hf_token():
    """Try to find HF token in standard locations."""
    # Check env var first
    if "HF_TOKEN" in os.environ:
        return os.environ["HF_TOKEN"]

    paths = [
        Path.home() / ".cache" / "huggingface" / "token",
        Path.home() / ".huggingface" / "token",
    ]

    # Check HF_HOME if set (this is where it's saved on HPC)
    if "HF_HOME" in os.environ:
        hf_home = Path(os.environ["HF_HOME"])
        paths.insert(0, hf_home / "token")
        paths.insert(0, hf_home / "stored_tokens")

    for p in paths:
        if p.exists():
            try:
                token = p.read_text().strip()
                if len(token) > 0:
                    return token
            except:
                continue
    return None

# Configure cache first so HF_HOME is set
configure_hf_cache(os.environ.get("HF_SCRATCH_DIR"))

# Read token AFTER configuring cache
hf_token = get_hf_token()
if hf_token:
    print(f"✓ Found HuggingFace token")
    os.environ["HF_TOKEN"] = hf_token
else:
    print("! No HuggingFace token found. Gated models (Llama) may fail.")

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
from datasets import load_dataset

def download_models_and_datasets():
    """Download all required models and datasets to the configured cache."""

    cache_root = os.environ["HF_HOME"]
    print(f"✓ Using HuggingFace cache: {cache_root}")

    # Models to download (base models)
    base_models = [
        "Qwen/Qwen3-4B",
        "meta-llama/Llama-3.2-3B",
    ]

    # Instruct models (for SFT datasets like openthoughts, magpie)
    instruct_models = [
        "Qwen/Qwen3-4B-Instruct-2507",
        "meta-llama/Llama-3.2-3B-Instruct",
    ]

    # All models to download
    models = base_models + instruct_models

    # Tokenizers to download
    tokenizers = [
        "Qwen/Qwen2.5-0.5B",
        "meta-llama/Llama-3.2-1B",
        "Qwen/Qwen3-4B-Instruct-2507",  # Instruct tokenizer
        "meta-llama/Llama-3.2-3B-Instruct",  # Instruct tokenizer
    ]

    # Datasets to download
    # (name, config, split)
    datasets = [
        # Existing datasets
        ("wikitext", "wikitext-2-raw-v1", None),
        # C4 handled separately below to avoid downloading train set
        ("CohereLabs/aya_dataset", None, "train"),
        ("gsm8k", "main", "train"),
        ("gsm8k", "main", "test"),
        ("cais/mmlu", "all", "test"),
        # New SFT datasets (for instruct models)
        ("open-thoughts/OpenThoughts-114k", None, "train"),
        ("Magpie-Align/Magpie-Qwen2.5-Pro-300K-Filtered", None, "train"),
    ]

    # Streaming datasets (download first 50K samples only)
    # These are too large to download fully
    # NOTE: FineWeb2-HQ does NOT have English. Available languages:
    # rus_Cyrl, cmn_Hani, deu_Latn, spa_Latn, jpn_Jpan, fra_Latn, ita_Latn,
    # por_Latn, pol_Latn, nld_Latn, ind_Latn, tur_Latn, ces_Latn, arb_Arab,
    # fas_Arab, hun_Latn, swe_Latn, ell_Grek, dan_Latn, vie_Latn
    streaming_datasets = [
        ("HuggingFaceTB/finemath", "finemath-4plus", 50000),
        ("epfml/FineWeb2-HQ", "spa_Latn", 50000),  # Spanish (no English available)
    ]

    print("\n" + "="*80)
    print("DOWNLOADING MODELS")
    print("="*80)

    for model_name in models:
        print(f"\nDownloading model: {model_name}")
        try:
            # Use snapshot_download to avoid loading model into memory (fixes OOM)
            path = snapshot_download(
                repo_id=model_name,
                repo_type="model",
                # Ignore non-safetensors weights and original checkpoints to save space/memory
                ignore_patterns=["*.msgpack", "*.h5", "*.ot", "*.pth", "*.bin", "original/*"],
            )
            print(f"✓ {model_name} downloaded successfully to {path}")
        except Exception as e:
            print(f"❌ Failed to download {model_name}: {e}")
            if "gated" in str(e).lower() or "401" in str(e):
                print("  This model requires authentication. Please run 'huggingface-cli login' first.")

    print("\n" + "="*80)
    print("DOWNLOADING TOKENIZERS")
    print("="*80)

    for tokenizer_name in tokenizers:
        print(f"\nDownloading tokenizer: {tokenizer_name}")
        try:
            AutoTokenizer.from_pretrained(
                tokenizer_name,
                trust_remote_code=True,
            )
            print(f"✓ {tokenizer_name} downloaded successfully")
        except Exception as e:
            print(f"❌ Failed to download {tokenizer_name}: {e}")

    print("\n" + "="*80)
    print("DOWNLOADING DATASETS")
    print("="*80)

    # 1. C4 Validation (Manual download to avoid full train set)
    print(f"\nDownloading dataset: allenai/c4 (en, validation only)")
    try:
        c4_path = snapshot_download(
            repo_id="allenai/c4",
            repo_type="dataset",
            allow_patterns=["en/c4-validation.*.json.gz"],
        )
        print(f"✓ allenai/c4 validation downloaded successfully to {c4_path}")
    except Exception as e:
        print(f"❌ Failed to download allenai/c4: {e}")

    # 2. Other datasets
    for ds_name, ds_config, ds_split in datasets:
        print(f"\nDownloading dataset: {ds_name} (config={ds_config}, split={ds_split})")
        try:
            if ds_config:
                load_dataset(ds_name, ds_config, split=ds_split)
            else:
                load_dataset(ds_name, split=ds_split)
            print(f"✓ {ds_name} downloaded successfully")
        except Exception as e:
            print(f"❌ Failed to download {ds_name}: {e}")

    # 3. Streaming datasets (download samples to cache)
    print("\n" + "="*80)
    print("DOWNLOADING STREAMING DATASETS (sampled)")
    print("="*80)

    for ds_name, ds_config, max_samples in streaming_datasets:
        print(f"\nDownloading dataset: {ds_name} (config={ds_config}, max_samples={max_samples})")
        try:
            # Load in streaming mode and take samples
            dataset = load_dataset(ds_name, ds_config, split="train", streaming=True)

            # Just iterate to trigger caching
            samples_cached = 0
            for item in dataset:
                samples_cached += 1
                if samples_cached >= max_samples:
                    break
                if samples_cached % 10000 == 0:
                    print(f"  Cached {samples_cached}/{max_samples} samples...")

            print(f"✓ {ds_name} ({samples_cached} samples) cached successfully")
        except Exception as e:
            print(f"❌ Failed to download {ds_name}: {e}")

    print("\n" + "="*80)
    print("DOWNLOAD COMPLETE")
    print("="*80)
    print(f"All files are cached in: {cache_root}")
    print("You can now run training jobs on compute nodes with no internet access.")
    print("\nDownloaded resources:")
    print(f"  - Base models: {base_models}")
    print(f"  - Instruct models: {instruct_models}")
    print(f"  - Full datasets: {[d[0] for d in datasets]}")
    print(f"  - Sampled datasets: {[d[0] for d in streaming_datasets]}")

if __name__ == "__main__":
    download_models_and_datasets()
