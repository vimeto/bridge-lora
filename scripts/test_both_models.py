#!/usr/bin/env python3
"""Comprehensive test of both Qwen3-4B and Llama-3.2-3B models."""

import sys
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import Qwen3ForCausalLM, LlamaForCausalLM, Qwen3Config, LlamaConfig
from src.utils.device import get_device, get_device_name


def test_model(model_name, hf_name, cache_dir, OurModelClass, ConfigClass):
    """Test a model."""
    print("\n" + "="*70)
    print(f"TESTING: {model_name}")
    print("="*70)

    device = get_device()

    # Load HF model
    print(f"\n1. Loading HuggingFace model from cache...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        hf_name,
        cache_dir=cache_dir,
        torch_dtype=torch.float32,
    ).to(device)
    hf_model.eval()
    hf_params = sum(p.numel() for p in hf_model.parameters()) / 1e9
    print(f"   ✓ Loaded ({hf_params:.2f}B params)")

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(hf_name, cache_dir=cache_dir)

    # Create our model
    print(f"\n2. Creating our PyTorch model...")
    config = ConfigClass()
    our_model = OurModelClass(config).to(device)
    our_model.eval()
    our_params = sum(p.numel() for p in our_model.parameters()) / 1e9
    print(f"   ✓ Created ({our_params:.2f}B params)")

    # Load weights
    print(f"\n3. Loading HuggingFace weights into our model...")
    hf_state = hf_model.state_dict()
    missing, unexpected = our_model.load_state_dict(hf_state, strict=False)
    print(f"   Missing keys: {len(missing)}")
    print(f"   Unexpected keys: {len(unexpected)}")

    if len(missing) > 0 or len(unexpected) > 0:
        print(f"   ✗ Weight loading incomplete!")
        return False

    print(f"   ✓ All weights loaded successfully!")

    # Test inference
    print(f"\n4. Testing inference...")
    test_texts = ["Hello world", "The capital of France is", "Once upon a time"]

    for text in test_texts:
        inputs = tokenizer(text, return_tensors="pt").to(device)

        with torch.no_grad():
            hf_out = hf_model(**inputs).logits
            our_out = our_model(inputs['input_ids'])["logits"]

        diff = torch.abs(hf_out - our_out)
        max_diff = diff.max().item()
        mean_diff = diff.mean().item()

        # Check top predictions
        hf_top = torch.argmax(hf_out, dim=-1)
        our_top = torch.argmax(our_out, dim=-1)
        top_match = torch.equal(hf_top, our_top)

        print(f"   Text: '{text}'")
        print(f"     Max diff: {max_diff:.6e}, Mean diff: {mean_diff:.6e}")
        print(f"     Top predictions match: {top_match}")

        if max_diff > 1e-1:  # If diff is very large, something is wrong
            print(f"     ✗ Difference too large!")
            return False

    # Final check
    print(f"\n5. Final validation...")
    text = "Hello"
    inputs = tokenizer(text, return_tensors="pt").to(device)

    with torch.no_grad():
        hf_out = hf_model(**inputs).logits
        our_out = our_model(inputs['input_ids'])["logits"]

    # Try multiple tolerance levels
    diff = torch.abs(hf_out - our_out)
    max_diff = diff.max().item()
    mean_diff = diff.mean().item()

    close_strict = torch.allclose(hf_out, our_out, rtol=1e-5, atol=1e-5)
    close_medium = torch.allclose(hf_out, our_out, rtol=1e-3, atol=1e-3)
    close_relaxed = torch.allclose(hf_out, our_out, rtol=1e-2, atol=1e-2)

    print(f"   Max diff: {max_diff:.6e}")
    print(f"   Mean diff: {mean_diff:.6e}")
    print(f"   Passes strict (rtol=1e-5): {close_strict}")
    print(f"   Passes medium (rtol=1e-3): {close_medium}")
    print(f"   Passes relaxed (rtol=1e-2): {close_relaxed}")

    # Check top tokens match
    hf_top = torch.argmax(hf_out, dim=-1)
    our_top = torch.argmax(our_out, dim=-1)
    top_match = torch.equal(hf_top, our_top)

    print(f"   Top predictions match: {top_match}")

    # Success if either strict/medium passes OR top predictions match
    success = (close_strict or close_medium or (close_relaxed and top_match))

    if success:
        print(f"\n   ✓ {model_name} PASSED!")
    else:
        print(f"\n   ✗ {model_name} FAILED!")

    return success


def main():
    """Run tests for both models."""
    print("="*70)
    print("COMPREHENSIVE MODEL VERIFICATION TEST")
    print("="*70)
    print(f"\nDevice: {get_device_name()}")

    results = {}

    # Test Qwen3
    try:
        results["Qwen3-4B"] = test_model(
            "Qwen3-4B",
            "Qwen/Qwen3-4B",
            "cache/qwen3",
            Qwen3ForCausalLM,
            Qwen3Config,
        )
    except Exception as e:
        print(f"\n✗ Qwen3 test error: {e}")
        results["Qwen3-4B"] = False

    # Test Llama
    try:
        results["Llama-3.2-3B"] = test_model(
            "Llama-3.2-3B",
            "meta-llama/Llama-3.2-3B",
            "cache/llama",
            LlamaForCausalLM,
            LlamaConfig,
        )
    except Exception as e:
        print(f"\n✗ Llama test error: {e}")
        results["Llama-3.2-3B"] = False

    # Summary
    print("\n" + "="*70)
    print("FINAL SUMMARY")
    print("="*70)

    for model_name, passed in results.items():
        status = "✓ PASSED" if passed else "✗ FAILED"
        print(f"{model_name:20s}: {status}")

    all_passed = all(results.values())

    if all_passed:
        print("\n🎉 All models passed! Ready for Phase 2 (Skip-Layer Connectors)")
    else:
        print("\n⚠️  Some models failed. Review errors above.")

    return all_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
