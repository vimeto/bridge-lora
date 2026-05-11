#!/usr/bin/env python3
"""Test loading HuggingFace weights into our PyTorch models and verify outputs match."""

import sys
import torch
from pathlib import Path
from transformers import AutoModelForCausalLM, AutoTokenizer

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import Qwen3ForCausalLM, LlamaForCausalLM, Qwen3Config, LlamaConfig
from src.utils.device import get_device, get_device_name


def test_qwen3_weight_loading():
    """Test loading Qwen3 weights from HuggingFace into our PyTorch model."""
    print("="*70)
    print("TESTING QWEN3-4B WEIGHT LOADING")
    print("="*70)

    device = get_device()
    print(f"\nDevice: {get_device_name()}")

    # Load HuggingFace model
    print("\n1. Loading HuggingFace model from cache...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-4B",
        cache_dir="cache/qwen3",
        torch_dtype=torch.float32,  # Use float32 for accurate comparison
        trust_remote_code=True,
    ).to(device)
    hf_model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        "Qwen/Qwen3-4B",
        cache_dir="cache/qwen3",
        trust_remote_code=True,
    )

    print(f"   ✓ HuggingFace model loaded")
    print(f"   Parameters: {sum(p.numel() for p in hf_model.parameters())/1e9:.2f}B")

    # Create our PyTorch model
    print("\n2. Creating our PyTorch model...")
    config = Qwen3Config()
    our_model = Qwen3ForCausalLM(config).to(device)
    our_model.eval()

    print(f"   ✓ PyTorch model created")
    print(f"   Parameters: {sum(p.numel() for p in our_model.parameters())/1e9:.2f}B")

    # Load weights from HF model into our model
    print("\n3. Loading HuggingFace weights into our PyTorch model...")
    hf_state_dict = hf_model.state_dict()

    # Convert naming (remove 'model.' prefix if present)
    our_state_dict = {}
    for name, param in hf_state_dict.items():
        new_name = name[6:] if name.startswith("model.") else name
        our_state_dict[new_name] = param

    # Load the weights
    missing_keys, unexpected_keys = our_model.load_state_dict(our_state_dict, strict=False)

    print(f"   Missing keys: {len(missing_keys)}")
    print(f"   Unexpected keys: {len(unexpected_keys)}")

    if missing_keys:
        print(f"   First few missing: {missing_keys[:3]}")
    if unexpected_keys:
        print(f"   First few unexpected: {unexpected_keys[:3]}")

    # Test inference with same input
    print("\n4. Testing inference with both models...")
    test_text = "The capital of France is"
    inputs = tokenizer(test_text, return_tensors="pt").to(device)

    print(f"   Prompt: '{test_text}'")
    print(f"   Input shape: {inputs['input_ids'].shape}")

    # Forward pass with both models
    with torch.no_grad():
        hf_output = hf_model(**inputs).logits
        our_output = our_model(inputs['input_ids'])["logits"]

    print(f"   HF output shape: {hf_output.shape}")
    print(f"   Our output shape: {our_output.shape}")

    # Compare outputs
    print("\n5. Comparing outputs...")
    max_diff = torch.max(torch.abs(hf_output - our_output)).item()
    mean_diff = torch.mean(torch.abs(hf_output - our_output)).item()

    print(f"   Max difference: {max_diff:.6e}")
    print(f"   Mean difference: {mean_diff:.6e}")

    # Check if outputs are close
    rtol = 1e-3
    atol = 1e-3
    are_close = torch.allclose(hf_output, our_output, rtol=rtol, atol=atol)

    if are_close:
        print(f"   ✓ Outputs match (within rtol={rtol}, atol={atol})!")
    else:
        print(f"   ✗ Outputs differ significantly")
        # Try to decode both outputs to see if they're still semantically similar
        hf_next_token = torch.argmax(hf_output[0, -1, :]).item()
        our_next_token = torch.argmax(our_output[0, -1, :]).item()
        print(f"   HF next token: {hf_next_token} -> '{tokenizer.decode([hf_next_token])}'")
        print(f"   Our next token: {our_next_token} -> '{tokenizer.decode([our_next_token])}'")

    return are_close


def test_llama_weight_loading():
    """Test loading Llama weights from HuggingFace into our PyTorch model."""
    print("\n" + "="*70)
    print("TESTING LLAMA-3.2-3B WEIGHT LOADING")
    print("="*70)

    device = get_device()
    print(f"\nDevice: {get_device_name()}")

    # Load HuggingFace model
    print("\n1. Loading HuggingFace model from cache...")
    hf_model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.2-3B",
        cache_dir="cache/llama",
        torch_dtype=torch.float32,  # Use float32 for accurate comparison
        trust_remote_code=True,
    ).to(device)
    hf_model.eval()

    tokenizer = AutoTokenizer.from_pretrained(
        "meta-llama/Llama-3.2-3B",
        cache_dir="cache/llama",
        trust_remote_code=True,
    )

    print(f"   ✓ HuggingFace model loaded")
    print(f"   Parameters: {sum(p.numel() for p in hf_model.parameters())/1e9:.2f}B")

    # Create our PyTorch model
    print("\n2. Creating our PyTorch model...")
    config = LlamaConfig()
    our_model = LlamaForCausalLM(config).to(device)
    our_model.eval()

    print(f"   ✓ PyTorch model created")
    print(f"   Parameters: {sum(p.numel() for p in our_model.parameters())/1e9:.2f}B")

    # Load weights from HF model into our model
    print("\n3. Loading HuggingFace weights into our PyTorch model...")
    hf_state_dict = hf_model.state_dict()

    # Convert naming (remove 'model.' prefix if present)
    our_state_dict = {}
    for name, param in hf_state_dict.items():
        new_name = name[6:] if name.startswith("model.") else name
        our_state_dict[new_name] = param

    # Load the weights
    missing_keys, unexpected_keys = our_model.load_state_dict(our_state_dict, strict=False)

    print(f"   Missing keys: {len(missing_keys)}")
    print(f"   Unexpected keys: {len(unexpected_keys)}")

    if missing_keys:
        print(f"   First few missing: {missing_keys[:3]}")
    if unexpected_keys:
        print(f"   First few unexpected: {unexpected_keys[:3]}")

    # Test inference with same input
    print("\n4. Testing inference with both models...")
    test_text = "The capital of France is"
    inputs = tokenizer(test_text, return_tensors="pt").to(device)

    print(f"   Prompt: '{test_text}'")
    print(f"   Input shape: {inputs['input_ids'].shape}")

    # Forward pass with both models
    with torch.no_grad():
        hf_output = hf_model(**inputs).logits
        our_output = our_model(inputs['input_ids'])["logits"]

    print(f"   HF output shape: {hf_output.shape}")
    print(f"   Our output shape: {our_output.shape}")

    # Compare outputs
    print("\n5. Comparing outputs...")
    max_diff = torch.max(torch.abs(hf_output - our_output)).item()
    mean_diff = torch.mean(torch.abs(hf_output - our_output)).item()

    print(f"   Max difference: {max_diff:.6e}")
    print(f"   Mean difference: {mean_diff:.6e}")

    # Check if outputs are close
    rtol = 1e-3
    atol = 1e-3
    are_close = torch.allclose(hf_output, our_output, rtol=rtol, atol=atol)

    if are_close:
        print(f"   ✓ Outputs match (within rtol={rtol}, atol={atol})!")
    else:
        print(f"   ✗ Outputs differ significantly")
        # Try to decode both outputs to see if they're still semantically similar
        hf_next_token = torch.argmax(hf_output[0, -1, :]).item()
        our_next_token = torch.argmax(our_output[0, -1, :]).item()
        print(f"   HF next token: {hf_next_token} -> '{tokenizer.decode([hf_next_token])}'")
        print(f"   Our next token: {our_next_token} -> '{tokenizer.decode([our_next_token])}'")

    return are_close


def main():
    """Main function."""
    print("\n" + "="*70)
    print("PYTORCH MODEL WEIGHT LOADING TEST")
    print("="*70)
    print("\nThis script will:")
    print("  1. Load HuggingFace models from cache")
    print("  2. Create our PyTorch models")
    print("  3. Transfer weights from HF to PyTorch")
    print("  4. Verify outputs match")

    # Test Qwen3
    try:
        qwen3_passed = test_qwen3_weight_loading()
    except Exception as e:
        print(f"\n❌ Qwen3 test failed: {e}")
        import traceback
        traceback.print_exc()
        qwen3_passed = False

    # Test Llama
    try:
        llama_passed = test_llama_weight_loading()
    except Exception as e:
        print(f"\n❌ Llama test failed: {e}")
        import traceback
        traceback.print_exc()
        llama_passed = False

    # Summary
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Qwen3-4B:      {'✓ PASSED' if qwen3_passed else '✗ FAILED'}")
    print(f"Llama-3.2-3B:  {'✓ PASSED' if llama_passed else '✗ FAILED'}")

    if qwen3_passed and llama_passed:
        print("\n🎉 All tests passed! Our PyTorch models match HuggingFace outputs!")
        print("\nYou can now:")
        print("  - Use our PyTorch models for training")
        print("  - Add skip-layer connectors")
        print("  - Fine-tune with custom architectures")
    else:
        print("\n⚠️  Some tests failed. Debugging needed.")

    return qwen3_passed and llama_passed


if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
