#!/usr/bin/env python3
"""
Evaluate skip-layer connector models on benchmarks (perplexity, MMLU, GSM8K).

Usage:
    # Perplexity only (fast)
    python scripts/evaluate_benchmarks.py --checkpoint checkpoints/lora_gap2/final.pt --benchmark perplexity

    # MMLU evaluation (requires deepeval)
    python scripts/evaluate_benchmarks.py --checkpoint checkpoints/lora_gap2/final.pt --benchmark mmlu

    # GSM8K evaluation
    python scripts/evaluate_benchmarks.py --checkpoint checkpoints/lora_gap2/final.pt --benchmark gsm8k

    # All benchmarks
    python scripts/evaluate_benchmarks.py --checkpoint checkpoints/lora_gap2/final.pt --benchmark all
"""

import argparse
import json
import sys
from pathlib import Path
from typing import Dict, Any, Optional
import torch

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from transformers import AutoTokenizer

from src.models.config import Qwen3Config, LlamaConfig
from src.models.collaborative_skip import CollaborativeSkipQwen3ForCausalLM
from src.connectors.factory import create_connector
from src.config.schema import LoRAConnectorConfig, FFNConnectorConfig, TransformerConnectorConfig
from src.evaluation import compute_perplexity, evaluate_perplexity_on_dataset, BridgeLoRAModel
from src.evaluation.deepeval_wrapper import test_generation
from src.utils.device import get_device


def load_model_from_checkpoint(
    checkpoint_path: str,
    device: torch.device,
    model_name: str = "qwen3",
) -> tuple:
    """Load model and tokenizer from a checkpoint."""
    print(f"Loading checkpoint from: {checkpoint_path}")

    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # Get config from checkpoint - handle both dict and ExperimentConfig object
    config_obj = checkpoint.get("config", {})

    # Extract connector config - handle ExperimentConfig dataclass or dict
    if hasattr(config_obj, "connectors"):
        # ExperimentConfig object
        connector_config = config_obj.connectors
        connector_type = connector_config.type
        skip_distance = connector_config.skip_distance
        connector_cfg = connector_config.config  # This is the actual LoRAConnectorConfig etc
    elif isinstance(config_obj, dict):
        # Plain dict (older checkpoints)
        connector_config = config_obj.get("connectors", {})
        connector_type = connector_config.get("type", "lora")
        skip_distance = connector_config.get("skip_distance", 2)
        connector_cfg = connector_config.get("config", {})
    else:
        # Fallback defaults
        connector_type = "lora"
        skip_distance = 2
        connector_cfg = None

    # Create model config
    if model_name == "qwen3":
        model_config = Qwen3Config()
        tokenizer_name = "Qwen/Qwen3-4B"
    elif model_name == "llama":
        model_config = LlamaConfig()
        tokenizer_name = "meta-llama/Llama-3.2-3B"
    else:
        raise ValueError(f"Unknown model: {model_name}")

    hidden_size = model_config.hidden_size
    num_layers = model_config.num_hidden_layers

    # Create connector config - handle both dataclass and dict
    if connector_cfg is not None and hasattr(connector_cfg, "rank"):
        # Already a LoRAConnectorConfig object
        conn_config = connector_cfg
    elif connector_cfg is not None and hasattr(connector_cfg, "hidden_dim"):
        # Already an FFNConnectorConfig object
        conn_config = connector_cfg
    elif connector_cfg is not None and hasattr(connector_cfg, "num_heads"):
        # Already a TransformerConnectorConfig object
        conn_config = connector_cfg
    elif isinstance(connector_cfg, dict):
        # Dict format - create config
        if connector_type == "lora":
            conn_config = LoRAConnectorConfig(
                rank=connector_cfg.get("rank", 4),
                alpha=connector_cfg.get("alpha", 8.0),
                dropout=connector_cfg.get("dropout", 0.0),
            )
        elif connector_type == "ffn":
            conn_config = FFNConnectorConfig(
                hidden_dim=connector_cfg.get("hidden_dim", 640),
                activation=connector_cfg.get("activation", "silu"),
                use_glu=connector_cfg.get("use_glu", True),
                dropout=connector_cfg.get("dropout", 0.0),
                layer_norm=connector_cfg.get("layer_norm", True),
            )
        elif connector_type == "transformer":
            conn_config = TransformerConnectorConfig(
                num_heads=connector_cfg.get("num_heads", 8),
                head_dim=connector_cfg.get("head_dim", 64),
                has_ffn=connector_cfg.get("has_ffn", True),
                dropout=connector_cfg.get("dropout", 0.0),
            )
        else:
            raise ValueError(f"Unknown connector type: {connector_type}")
    else:
        # Fallback to defaults
        if connector_type == "lora":
            conn_config = LoRAConnectorConfig()
        elif connector_type == "ffn":
            conn_config = FFNConnectorConfig()
        elif connector_type == "transformer":
            conn_config = TransformerConnectorConfig()
        else:
            raise ValueError(f"Unknown connector type: {connector_type}")

    # Build skip mappings
    skip_mappings = []
    for source_idx in range(0, num_layers - skip_distance, skip_distance):
        target_idx = source_idx + skip_distance
        connector = create_connector(connector_type, hidden_size, conn_config)
        skip_mappings.append((source_idx, target_idx, connector))

    print(f"Created {len(skip_mappings)} {connector_type} connectors (skip_distance={skip_distance})")

    # Create model (without collaborative config to avoid any network simulation)
    model = CollaborativeSkipQwen3ForCausalLM(
        config=model_config,
        skip_mappings=skip_mappings,
    )

    # Explicitly disable network delay simulation for evaluation
    # This is CRITICAL - otherwise GSM8K will be extremely slow due to simulated latency
    print("Disabling network delay simulation for evaluation...")
    model.set_simulate_delays(False)

    # Load pretrained backbone weights
    print("Loading pretrained backbone weights...")
    from safetensors import safe_open
    from huggingface_hub import snapshot_download
    import glob
    import os

    hf_model_id = "Qwen/Qwen3-4B" if model_name == "qwen3" else "meta-llama/Llama-3.2-3B"
    model_path = snapshot_download(
        hf_model_id,
        local_files_only=True,
        allow_patterns=["*.safetensors", "*.json"],
    )
    safetensor_files = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))

    our_state_dict = {}
    for sf_file in safetensor_files:
        with safe_open(sf_file, framework="pt", device="cpu") as f:
            for key in f.keys():
                new_key = key[6:] if key.startswith("model.") else key
                our_state_dict[new_key] = f.get_tensor(key)

    model.model.load_state_dict(our_state_dict, strict=False)

    # Load connector weights from checkpoint
    print("Loading trained connector weights...")
    connector_state_dict = checkpoint.get("model_state_dict", {})
    # Filter for connector weights only
    connector_weights = {
        k: v for k, v in connector_state_dict.items()
        if "connector" in k.lower() or "lora" in k.lower()
    }

    if connector_weights:
        model.load_state_dict(connector_state_dict, strict=False)
        print(f"Loaded {len(connector_weights)} connector weight tensors")
    else:
        print("Warning: No connector weights found in checkpoint")

    model = model.to(device)
    model.eval()

    # Load tokenizer
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, trust_remote_code=True)

    return model, tokenizer


def evaluate_perplexity_benchmark(
    model: torch.nn.Module,
    tokenizer,
    device: torch.device,
    datasets: list = ["wikitext"],
    max_samples: int = 1024,
    batch_size: int = 8,
    use_skip: bool = True,
) -> Dict[str, Any]:
    """Evaluate perplexity on standard datasets."""
    results = {}

    for dataset_name in datasets:
        print(f"\nEvaluating perplexity on {dataset_name} (batch_size={batch_size})...")
        try:
            ppl_results = evaluate_perplexity_on_dataset(
                model=model,
                tokenizer=tokenizer,
                dataset_name=dataset_name,
                device=device,
                max_samples=max_samples,
                batch_size=batch_size,
                use_skip_connections=use_skip,
                verbose=True,
            )
            results[dataset_name] = ppl_results
            print(f"  Perplexity: {ppl_results['perplexity']:.2f}")
            print(f"  Loss: {ppl_results['loss']:.4f}")
        except Exception as e:
            print(f"  Error: {e}")
            results[dataset_name] = {"error": str(e)}

    return results


def evaluate_mmlu_benchmark(
    model: torch.nn.Module,
    tokenizer,
    device: torch.device,
    tasks: Optional[list] = None,
    n_shots: int = 5,
    use_skip: bool = True,
) -> Dict[str, Any]:
    """Evaluate on MMLU benchmark using DeepEval."""
    try:
        from deepeval.benchmarks import MMLU
        from deepeval.benchmarks.tasks import MMLUTask
    except ImportError:
        return {"error": "deepeval not installed. Run: pip install deepeval"}

    print("\nEvaluating on MMLU benchmark...")

    # Wrap model for DeepEval
    wrapped_model = BridgeLoRAModel(
        model=model,
        tokenizer=tokenizer,
        use_skip_connections=use_skip,
        max_new_tokens=10,  # MMLU only needs short answers
        temperature=0.0,  # Greedy for consistency
    )

    # Run generation test first to verify model is working
    test_generation(wrapped_model, num_tests=3)

    # Select tasks
    if tasks is None:
        # Quick validation set
        tasks = [
            MMLUTask.HIGH_SCHOOL_MATHEMATICS,
            MMLUTask.ELEMENTARY_MATHEMATICS,
            MMLUTask.ABSTRACT_ALGEBRA,
            MMLUTask.COLLEGE_MATHEMATICS,
        ]

    # Create and run benchmark
    benchmark = MMLU(tasks=tasks, n_shots=n_shots)

    try:
        benchmark.evaluate(model=wrapped_model)
        results = {
            "overall_score": benchmark.overall_score,
            "task_scores": {
                task.value: score
                for task, score in benchmark.task_scores.items()
            },
            "n_shots": n_shots,
        }
    except Exception as e:
        import traceback
        results = {"error": str(e), "traceback": traceback.format_exc()}

    return results


def evaluate_gsm8k_benchmark(
    model: torch.nn.Module,
    tokenizer,
    device: torch.device,
    n_problems: int = 10,
    use_skip: bool = True,
) -> Dict[str, Any]:
    """Evaluate on GSM8K benchmark using DeepEval."""
    try:
        from deepeval.benchmarks import GSM8K
    except ImportError:
        return {"error": "deepeval not installed. Run: pip install deepeval"}

    print("\nEvaluating on GSM8K benchmark...")

    # Wrap model for DeepEval
    wrapped_model = BridgeLoRAModel(
        model=model,
        tokenizer=tokenizer,
        use_skip_connections=use_skip,
        max_new_tokens=1024,
        temperature=0.0,
    )

    # Run generation test first to verify model is working
    test_generation(wrapped_model, num_tests=3)

    # Create and run benchmark
    benchmark = GSM8K(n_problems=n_problems)

    try:
        benchmark.evaluate(model=wrapped_model)
        results = {
            "overall_score": benchmark.overall_score,
            "n_problems": n_problems,
        }
    except Exception as e:
        import traceback
        results = {"error": str(e), "traceback": traceback.format_exc()}

    return results


def main():
    parser = argparse.ArgumentParser(description="Evaluate skip-layer connector models on benchmarks")
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default="perplexity",
        choices=["perplexity", "mmlu", "gsm8k", "all"],
        help="Benchmark to run",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen3",
        choices=["qwen3", "llama"],
        help="Base model type",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output JSON file for results",
    )
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="Evaluate without skip connections (baseline)",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=1024,
        help="Max samples for perplexity evaluation",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        help="Device to use (auto, cuda, cpu)",
    )
    parser.add_argument(
        "--mmlu-tasks",
        type=str,
        nargs="+",
        default=None,
        help="Specific MMLU tasks to evaluate (for sharding across GPUs)",
    )
    parser.add_argument(
        "--gsm8k-problems",
        type=int,
        default=10,
        help="Number of GSM8K problems to evaluate",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for perplexity evaluation (default: 16)",
    )
    args = parser.parse_args()

    # Setup device
    if args.device == "auto":
        device = get_device()
    else:
        device = torch.device(args.device)
    print(f"Using device: {device}")

    # Load model
    model, tokenizer = load_model_from_checkpoint(
        args.checkpoint,
        device,
        model_name=args.model,
    )

    use_skip = not args.no_skip
    print(f"Using skip connections: {use_skip}")

    # Run benchmarks
    all_results = {
        "checkpoint": args.checkpoint,
        "model": args.model,
        "use_skip_connections": use_skip,
    }

    benchmarks = [args.benchmark] if args.benchmark != "all" else ["perplexity", "mmlu", "gsm8k"]

    for benchmark in benchmarks:
        if benchmark == "perplexity":
            results = evaluate_perplexity_benchmark(
                model, tokenizer, device,
                datasets=["wikitext"],
                max_samples=args.max_samples,
                batch_size=args.batch_size,
                use_skip=use_skip,
            )
            all_results["perplexity"] = results

        elif benchmark == "mmlu":
            # Convert task names to MMLUTask enums if provided
            mmlu_tasks = None
            if args.mmlu_tasks:
                try:
                    from deepeval.benchmarks.tasks import MMLUTask
                    mmlu_tasks = [getattr(MMLUTask, t) for t in args.mmlu_tasks]
                except (ImportError, AttributeError) as e:
                    print(f"Warning: Could not parse MMLU tasks: {e}")

            results = evaluate_mmlu_benchmark(
                model, tokenizer, device,
                tasks=mmlu_tasks,
                use_skip=use_skip,
            )
            all_results["mmlu"] = results

        elif benchmark == "gsm8k":
            results = evaluate_gsm8k_benchmark(
                model, tokenizer, device,
                n_problems=args.gsm8k_problems,
                use_skip=use_skip,
            )
            all_results["gsm8k"] = results

    # Print summary
    print("\n" + "=" * 60)
    print("BENCHMARK RESULTS")
    print("=" * 60)
    print(json.dumps(all_results, indent=2))

    # Save results
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(all_results, f, indent=2)
        print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    main()
