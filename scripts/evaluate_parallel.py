#!/usr/bin/env python3
"""
Parallel evaluation of skip-layer connector models across multiple GPUs.

This script distributes evaluation tasks across available GPUs to maximize
throughput when evaluating on multiple benchmarks.

Usage:
    # Run all benchmarks in parallel across 8 GPUs
    python scripts/evaluate_parallel.py --checkpoint checkpoints/lora_gap2/final.pt --num-gpus 8

    # Run specific benchmarks
    python scripts/evaluate_parallel.py --checkpoint checkpoints/lora_gap2/final.pt --benchmarks perplexity mmlu

    # With MMLU task sharding (splits MMLU across multiple GPUs)
    python scripts/evaluate_parallel.py --checkpoint checkpoints/lora_gap2/final.pt --shard-mmlu
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Any, List, Optional
import time


@dataclass
class EvalTask:
    """Represents a single evaluation task."""
    name: str
    benchmark: str
    gpu_id: int
    extra_args: Dict[str, Any]
    output_file: str


# MMLU task categories for sharding
MMLU_TASK_GROUPS = {
    "stem": [
        "HIGH_SCHOOL_MATHEMATICS",
        "ELEMENTARY_MATHEMATICS",
        "ABSTRACT_ALGEBRA",
        "COLLEGE_MATHEMATICS",
        "HIGH_SCHOOL_PHYSICS",
        "COLLEGE_PHYSICS",
        "HIGH_SCHOOL_CHEMISTRY",
        "COLLEGE_CHEMISTRY",
        "HIGH_SCHOOL_BIOLOGY",
        "COLLEGE_BIOLOGY",
        "HIGH_SCHOOL_COMPUTER_SCIENCE",
        "COLLEGE_COMPUTER_SCIENCE",
        "MACHINE_LEARNING",
    ],
    "humanities": [
        "HIGH_SCHOOL_EUROPEAN_HISTORY",
        "HIGH_SCHOOL_US_HISTORY",
        "HIGH_SCHOOL_WORLD_HISTORY",
        "PHILOSOPHY",
        "PREHISTORY",
        "LOGICAL_FALLACIES",
        "MORAL_SCENARIOS",
        "MORAL_DISPUTES",
    ],
    "social_sciences": [
        "HIGH_SCHOOL_PSYCHOLOGY",
        "PROFESSIONAL_PSYCHOLOGY",
        "HIGH_SCHOOL_MACROECONOMICS",
        "HIGH_SCHOOL_MICROECONOMICS",
        "ECONOMETRICS",
        "HIGH_SCHOOL_GEOGRAPHY",
        "HIGH_SCHOOL_GOVERNMENT_AND_POLITICS",
        "US_FOREIGN_POLICY",
        "SOCIOLOGY",
    ],
    "other": [
        "PROFESSIONAL_LAW",
        "PROFESSIONAL_MEDICINE",
        "CLINICAL_KNOWLEDGE",
        "MEDICAL_GENETICS",
        "ANATOMY",
        "NUTRITION",
        "VIROLOGY",
        "PROFESSIONAL_ACCOUNTING",
        "BUSINESS_ETHICS",
        "MANAGEMENT",
        "MARKETING",
        "GLOBAL_FACTS",
        "MISCELLANEOUS",
    ],
}


def get_available_gpus() -> List[int]:
    """Detect available CUDA GPUs."""
    try:
        import torch
        if torch.cuda.is_available():
            return list(range(torch.cuda.device_count()))
    except ImportError:
        pass

    # Fallback: check CUDA_VISIBLE_DEVICES
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if visible:
        return list(range(len(visible.split(","))))

    return [0]  # Default to single GPU


def run_single_eval(task: EvalTask, checkpoint: str, model: str, script_dir: Path) -> Dict[str, Any]:
    """Run a single evaluation task on a specific GPU."""
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(task.gpu_id)

    # Build command
    cmd = [
        sys.executable,
        str(script_dir / "evaluate_benchmarks.py"),
        "--checkpoint", checkpoint,
        "--benchmark", task.benchmark,
        "--model", model,
        "--output", task.output_file,
        "--device", "cuda",
    ]

    # Add extra arguments
    for key, value in task.extra_args.items():
        if isinstance(value, bool):
            if value:
                cmd.append(f"--{key}")
        elif isinstance(value, list):
            cmd.append(f"--{key}")
            cmd.extend([str(v) for v in value])
        else:
            cmd.extend([f"--{key}", str(value)])

    start_time = time.time()
    print(f"[GPU {task.gpu_id}] Starting {task.name}...")

    try:
        result = subprocess.run(
            cmd,
            env=env,
            capture_output=True,
            text=True,
            timeout=7200,  # 2 hour timeout
        )

        elapsed = time.time() - start_time

        if result.returncode != 0:
            print(f"[GPU {task.gpu_id}] {task.name} FAILED ({elapsed:.1f}s)")
            print(f"  stderr: {result.stderr[:500]}")
            return {
                "task": task.name,
                "gpu": task.gpu_id,
                "status": "failed",
                "error": result.stderr,
                "elapsed_seconds": elapsed,
            }

        print(f"[GPU {task.gpu_id}] {task.name} completed ({elapsed:.1f}s)")

        # Load results from output file
        if os.path.exists(task.output_file):
            with open(task.output_file) as f:
                results = json.load(f)
            results["elapsed_seconds"] = elapsed
            results["gpu"] = task.gpu_id
            return results
        else:
            return {
                "task": task.name,
                "gpu": task.gpu_id,
                "status": "completed",
                "elapsed_seconds": elapsed,
                "warning": "No output file generated",
            }

    except subprocess.TimeoutExpired:
        print(f"[GPU {task.gpu_id}] {task.name} TIMEOUT")
        return {
            "task": task.name,
            "gpu": task.gpu_id,
            "status": "timeout",
            "elapsed_seconds": 7200,
        }
    except Exception as e:
        print(f"[GPU {task.gpu_id}] {task.name} ERROR: {e}")
        return {
            "task": task.name,
            "gpu": task.gpu_id,
            "status": "error",
            "error": str(e),
        }


def create_eval_tasks(
    benchmarks: List[str],
    num_gpus: int,
    shard_mmlu: bool,
    temp_dir: str,
    max_samples: int,
    batch_size: int = 8,
    no_skip: bool = False,
) -> List[EvalTask]:
    """Create evaluation tasks distributed across GPUs."""
    tasks = []
    gpu_idx = 0

    # Base extra args that apply to all tasks
    base_args = {}
    if no_skip:
        base_args["no-skip"] = True

    for benchmark in benchmarks:
        if benchmark == "mmlu" and shard_mmlu and num_gpus > len(benchmarks):
            # Shard MMLU across multiple GPUs
            for group_name, task_list in MMLU_TASK_GROUPS.items():
                extra_args = {**base_args, "mmlu-tasks": task_list}
                tasks.append(EvalTask(
                    name=f"mmlu_{group_name}",
                    benchmark="mmlu",
                    gpu_id=gpu_idx % num_gpus,
                    extra_args=extra_args,
                    output_file=os.path.join(temp_dir, f"mmlu_{group_name}.json"),
                ))
                gpu_idx += 1
        elif benchmark == "perplexity":
            # Can shard perplexity by dataset if needed
            extra_args = {**base_args, "max-samples": max_samples, "batch-size": batch_size}
            tasks.append(EvalTask(
                name="perplexity_wikitext",
                benchmark="perplexity",
                gpu_id=gpu_idx % num_gpus,
                extra_args=extra_args,
                output_file=os.path.join(temp_dir, "perplexity_wikitext.json"),
            ))
            gpu_idx += 1
        else:
            tasks.append(EvalTask(
                name=benchmark,
                benchmark=benchmark,
                gpu_id=gpu_idx % num_gpus,
                extra_args=base_args.copy(),
                output_file=os.path.join(temp_dir, f"{benchmark}.json"),
            ))
            gpu_idx += 1

    return tasks


def aggregate_results(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Aggregate results from multiple evaluation tasks."""
    aggregated = {
        "benchmarks": {},
        "summary": {
            "total_tasks": len(results),
            "successful": 0,
            "failed": 0,
            "total_time_seconds": 0,
        },
    }

    mmlu_results = []

    for result in results:
        task_name = result.get("task", "unknown")
        elapsed = result.get("elapsed_seconds", 0)
        aggregated["summary"]["total_time_seconds"] += elapsed

        if result.get("status") in ["failed", "timeout", "error"]:
            aggregated["summary"]["failed"] += 1
            aggregated["benchmarks"][task_name] = {"error": result.get("error", "Unknown error")}
            continue

        aggregated["summary"]["successful"] += 1

        # Handle MMLU shards
        if task_name.startswith("mmlu_"):
            mmlu_results.append(result)
        else:
            # Copy benchmark results
            for key in ["perplexity", "gsm8k"]:
                if key in result:
                    aggregated["benchmarks"][key] = result[key]

    # Aggregate MMLU results
    if mmlu_results:
        mmlu_aggregated = {
            "task_scores": {},
            "shard_scores": {},
        }
        total_score = 0
        total_tasks = 0

        for shard in mmlu_results:
            shard_name = shard.get("task", "unknown")
            if "mmlu" in shard:
                mmlu_data = shard["mmlu"]
                if "task_scores" in mmlu_data:
                    mmlu_aggregated["task_scores"].update(mmlu_data["task_scores"])
                if "overall_score" in mmlu_data:
                    mmlu_aggregated["shard_scores"][shard_name] = mmlu_data["overall_score"]
                    total_score += mmlu_data["overall_score"]
                    total_tasks += 1

        if total_tasks > 0:
            mmlu_aggregated["overall_score"] = total_score / total_tasks

        aggregated["benchmarks"]["mmlu"] = mmlu_aggregated

    return aggregated


def main():
    parser = argparse.ArgumentParser(
        description="Parallel evaluation across multiple GPUs"
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to model checkpoint",
    )
    parser.add_argument(
        "--benchmarks",
        type=str,
        nargs="+",
        default=["perplexity", "mmlu", "gsm8k"],
        choices=["perplexity", "mmlu", "gsm8k"],
        help="Benchmarks to run",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="qwen3",
        choices=["qwen3", "llama"],
        help="Base model type",
    )
    parser.add_argument(
        "--num-gpus",
        type=int,
        default=None,
        help="Number of GPUs to use (default: auto-detect)",
    )
    parser.add_argument(
        "--shard-mmlu",
        action="store_true",
        help="Shard MMLU tasks across multiple GPUs",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="eval_results.json",
        help="Output JSON file for aggregated results",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=1024,
        help="Max samples for perplexity evaluation",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=None,
        help="Max parallel workers (default: num_gpus)",
    )
    parser.add_argument(
        "--no-skip",
        action="store_true",
        help="Evaluate without skip connections (baseline)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Batch size for perplexity evaluation (default: 16)",
    )
    args = parser.parse_args()

    # Detect GPUs
    available_gpus = get_available_gpus()
    num_gpus = args.num_gpus or len(available_gpus)
    num_gpus = min(num_gpus, len(available_gpus))

    print(f"Using {num_gpus} GPUs: {available_gpus[:num_gpus]}")
    print(f"Benchmarks: {args.benchmarks}")
    print(f"Checkpoint: {args.checkpoint}")
    print()

    # Get script directory
    script_dir = Path(__file__).parent

    # Create temp directory for intermediate results
    with tempfile.TemporaryDirectory() as temp_dir:
        # Create tasks
        tasks = create_eval_tasks(
            benchmarks=args.benchmarks,
            num_gpus=num_gpus,
            shard_mmlu=args.shard_mmlu,
            temp_dir=temp_dir,
            max_samples=args.max_samples,
            batch_size=args.batch_size,
            no_skip=args.no_skip,
        )

        print(f"Created {len(tasks)} evaluation tasks:")
        for task in tasks:
            print(f"  - {task.name} -> GPU {task.gpu_id}")
        print()

        # Run tasks in parallel
        max_workers = args.max_workers or min(num_gpus, len(tasks))
        results = []

        start_time = time.time()

        with ProcessPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    run_single_eval,
                    task,
                    args.checkpoint,
                    args.model,
                    script_dir,
                ): task
                for task in tasks
            }

            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                    result["task"] = task.name
                    results.append(result)
                except Exception as e:
                    print(f"Task {task.name} raised exception: {e}")
                    results.append({
                        "task": task.name,
                        "status": "exception",
                        "error": str(e),
                    })

        total_time = time.time() - start_time

        # Aggregate results
        aggregated = aggregate_results(results)
        aggregated["checkpoint"] = args.checkpoint
        aggregated["model"] = args.model
        aggregated["num_gpus"] = num_gpus
        aggregated["summary"]["wall_time_seconds"] = total_time

        # Print summary
        print()
        print("=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        print(f"Total wall time: {total_time:.1f}s")
        print(f"Tasks: {aggregated['summary']['successful']}/{aggregated['summary']['total_tasks']} successful")
        print()

        for benchmark, data in aggregated["benchmarks"].items():
            print(f"{benchmark}:")
            if "error" in data:
                print(f"  ERROR: {data['error'][:100]}")
            elif benchmark == "perplexity":
                if "wikitext" in data:
                    print(f"  WikiText perplexity: {data['wikitext'].get('perplexity', 'N/A'):.2f}")
                elif "perplexity" in data:
                    print(f"  Perplexity: {data['perplexity']:.2f}")
            elif benchmark == "mmlu":
                print(f"  Overall score: {data.get('overall_score', 'N/A')}")
                if "shard_scores" in data:
                    for shard, score in data["shard_scores"].items():
                        print(f"    {shard}: {score:.3f}")
            elif benchmark == "gsm8k":
                print(f"  Overall score: {data.get('overall_score', 'N/A')}")
            print()

        # Save results
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(aggregated, f, indent=2)
        print(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
