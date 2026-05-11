"""Communication tracking and metrics for collaborative inference."""

import time
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional
from collections import defaultdict
import json


@dataclass
class CommunicationStats:
    """Statistics for communication between backbone and edge devices."""
    # Per-step stats
    step_network_time_ms: float = 0.0
    step_compute_time_ms: float = 0.0
    step_total_time_ms: float = 0.0
    step_bytes_transferred: int = 0
    step_num_transfers: int = 0

    # Cumulative stats
    total_network_time_ms: float = 0.0
    total_compute_time_ms: float = 0.0
    total_bytes_transferred: int = 0
    total_num_transfers: int = 0
    total_steps: int = 0

    # Latency distribution
    latency_samples: List[float] = field(default_factory=list)

    def record_transfer(
        self,
        network_time_ms: float,
        compute_time_ms: float,
        bytes_transferred: int,
    ):
        """Record a single transfer."""
        self.step_network_time_ms += network_time_ms
        self.step_compute_time_ms += compute_time_ms
        self.step_total_time_ms += network_time_ms + compute_time_ms
        self.step_bytes_transferred += bytes_transferred
        self.step_num_transfers += 1
        self.latency_samples.append(network_time_ms)

    def end_step(self):
        """End the current step and accumulate stats."""
        self.total_network_time_ms += self.step_network_time_ms
        self.total_compute_time_ms += self.step_compute_time_ms
        self.total_bytes_transferred += self.step_bytes_transferred
        self.total_num_transfers += self.step_num_transfers
        self.total_steps += 1

        # Reset step stats
        self.step_network_time_ms = 0.0
        self.step_compute_time_ms = 0.0
        self.step_total_time_ms = 0.0
        self.step_bytes_transferred = 0
        self.step_num_transfers = 0

    def get_summary(self) -> Dict[str, Any]:
        """Get summary statistics."""
        avg_network_per_step = (
            self.total_network_time_ms / self.total_steps
            if self.total_steps > 0 else 0.0
        )
        avg_compute_per_step = (
            self.total_compute_time_ms / self.total_steps
            if self.total_steps > 0 else 0.0
        )
        network_overhead_ratio = (
            self.total_network_time_ms / (self.total_network_time_ms + self.total_compute_time_ms)
            if (self.total_network_time_ms + self.total_compute_time_ms) > 0 else 0.0
        )

        # Latency percentiles
        sorted_latencies = sorted(self.latency_samples) if self.latency_samples else [0.0]
        p50_idx = len(sorted_latencies) // 2
        p95_idx = int(len(sorted_latencies) * 0.95)
        p99_idx = int(len(sorted_latencies) * 0.99)

        return {
            "total_steps": self.total_steps,
            "total_network_time_ms": self.total_network_time_ms,
            "total_compute_time_ms": self.total_compute_time_ms,
            "total_bytes_transferred": self.total_bytes_transferred,
            "total_bytes_transferred_gb": self.total_bytes_transferred / (1024**3),
            "total_num_transfers": self.total_num_transfers,
            "avg_network_time_per_step_ms": avg_network_per_step,
            "avg_compute_time_per_step_ms": avg_compute_per_step,
            "network_overhead_ratio": network_overhead_ratio,
            "latency_p50_ms": sorted_latencies[p50_idx] if sorted_latencies else 0.0,
            "latency_p95_ms": sorted_latencies[p95_idx] if len(sorted_latencies) > p95_idx else sorted_latencies[-1],
            "latency_p99_ms": sorted_latencies[p99_idx] if len(sorted_latencies) > p99_idx else sorted_latencies[-1],
            "avg_latency_ms": sum(sorted_latencies) / len(sorted_latencies) if sorted_latencies else 0.0,
        }

    def reset(self):
        """Reset all statistics."""
        self.step_network_time_ms = 0.0
        self.step_compute_time_ms = 0.0
        self.step_total_time_ms = 0.0
        self.step_bytes_transferred = 0
        self.step_num_transfers = 0
        self.total_network_time_ms = 0.0
        self.total_compute_time_ms = 0.0
        self.total_bytes_transferred = 0
        self.total_num_transfers = 0
        self.total_steps = 0
        self.latency_samples = []


class CommunicationTracker:
    """
    Tracks communication metrics across the entire training run.

    This tracker provides:
    - Per-step communication statistics
    - Per-device communication breakdown
    - WandB-compatible logging format
    """

    def __init__(self):
        """Initialize the communication tracker."""
        self.stats = CommunicationStats()
        self.per_device_stats: Dict[int, CommunicationStats] = defaultdict(CommunicationStats)
        self.step_timings: List[Dict[str, float]] = []
        self._current_step_start: Optional[float] = None

    def start_step(self):
        """Mark the start of a training step."""
        self._current_step_start = time.time()

    def record_edge_transfer(
        self,
        device_id: int,
        timing: Dict[str, float],
        tensor_bytes: int,
    ):
        """
        Record an edge device transfer.

        Args:
            device_id: The edge device ID
            timing: Timing dict from edge device forward pass
            tensor_bytes: Number of bytes transferred
        """
        network_time = timing.get("total_network_ms", 0.0)
        compute_time = timing.get("compute_ms", 0.0)

        # Record in global stats
        self.stats.record_transfer(network_time, compute_time, tensor_bytes)

        # Record in per-device stats
        self.per_device_stats[device_id].record_transfer(
            network_time, compute_time, tensor_bytes
        )

    def end_step(self) -> Dict[str, float]:
        """
        End the current step and return step-level metrics.

        Returns:
            Dictionary of step-level metrics for logging
        """
        # Calculate total step time
        step_wall_time = 0.0
        if self._current_step_start is not None:
            step_wall_time = (time.time() - self._current_step_start) * 1000

        # Get step-level metrics before resetting
        step_metrics = {
            "collab/step_network_time_ms": self.stats.step_network_time_ms,
            "collab/step_compute_time_ms": self.stats.step_compute_time_ms,
            "collab/step_total_edge_time_ms": self.stats.step_total_time_ms,
            "collab/step_bytes_transferred": self.stats.step_bytes_transferred,
            "collab/step_num_transfers": self.stats.step_num_transfers,
            "collab/step_wall_time_ms": step_wall_time,
        }

        # Calculate overhead ratio for this step
        if step_wall_time > 0:
            step_metrics["collab/step_network_overhead_ratio"] = (
                self.stats.step_network_time_ms / step_wall_time
            )

        # Store for later analysis
        self.step_timings.append(step_metrics)

        # End step in stats (accumulates to totals)
        self.stats.end_step()
        for device_stats in self.per_device_stats.values():
            device_stats.end_step()

        self._current_step_start = None
        return step_metrics

    def get_wandb_metrics(self) -> Dict[str, float]:
        """Get metrics formatted for WandB logging."""
        summary = self.stats.get_summary()
        return {
            "collab/total_network_time_ms": summary["total_network_time_ms"],
            "collab/total_compute_time_ms": summary["total_compute_time_ms"],
            "collab/total_bytes_transferred_gb": summary["total_bytes_transferred_gb"],
            "collab/network_overhead_ratio": summary["network_overhead_ratio"],
            "collab/avg_network_time_per_step_ms": summary["avg_network_time_per_step_ms"],
            "collab/avg_compute_time_per_step_ms": summary["avg_compute_time_per_step_ms"],
            "collab/latency_p50_ms": summary["latency_p50_ms"],
            "collab/latency_p95_ms": summary["latency_p95_ms"],
            "collab/latency_p99_ms": summary["latency_p99_ms"],
        }

    def get_per_device_metrics(self) -> Dict[str, Dict[str, Any]]:
        """Get per-device breakdown of metrics."""
        return {
            f"device_{device_id}": stats.get_summary()
            for device_id, stats in self.per_device_stats.items()
        }

    def get_full_report(self) -> Dict[str, Any]:
        """Get a complete report of all communication metrics."""
        return {
            "summary": self.stats.get_summary(),
            "per_device": self.get_per_device_metrics(),
            "num_steps_recorded": len(self.step_timings),
        }

    def save_report(self, path: str):
        """Save the full report to a JSON file."""
        report = self.get_full_report()
        with open(path, "w") as f:
            json.dump(report, f, indent=2)

    def reset(self):
        """Reset all tracked statistics."""
        self.stats.reset()
        self.per_device_stats.clear()
        self.step_timings = []
        self._current_step_start = None
