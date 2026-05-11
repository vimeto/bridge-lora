"""Edge device simulation with network latency for collaborative inference."""

import random
import time
import threading
from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Any
from queue import Queue
import torch
import torch.nn as nn


@dataclass
class NetworkConfig:
    """Configuration for network simulation."""
    min_latency_ms: float = 10.0  # Minimum network latency in milliseconds
    max_latency_ms: float = 100.0  # Maximum network latency in milliseconds
    bandwidth_mbps: float = 100.0  # Simulated bandwidth in Mbps
    jitter_factor: float = 0.1  # Random jitter as fraction of latency
    packet_loss_rate: float = 0.0  # Probability of packet loss (0-1)
    simulate_delays: bool = True  # Whether to actually sleep (False for fast training)

    def sample_latency(self) -> float:
        """Sample a random latency from the configured range."""
        base_latency = random.uniform(self.min_latency_ms, self.max_latency_ms)
        jitter = random.uniform(-self.jitter_factor, self.jitter_factor) * base_latency
        return max(0.0, base_latency + jitter)

    def compute_transfer_time_ms(self, tensor_bytes: int) -> float:
        """Compute transfer time for a tensor based on bandwidth."""
        # Convert bandwidth to bytes per millisecond
        bytes_per_ms = (self.bandwidth_mbps * 1e6 / 8) / 1000
        return tensor_bytes / bytes_per_ms


@dataclass
class TransferStats:
    """Statistics for a single activation transfer."""
    source_device: int
    target_device: int
    tensor_bytes: int
    latency_ms: float
    transfer_time_ms: float
    total_time_ms: float
    timestamp: float = field(default_factory=time.time)


class SimulatedEdgeDevice:
    """
    Represents a simulated edge device that runs connector computations.

    The edge device:
    - Receives activations from the backbone (with simulated network delay)
    - Runs the connector forward/backward pass locally
    - Sends results back (with simulated network delay)
    """

    def __init__(
        self,
        device_id: int,
        connector: nn.Module,
        source_layer: int,
        target_layer: int,
        network_config: Optional[NetworkConfig] = None,
        compute_device: str = "cpu",
    ):
        """
        Initialize a simulated edge device.

        Args:
            device_id: Unique identifier for this edge device
            connector: The connector module (LoRA, FFN, etc.) to run on this device
            source_layer: The layer index this connector reads from
            target_layer: The layer index this connector writes to
            network_config: Network simulation configuration
            compute_device: Device to run computations on ("cpu" or "cuda:N").
                           Note: This is now ignored - connectors stay on the device
                           they're moved to via model.to(device). This parameter is
                           kept for backwards compatibility.
        """
        self.device_id = device_id
        self.connector = connector
        self.source_layer = source_layer
        self.target_layer = target_layer
        self.network_config = network_config or NetworkConfig()
        # Note: We no longer move the connector here. The connector should be
        # registered in the parent model's nn.ModuleList and will be moved
        # when model.to(device) is called. This ensures the connector stays
        # on the same device as the rest of the model.
        self.compute_device = None  # Will be inferred from connector's device

        # Statistics tracking
        self.transfer_stats: List[TransferStats] = []
        self.total_compute_time_ms: float = 0.0
        self.total_network_time_ms: float = 0.0

    def _simulate_network_delay(self, tensor: torch.Tensor, direction: str = "send") -> Tuple[float, float]:
        """
        Simulate network delay for transferring a tensor.

        Args:
            tensor: The tensor being transferred
            direction: "send" (to edge) or "receive" (from edge)

        Returns:
            Tuple of (latency_ms, transfer_time_ms)
        """
        # Calculate tensor size in bytes
        tensor_bytes = tensor.numel() * tensor.element_size()

        # Sample latency and compute transfer time
        latency_ms = self.network_config.sample_latency()
        transfer_time_ms = self.network_config.compute_transfer_time_ms(tensor_bytes)

        # Total delay
        total_delay_ms = latency_ms + transfer_time_ms

        # Actually sleep to simulate the delay (only if enabled)
        # Disabling this significantly speeds up training while still tracking metrics
        if self.network_config.simulate_delays:
            time.sleep(total_delay_ms / 1000.0)

        return latency_ms, transfer_time_ms

    def forward(self, activations: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Process activations through the connector with simulated network delays.

        Args:
            activations: Input activations from the backbone

        Returns:
            Tuple of (output_activations, timing_stats)
        """
        timing = {}

        # Simulate receiving activations from backbone
        recv_latency, recv_transfer = self._simulate_network_delay(activations, "receive")
        timing["recv_latency_ms"] = recv_latency
        timing["recv_transfer_ms"] = recv_transfer

        # Get the device the connector is on (inferred from its parameters)
        # This ensures activations are on the same device as the connector
        connector_device = next(self.connector.parameters()).device

        # Move activations to connector's device if needed
        edge_activations = activations.to(connector_device)

        # Run connector computation
        compute_start = time.time()
        output = self.connector(edge_activations)
        compute_time_ms = (time.time() - compute_start) * 1000
        timing["compute_ms"] = compute_time_ms
        self.total_compute_time_ms += compute_time_ms

        # Simulate sending results back
        send_latency, send_transfer = self._simulate_network_delay(output, "send")
        timing["send_latency_ms"] = send_latency
        timing["send_transfer_ms"] = send_transfer

        # Track network time
        total_network_ms = recv_latency + recv_transfer + send_latency + send_transfer
        timing["total_network_ms"] = total_network_ms
        timing["total_time_ms"] = total_network_ms + compute_time_ms
        self.total_network_time_ms += total_network_ms

        # Record transfer stats
        tensor_bytes = activations.numel() * activations.element_size()
        self.transfer_stats.append(TransferStats(
            source_device=0,  # Backbone
            target_device=self.device_id,
            tensor_bytes=tensor_bytes * 2,  # Round trip
            latency_ms=recv_latency + send_latency,
            transfer_time_ms=recv_transfer + send_transfer,
            total_time_ms=timing["total_time_ms"],
        ))

        # Move output back to original device
        return output.to(activations.device), timing

    def get_stats(self) -> Dict[str, Any]:
        """Get accumulated statistics for this edge device."""
        return {
            "device_id": self.device_id,
            "source_layer": self.source_layer,
            "target_layer": self.target_layer,
            "total_compute_time_ms": self.total_compute_time_ms,
            "total_network_time_ms": self.total_network_time_ms,
            "num_transfers": len(self.transfer_stats),
            "avg_transfer_time_ms": (
                sum(s.total_time_ms for s in self.transfer_stats) / len(self.transfer_stats)
                if self.transfer_stats else 0.0
            ),
        }

    def reset_stats(self):
        """Reset accumulated statistics."""
        self.transfer_stats = []
        self.total_compute_time_ms = 0.0
        self.total_network_time_ms = 0.0

    def set_simulate_delays(self, enabled: bool):
        """Enable or disable actual time.sleep() delays."""
        self.network_config.simulate_delays = enabled


class EdgeDeviceSimulator:
    """
    Manages multiple simulated edge devices for collaborative inference.

    This simulator:
    - Creates edge devices for each connector
    - Routes activations to appropriate edge devices
    - Tracks overall communication statistics
    - Supports both synchronous and asynchronous operation
    """

    def __init__(
        self,
        network_config: Optional[NetworkConfig] = None,
        async_mode: bool = False,
    ):
        """
        Initialize the edge device simulator.

        Args:
            network_config: Default network configuration for all devices
            async_mode: If True, edge devices process in parallel (not implemented yet)
        """
        self.network_config = network_config or NetworkConfig()
        self.async_mode = async_mode
        self.edge_devices: Dict[int, SimulatedEdgeDevice] = {}
        self._next_device_id = 1

    def create_edge_device(
        self,
        connector: nn.Module,
        source_layer: int,
        target_layer: int,
        network_config: Optional[NetworkConfig] = None,
        compute_device: str = "cpu",
    ) -> SimulatedEdgeDevice:
        """
        Create a new simulated edge device.

        Args:
            connector: The connector module to run on this device
            source_layer: The layer index this connector reads from
            target_layer: The layer index this connector writes to
            network_config: Network config (uses default if None)
            compute_device: Device for computations

        Returns:
            The created SimulatedEdgeDevice
        """
        device_id = self._next_device_id
        self._next_device_id += 1

        edge_device = SimulatedEdgeDevice(
            device_id=device_id,
            connector=connector,
            source_layer=source_layer,
            target_layer=target_layer,
            network_config=network_config or self.network_config,
            compute_device=compute_device,
        )

        self.edge_devices[device_id] = edge_device
        return edge_device

    def get_device_for_layer(self, source_layer: int) -> Optional[SimulatedEdgeDevice]:
        """Get the edge device responsible for a given source layer."""
        for device in self.edge_devices.values():
            if device.source_layer == source_layer:
                return device
        return None

    def get_all_stats(self) -> Dict[str, Any]:
        """Get aggregated statistics from all edge devices."""
        total_compute_ms = sum(d.total_compute_time_ms for d in self.edge_devices.values())
        total_network_ms = sum(d.total_network_time_ms for d in self.edge_devices.values())
        total_transfers = sum(len(d.transfer_stats) for d in self.edge_devices.values())

        return {
            "num_edge_devices": len(self.edge_devices),
            "total_compute_time_ms": total_compute_ms,
            "total_network_time_ms": total_network_ms,
            "total_transfers": total_transfers,
            "network_overhead_ratio": (
                total_network_ms / (total_compute_ms + total_network_ms)
                if (total_compute_ms + total_network_ms) > 0 else 0.0
            ),
            "per_device_stats": {
                device_id: device.get_stats()
                for device_id, device in self.edge_devices.items()
            },
        }

    def reset_all_stats(self):
        """Reset statistics for all edge devices."""
        for device in self.edge_devices.values():
            device.reset_stats()

    def get_trainable_parameters(self) -> Dict[str, int]:
        """Get trainable parameter counts across all edge devices."""
        trainable = 0
        frozen = 0

        for device in self.edge_devices.values():
            for p in device.connector.parameters():
                if p.requires_grad:
                    trainable += p.numel()
                else:
                    frozen += p.numel()

        total = trainable + frozen
        return {
            "trainable": trainable,
            "frozen": frozen,
            "total": total,
            "trainable_pct": 100.0 * trainable / total if total > 0 else 0.0,
        }

    def set_simulate_delays(self, enabled: bool):
        """Enable or disable actual time.sleep() delays for all edge devices."""
        for device in self.edge_devices.values():
            device.set_simulate_delays(enabled)
