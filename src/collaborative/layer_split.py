"""Layer splitting logic for collaborative inference.

This module provides infrastructure for splitting model layers between
server (backbone) and edge (connectors) devices. It supports two modes:

1. Simulated mode: Uses time.sleep() to simulate network delays
2. Distributed mode: Uses real TCP communication between processes
"""

from dataclasses import dataclass, field
from typing import Optional, Dict, List, Tuple, Any, Union
from enum import Enum
import torch
import torch.nn as nn

from .edge_simulator import EdgeDeviceSimulator, SimulatedEdgeDevice, NetworkConfig
from .tcp_communication import TCPConfig, TCPEdgeDevice


class SplitStrategy(str, Enum):
    """Strategy for splitting layers across devices."""
    CONNECTOR_ONLY = "connector_only"  # Only connectors on edge, backbone on main GPU
    LAYER_SPLIT = "layer_split"  # Split transformer layers across devices
    PIPELINE = "pipeline"  # Pipeline parallelism simulation


@dataclass
class LayerSplitConfig:
    """Configuration for layer splitting in collaborative inference."""
    strategy: SplitStrategy = SplitStrategy.CONNECTOR_ONLY
    num_edge_devices: int = 1  # Number of simulated edge devices
    edge_compute_device: str = "cpu"  # Device for edge computations

    # Network simulation
    min_latency_ms: float = 10.0
    max_latency_ms: float = 100.0
    bandwidth_mbps: float = 100.0
    jitter_factor: float = 0.1
    packet_loss_rate: float = 0.0

    # For layer_split strategy
    layers_per_device: Optional[int] = None  # Layers to assign to each edge device

    def get_network_config(self) -> NetworkConfig:
        """Create NetworkConfig from this config."""
        return NetworkConfig(
            min_latency_ms=self.min_latency_ms,
            max_latency_ms=self.max_latency_ms,
            bandwidth_mbps=self.bandwidth_mbps,
            jitter_factor=self.jitter_factor,
            packet_loss_rate=self.packet_loss_rate,
        )


class LayerSplitter:
    """
    Manages the splitting of model layers across simulated edge devices.

    The backbone (non-trainable transformer layers) runs on the main GPU,
    while connectors run on simulated edge devices with network delays.
    """

    def __init__(self, config: LayerSplitConfig):
        """
        Initialize the layer splitter.

        Args:
            config: Configuration for layer splitting
        """
        self.config = config
        self.network_config = config.get_network_config()
        self.simulator = EdgeDeviceSimulator(
            network_config=self.network_config,
            async_mode=False,
        )

        # Mapping from source layer to edge device
        self.layer_to_device: Dict[int, SimulatedEdgeDevice] = {}

        # Track which layers have connectors
        self.connector_layers: List[int] = []

    def setup_connectors(
        self,
        skip_mappings: List[Tuple[int, int, nn.Module]],
        distribute_across_devices: bool = True,
    ) -> Dict[int, SimulatedEdgeDevice]:
        """
        Set up edge devices for the given skip connectors.

        Args:
            skip_mappings: List of (source_layer, target_layer, connector) tuples
            distribute_across_devices: If True, distribute connectors across multiple
                                       simulated devices; if False, use one device per connector

        Returns:
            Mapping from source layer to edge device
        """
        if not skip_mappings:
            return {}

        self.connector_layers = sorted([s for s, _, _ in skip_mappings])
        num_connectors = len(skip_mappings)

        if distribute_across_devices and self.config.num_edge_devices > 1:
            # Distribute connectors across multiple edge devices
            connectors_per_device = max(1, num_connectors // self.config.num_edge_devices)

            for i, (source_layer, target_layer, connector) in enumerate(skip_mappings):
                # Determine which device this connector goes to
                device_idx = min(i // connectors_per_device, self.config.num_edge_devices - 1)

                # Create edge device for this connector
                edge_device = self.simulator.create_edge_device(
                    connector=connector,
                    source_layer=source_layer,
                    target_layer=target_layer,
                    compute_device=self.config.edge_compute_device,
                )
                self.layer_to_device[source_layer] = edge_device
        else:
            # One edge device per connector (simulates individual edge devices)
            for source_layer, target_layer, connector in skip_mappings:
                edge_device = self.simulator.create_edge_device(
                    connector=connector,
                    source_layer=source_layer,
                    target_layer=target_layer,
                    compute_device=self.config.edge_compute_device,
                )
                self.layer_to_device[source_layer] = edge_device

        return self.layer_to_device

    def process_connector(
        self,
        source_layer: int,
        activations: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Process activations through the connector on the appropriate edge device.

        Args:
            source_layer: The layer index the activations come from
            activations: The input activations

        Returns:
            Tuple of (output_activations, timing_stats)
        """
        if source_layer not in self.layer_to_device:
            raise ValueError(f"No edge device found for source layer {source_layer}")

        edge_device = self.layer_to_device[source_layer]
        return edge_device.forward(activations)

    def has_connector(self, layer_idx: int) -> bool:
        """Check if a layer has a connector on an edge device."""
        return layer_idx in self.layer_to_device

    def get_edge_device(self, source_layer: int) -> Optional[SimulatedEdgeDevice]:
        """Get the edge device for a given source layer."""
        return self.layer_to_device.get(source_layer)

    def get_all_stats(self) -> Dict[str, Any]:
        """Get aggregated statistics from all edge devices."""
        return self.simulator.get_all_stats()

    def reset_stats(self):
        """Reset all statistics."""
        self.simulator.reset_all_stats()

    def get_trainable_parameters(self) -> Dict[str, int]:
        """Get trainable parameter counts from edge devices."""
        return self.simulator.get_trainable_parameters()

    def get_all_connectors(self) -> List[nn.Module]:
        """Get all connector modules from edge devices."""
        return [device.connector for device in self.layer_to_device.values()]

    def parameters(self):
        """Yield all trainable parameters from edge device connectors."""
        for device in self.layer_to_device.values():
            yield from device.connector.parameters()

    def named_parameters(self):
        """Yield all named trainable parameters from edge device connectors."""
        for source_layer, device in self.layer_to_device.items():
            for name, param in device.connector.named_parameters():
                yield f"edge_{device.device_id}_layer_{source_layer}.{name}", param

    def train(self):
        """Set all connectors to training mode."""
        for device in self.layer_to_device.values():
            device.connector.train()

    def eval(self):
        """Set all connectors to evaluation mode."""
        for device in self.layer_to_device.values():
            device.connector.eval()

    def to(self, device: torch.device):
        """Move all connectors to a device (overrides edge_compute_device)."""
        for edge_device in self.layer_to_device.values():
            edge_device.connector = edge_device.connector.to(device)
            edge_device.compute_device = device
        return self

    def set_simulate_delays(self, enabled: bool):
        """Enable or disable actual time.sleep() delays for all edge devices."""
        self.simulator.set_simulate_delays(enabled)

    def state_dict(self) -> Dict[str, Any]:
        """Get state dict of all connectors."""
        state = {}
        for source_layer, device in self.layer_to_device.items():
            prefix = f"connector_{source_layer}"
            for name, param in device.connector.state_dict().items():
                # Clone to avoid returning references to live tensors
                state[f"{prefix}.{name}"] = param.clone()
        return state

    def load_state_dict(self, state_dict: Dict[str, Any], strict: bool = True):
        """Load state dict into all connectors."""
        # Group state dict by connector
        connector_states: Dict[int, Dict[str, Any]] = {}
        for key, value in state_dict.items():
            if key.startswith("connector_"):
                parts = key.split(".", 1)
                layer_idx = int(parts[0].split("_")[1])
                param_name = parts[1]
                if layer_idx not in connector_states:
                    connector_states[layer_idx] = {}
                connector_states[layer_idx][param_name] = value

        # Load into each connector
        for layer_idx, state in connector_states.items():
            if layer_idx in self.layer_to_device:
                self.layer_to_device[layer_idx].connector.load_state_dict(state, strict=strict)
            elif strict:
                raise KeyError(f"No connector found for layer {layer_idx}")


@dataclass
class DistributedLayerSplitConfig:
    """Configuration for distributed layer splitting with real TCP communication."""

    # TCP settings
    host: str = "localhost"
    base_port: int = 50000
    added_latency_ms: float = 0.0
    timeout: float = 60.0
    tcp_nodelay: bool = True


class DistributedLayerSplitter:
    """
    Manages the splitting of model layers with real TCP communication.

    Unlike LayerSplitter which simulates delays, this class uses actual
    TCP sockets to communicate with a separate edge server process.

    Usage:
        1. Start edge server: python scripts/edge_server.py --config config.yaml
        2. Create DistributedLayerSplitter on backbone process
        3. Call setup_connectors() with skip mapping info (no connectors needed)
        4. Call process_connector() to send activations over TCP
    """

    def __init__(self, config: DistributedLayerSplitConfig):
        """
        Initialize the distributed layer splitter.

        Args:
            config: Configuration for distributed communication
        """
        self.config = config
        self.layer_to_device: Dict[int, TCPEdgeDevice] = {}
        self.connector_layers: List[int] = []
        self._next_device_id = 1

    def setup_connectors(
        self,
        skip_mappings: List[Tuple[int, int, Optional[nn.Module]]],
    ) -> Dict[int, TCPEdgeDevice]:
        """
        Set up TCP edge devices for the given skip connectors.

        Note: In distributed mode, the connector modules are on the edge server,
        not in this process. The skip_mappings only need source/target layer info.

        Args:
            skip_mappings: List of (source_layer, target_layer, connector) tuples
                          The connector can be None since it's on the edge server.

        Returns:
            Mapping from source layer to TCP edge device
        """
        if not skip_mappings:
            return {}

        self.connector_layers = sorted([s for s, _, _ in skip_mappings])

        for source_layer, target_layer, _ in skip_mappings:
            tcp_config = TCPConfig(
                host=self.config.host,
                port=self.config.base_port + source_layer,
                added_latency_ms=self.config.added_latency_ms,
                timeout=self.config.timeout,
                tcp_nodelay=self.config.tcp_nodelay,
            )

            device = TCPEdgeDevice(
                device_id=self._next_device_id,
                source_layer=source_layer,
                target_layer=target_layer,
                config=tcp_config,
            )
            self._next_device_id += 1
            self.layer_to_device[source_layer] = device

        return self.layer_to_device

    def process_connector(
        self,
        source_layer: int,
        activations: torch.Tensor,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """
        Process activations through the connector via TCP.

        Args:
            source_layer: The layer index the activations come from
            activations: The input activations

        Returns:
            Tuple of (output_activations, timing_stats)
        """
        if source_layer not in self.layer_to_device:
            raise ValueError(f"No TCP edge device found for source layer {source_layer}")

        device = self.layer_to_device[source_layer]
        return device.forward(activations)

    def has_connector(self, layer_idx: int) -> bool:
        """Check if a layer has a connector on an edge device."""
        return layer_idx in self.layer_to_device

    def get_edge_device(self, source_layer: int) -> Optional[TCPEdgeDevice]:
        """Get the edge device for a given source layer."""
        return self.layer_to_device.get(source_layer)

    def get_all_stats(self) -> Dict[str, Any]:
        """Get aggregated statistics from all edge devices."""
        total_compute_ms = sum(d.get_stats()["total_compute_time_ms"] for d in self.layer_to_device.values())
        total_network_ms = sum(d.get_stats()["total_network_time_ms"] for d in self.layer_to_device.values())
        total_transfers = sum(d.get_stats()["num_transfers"] for d in self.layer_to_device.values())

        return {
            "num_edge_devices": len(self.layer_to_device),
            "total_compute_time_ms": total_compute_ms,
            "total_network_time_ms": total_network_ms,
            "total_transfers": total_transfers,
            "network_overhead_ratio": (
                total_network_ms / (total_compute_ms + total_network_ms)
                if (total_compute_ms + total_network_ms) > 0 else 0.0
            ),
            "per_device_stats": {
                source_layer: device.get_stats()
                for source_layer, device in self.layer_to_device.items()
            },
        }

    def reset_stats(self):
        """Reset all statistics."""
        for device in self.layer_to_device.values():
            device.reset_stats()


def create_layer_splitter(
    use_distributed: bool = False,
    simulated_config: Optional[LayerSplitConfig] = None,
    distributed_config: Optional[DistributedLayerSplitConfig] = None,
) -> Union[LayerSplitter, DistributedLayerSplitter]:
    """
    Factory function to create the appropriate layer splitter.

    Args:
        use_distributed: If True, use TCP communication; if False, use simulation
        simulated_config: Config for simulated mode
        distributed_config: Config for distributed mode

    Returns:
        LayerSplitter or DistributedLayerSplitter
    """
    if use_distributed:
        config = distributed_config or DistributedLayerSplitConfig()
        return DistributedLayerSplitter(config)
    else:
        config = simulated_config or LayerSplitConfig()
        return LayerSplitter(config)
