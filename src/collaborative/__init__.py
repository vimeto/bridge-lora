"""Collaborative inference module for simulating edge device training.

This module provides infrastructure for collaborative inference between
edge devices (connectors) and server (backbone). It supports multiple modes:

1. Simulated mode: Uses time.sleep() to simulate network delays
2. Distributed inference: Uses real TCP communication between processes
3. Distributed training (server mode): Edge runs connectors, server runs backbone + loss
4. Distributed training (edge mode): Edge runs embedding/connectors/LM head/loss, server runs backbone

Usage:
    # Simulated mode (default)
    from src.collaborative import EdgeDeviceSimulator, SimulatedEdgeDevice

    # Distributed inference
    from src.collaborative import TCPEdgeDevice, TCPEdgeServer, TCPEdgeClient

    # Distributed training (server mode)
    from src.collaborative import (
        TrainingEdgeServer,
        TrainingEdgeClient,
        DistributedConnector,
        MultiConnectorTrainingServer,
    )

    # Distributed training (edge mode) - RECOMMENDED
    from src.collaborative import (
        EdgeModeBackboneServer,
        EdgeModeTrainer,
        ConnectorServer,
        ConnectorClient,
    )
"""

from .edge_simulator import EdgeDeviceSimulator, SimulatedEdgeDevice, NetworkConfig
from .layer_split import (
    LayerSplitConfig,
    LayerSplitter,
    SplitStrategy,
    DistributedLayerSplitConfig,
    DistributedLayerSplitter,
    create_layer_splitter,
)
from .communication import CommunicationTracker, CommunicationStats
from .tcp_communication import (
    TCPConfig,
    TCPEdgeServer,
    TCPEdgeClient,
    TCPEdgeDevice,
    MultiConnectorTCPServer,
    TransferMetrics,
    _serialize_tensor,
    _deserialize_tensor,
    _serialize_tensor_quantized,
    _deserialize_tensor_quantized,
    _serialize_tensor_topk,
    COMPRESSION_NONE,
    COMPRESSION_INT8,
    COMPRESSION_TOPK,
)
from .quantization import (
    QuantizationConfig,
    quantize_tensor_int8,
    dequantize_tensor_int8,
    serialize_quantized_tensor,
    deserialize_quantized_tensor,
    get_compression_ratio,
    TopKConfig,
    topk_compress_tensor,
    topk_decompress_tensor,
    serialize_topk_tensor,
    deserialize_topk_tensor,
    serialize_tensor_with_topk,
    get_topk_compression_ratio,
    ResidualAccumulator,
)
from .distributed_training import (
    MessageType,
    TrainingMetrics,
    TrainingEdgeServer,
    TrainingEdgeClient,
    DistributedConnectorFunction,
    DistributedConnector,
    MultiConnectorTrainingServer,
)
from .edge_mode import (
    EdgeModeMessageType,
    EdgeModeBackboneServer,
    EdgeModeTrainer,
    ConnectorServer,
    ConnectorClient,
)

__all__ = [
    # Simulated mode
    "EdgeDeviceSimulator",
    "SimulatedEdgeDevice",
    "NetworkConfig",
    # Layer splitting
    "LayerSplitConfig",
    "LayerSplitter",
    "SplitStrategy",
    "DistributedLayerSplitConfig",
    "DistributedLayerSplitter",
    "create_layer_splitter",
    # Communication tracking
    "CommunicationTracker",
    "CommunicationStats",
    # Distributed inference (TCP)
    "TCPConfig",
    "TCPEdgeServer",
    "TCPEdgeClient",
    "TCPEdgeDevice",
    "MultiConnectorTCPServer",
    "TransferMetrics",
    # Distributed training - server mode (TCP with gradients)
    "MessageType",
    "TrainingMetrics",
    "TrainingEdgeServer",
    "TrainingEdgeClient",
    "DistributedConnectorFunction",
    "DistributedConnector",
    "MultiConnectorTrainingServer",
    # Distributed training - edge mode (RECOMMENDED)
    "EdgeModeMessageType",
    "EdgeModeBackboneServer",
    "EdgeModeTrainer",
    "ConnectorServer",
    "ConnectorClient",
    # Quantization utilities
    "QuantizationConfig",
    "quantize_tensor_int8",
    "dequantize_tensor_int8",
    "serialize_quantized_tensor",
    "deserialize_quantized_tensor",
    "get_compression_ratio",
    "_serialize_tensor",
    "_deserialize_tensor",
    "_serialize_tensor_quantized",
    "_deserialize_tensor_quantized",
]
