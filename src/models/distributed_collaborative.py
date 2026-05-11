"""Distributed collaborative models for real TCP-based edge training.

These models run the backbone (frozen) on the server GPU while connectors
run on a separate edge process, communicating via TCP for both forward
and backward passes.

Unlike the simulated CollaborativeSkip models that use time.sleep() for
latency simulation, these models use real TCP communication for actual
distributed training experiments.
"""

import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Any

from .config import Qwen3Config, LlamaConfig
from .base import TransformerBlock, RMSNorm, prepare_causal_mask, count_parameters
from ..connectors import LoRAConfig
from ..collaborative import (
    TCPConfig,
    CommunicationTracker,
)
from ..collaborative.distributed_training import (
    TrainingEdgeClient,
    DistributedConnector,
)
from ..collaborative.async_distributed_training import (
    AsyncTrainingEdgeClient,
    AsyncDistributedConnector,
    AsyncDistributedConnectorFunction,
)


class DistributedCollaborativeModel(nn.Module):
    """
    Base class for distributed collaborative models with real TCP communication.

    The backbone runs on the server process (frozen), while connectors run
    on a separate edge process. Communication uses TCP sockets with the
    distributed training protocol supporting both forward and backward passes.

    Key differences from CollaborativeSkipModel:
    - Uses real TCP (not simulated time.sleep)
    - Supports gradient flow through TCP via DistributedConnectorFunction
    - Edge process handles optimizer step
    - Metrics reflect actual network latency
    """

    def __init__(
        self,
        config,
        skip_mappings: List[Tuple[int, int]],
        tcp_config: Optional[TCPConfig] = None,
        host: str = "localhost",
        base_port: int = 50000,
        timeout: float = 30.0,
        added_latency_ms: float = 0.0,
    ):
        """
        Initialize distributed collaborative model.

        Args:
            config: Model configuration (Qwen3Config or LlamaConfig)
            skip_mappings: List of (source_layer, target_layer) tuples
            tcp_config: Optional TCP configuration (overrides host/base_port)
            host: Edge server host address
            base_port: Base port number (connector at source_layer uses base_port + source_layer)
            timeout: TCP timeout in seconds
            added_latency_ms: Additional simulated latency per message (ms)
        """
        super().__init__()
        self.config = config
        self.skip_mappings = skip_mappings
        self.host = host
        self.base_port = base_port
        self.timeout = timeout
        self.added_latency_ms = added_latency_ms

        # Build lookup structures
        self.skip_layers = sorted({src for src, _ in skip_mappings})
        self.skip_targets: Dict[int, List[int]] = {}
        for source_idx, target_idx in skip_mappings:
            self.skip_targets.setdefault(target_idx, []).append(source_idx)

        # Communication tracking
        self.comm_tracker = CommunicationTracker()

        # TCP clients and distributed connectors (created lazily on connect)
        self._tcp_clients: Dict[int, TrainingEdgeClient] = {}
        self._distributed_connectors: nn.ModuleDict = nn.ModuleDict()
        self._connected = False

        # Will be set by subclasses
        self.embed_tokens: Optional[nn.Module] = None
        self.layers: Optional[nn.ModuleList] = None
        self.norm: Optional[nn.Module] = None

    def _freeze_base_model(self):
        """Freeze all backbone parameters (embeddings, layers, norm)."""
        if self.embed_tokens is not None:
            for param in self.embed_tokens.parameters():
                param.requires_grad = False

        if self.layers is not None:
            for layer in self.layers:
                for param in layer.parameters():
                    param.requires_grad = False

        if self.norm is not None:
            for param in self.norm.parameters():
                param.requires_grad = False

    def connect(self) -> None:
        """Connect to edge servers for all connectors.

        Must be called before forward pass. Creates persistent TCP connections
        to each edge server.
        """
        if self._connected:
            return

        for source_layer, target_layer in self.skip_mappings:
            port = self.base_port + source_layer
            config = TCPConfig(
                host=self.host,
                port=port,
                timeout=self.timeout,
                added_latency_ms=self.added_latency_ms,
            )
            client = TrainingEdgeClient(config, source_layer, target_layer)
            client.connect()
            self._tcp_clients[source_layer] = client

            # Create distributed connector wrapper
            dist_connector = DistributedConnector(client, source_layer)
            self._distributed_connectors[str(source_layer)] = dist_connector

        self._connected = True

    def disconnect(self) -> None:
        """Disconnect from all edge servers."""
        for client in self._tcp_clients.values():
            try:
                client.disconnect()
            except Exception:
                pass
        self._tcp_clients.clear()
        self._distributed_connectors.clear()
        self._connected = False

    def send_optimizer_step(self) -> None:
        """Signal all edge servers to run optimizer step."""
        if not self._connected:
            raise RuntimeError("Not connected to edge servers")

        for client in self._tcp_clients.values():
            client.send_optimizer_step()

    def reset_edge_cache(self) -> None:
        """Signal all edge servers to reset their forward cache."""
        if not self._connected:
            raise RuntimeError("Not connected to edge servers")

        for client in self._tcp_clients.values():
            client.reset_cache()

    def get_trainable_parameters(self) -> Dict[str, int]:
        """Get count of trainable parameters (none locally, all on edge)."""
        result = count_parameters(self)
        # All trainable params are on edge, not local
        result["local_trainable"] = result["trainable"]
        result["edge_trainable"] = "on_edge_server"
        return result

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_skip_connections: bool = True,
    ) -> torch.Tensor:
        """
        Forward pass with distributed skip connections via TCP.

        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len)
            attention_mask: Attention mask of shape (batch_size, seq_len)
            position_ids: Position IDs (optional)
            use_skip_connections: Whether to use skip connections

        Returns:
            Hidden states of shape (batch_size, seq_len, hidden_size)
        """
        if use_skip_connections and not self._connected:
            raise RuntimeError(
                "Must call connect() before forward pass with skip connections"
            )

        batch_size, seq_len = input_ids.shape

        # Start communication tracking
        self.comm_tracker.start_step()

        # Embed tokens
        hidden_states = self.embed_tokens(input_ids)

        # Prepare attention mask
        if attention_mask is None:
            attention_mask = torch.ones(
                batch_size, seq_len, dtype=torch.long, device=input_ids.device
            )
        attention_mask = prepare_causal_mask(
            attention_mask, batch_size, seq_len, seq_len
        )

        # Cache for skip connections
        skip_cache: Dict[int, torch.Tensor] = {}

        # Forward through layers
        for layer_idx, layer in enumerate(self.layers):
            hidden_states, _ = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )

            # Apply skip connections from edge
            if use_skip_connections and layer_idx in self.skip_targets:
                for source_layer_idx in self.skip_targets[layer_idx]:
                    if source_layer_idx in skip_cache:
                        # Get cached activations
                        source_activations = skip_cache[source_layer_idx]

                        # Detach and re-enable gradient tracking for the connector
                        # This is needed because:
                        # 1. The backbone is frozen so hidden_states don't require grad
                        # 2. But we need the skip connection path to be differentiable
                        # 3. The connector on the edge will compute gradients w.r.t.
                        #    its own parameters, and we need the output to propagate
                        #    gradients back through the rest of the computation graph
                        source_activations = source_activations.detach().requires_grad_(True)

                        # Process through distributed connector (via TCP)
                        # This uses DistributedConnectorFunction which handles
                        # both forward and backward passes over TCP
                        key = str(source_layer_idx)
                        if key in self._distributed_connectors:
                            skip_output = self._distributed_connectors[key](
                                source_activations
                            )

                            # Track communication
                            tensor_bytes = (
                                source_activations.numel()
                                * source_activations.element_size()
                            )
                            self.comm_tracker.record_edge_transfer(
                                device_id=source_layer_idx,
                                timing={"total_network_ms": 0},  # Actual timing in TCP
                                tensor_bytes=tensor_bytes * 2,  # Round trip
                            )

                            # Add skip connection
                            hidden_states = hidden_states + skip_output

            # Cache hidden states for skip connections
            if layer_idx in self.skip_layers:
                skip_cache[layer_idx] = hidden_states

        # Final normalization
        hidden_states = self.norm(hidden_states)

        # End communication tracking
        self.comm_tracker.end_step()

        return hidden_states


class DistributedCollaborativeQwen3Model(DistributedCollaborativeModel):
    """Qwen3-4B distributed collaborative model."""

    def __init__(
        self,
        config: Optional[Qwen3Config] = None,
        skip_mappings: Optional[List[Tuple[int, int]]] = None,
        host: str = "localhost",
        base_port: int = 50000,
        timeout: float = 30.0,
        added_latency_ms: float = 0.0,
    ):
        if config is None:
            config = Qwen3Config()

        # Default skip mappings if not provided
        if skip_mappings is None:
            # Default: skip every 2 layers
            skip_distance = 2
            max_source = config.num_hidden_layers - skip_distance
            skip_mappings = [
                (src, src + skip_distance)
                for src in range(0, max_source, skip_distance)
            ]

        super().__init__(
            config=config,
            skip_mappings=skip_mappings,
            host=host,
            base_port=base_port,
            timeout=timeout,
            added_latency_ms=added_latency_ms,
        )

        # Embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # Transformer layers
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )

        # Final norm
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Freeze backbone
        self._freeze_base_model()


class DistributedCollaborativeLlamaModel(DistributedCollaborativeModel):
    """Llama-3.2-3B distributed collaborative model."""

    def __init__(
        self,
        config: Optional[LlamaConfig] = None,
        skip_mappings: Optional[List[Tuple[int, int]]] = None,
        host: str = "localhost",
        base_port: int = 50000,
        timeout: float = 30.0,
        added_latency_ms: float = 0.0,
    ):
        if config is None:
            config = LlamaConfig()

        # Default skip mappings if not provided
        if skip_mappings is None:
            skip_distance = 2
            max_source = config.num_hidden_layers - skip_distance
            skip_mappings = [
                (src, src + skip_distance)
                for src in range(0, max_source, skip_distance)
            ]

        super().__init__(
            config=config,
            skip_mappings=skip_mappings,
            host=host,
            base_port=base_port,
            timeout=timeout,
            added_latency_ms=added_latency_ms,
        )

        # Embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # Transformer layers
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )

        # Final norm
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Freeze backbone
        self._freeze_base_model()


class DistributedCollaborativeQwen3ForCausalLM(nn.Module):
    """Qwen3-4B with distributed collaborative connectors for causal LM."""

    def __init__(
        self,
        config: Optional[Qwen3Config] = None,
        skip_mappings: Optional[List[Tuple[int, int]]] = None,
        host: str = "localhost",
        base_port: int = 50000,
        timeout: float = 30.0,
        added_latency_ms: float = 0.0,
    ):
        super().__init__()
        if config is None:
            config = Qwen3Config()

        self.config = config
        self.model = DistributedCollaborativeQwen3Model(
            config=config,
            skip_mappings=skip_mappings,
            host=host,
            base_port=base_port,
            timeout=timeout,
            added_latency_ms=added_latency_ms,
        )

        # LM head (frozen)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        # Freeze LM head
        for param in self.lm_head.parameters():
            param.requires_grad = False

    def connect(self) -> None:
        """Connect to edge servers."""
        self.model.connect()

    def disconnect(self) -> None:
        """Disconnect from edge servers."""
        self.model.disconnect()

    def send_optimizer_step(self) -> None:
        """Signal edge servers to run optimizer step."""
        self.model.send_optimizer_step()

    def reset_edge_cache(self) -> None:
        """Reset edge server caches."""
        self.model.reset_edge_cache()

    @property
    def comm_tracker(self) -> CommunicationTracker:
        """Access communication tracker."""
        return self.model.comm_tracker

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_skip_connections: bool = True,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """
        Forward pass with optional loss computation.

        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            labels: Labels for loss computation
            use_skip_connections: Whether to use skip connections

        Returns:
            Tuple of (loss, logits) if labels provided, else (None, logits)
        """
        hidden_states = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_skip_connections=use_skip_connections,
        )

        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        return loss, logits

    def get_trainable_parameters(self) -> Dict[str, int]:
        """Get trainable parameter counts."""
        return self.model.get_trainable_parameters()


class DistributedCollaborativeLlamaForCausalLM(nn.Module):
    """Llama-3.2-3B with distributed collaborative connectors for causal LM."""

    def __init__(
        self,
        config: Optional[LlamaConfig] = None,
        skip_mappings: Optional[List[Tuple[int, int]]] = None,
        host: str = "localhost",
        base_port: int = 50000,
        timeout: float = 30.0,
        added_latency_ms: float = 0.0,
    ):
        super().__init__()
        if config is None:
            config = LlamaConfig()

        self.config = config
        self.model = DistributedCollaborativeLlamaModel(
            config=config,
            skip_mappings=skip_mappings,
            host=host,
            base_port=base_port,
            timeout=timeout,
            added_latency_ms=added_latency_ms,
        )

        # LM head (frozen)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        # Freeze LM head
        for param in self.lm_head.parameters():
            param.requires_grad = False

    def connect(self) -> None:
        """Connect to edge servers."""
        self.model.connect()

    def disconnect(self) -> None:
        """Disconnect from edge servers."""
        self.model.disconnect()

    def send_optimizer_step(self) -> None:
        """Signal edge servers to run optimizer step."""
        self.model.send_optimizer_step()

    def reset_edge_cache(self) -> None:
        """Reset edge server caches."""
        self.model.reset_edge_cache()

    @property
    def comm_tracker(self) -> CommunicationTracker:
        """Access communication tracker."""
        return self.model.comm_tracker

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_skip_connections: bool = True,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """
        Forward pass with optional loss computation.

        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            labels: Labels for loss computation
            use_skip_connections: Whether to use skip connections

        Returns:
            Tuple of (loss, logits) if labels provided, else (None, logits)
        """
        hidden_states = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_skip_connections=use_skip_connections,
        )

        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        return loss, logits

    def get_trainable_parameters(self) -> Dict[str, int]:
        """Get trainable parameter counts."""
        return self.model.get_trainable_parameters()


class AsyncDistributedCollaborativeModel(nn.Module):
    """
    Async version of DistributedCollaborativeModel with overlapped computation.

    Key optimization: sends activations to edge immediately at source layers,
    allowing backbone to continue while edge computes connector.
    """

    def __init__(
        self,
        config,
        skip_mappings: List[Tuple[int, int]],
        host: str = "localhost",
        base_port: int = 50000,
        timeout: float = 30.0,
        added_latency_ms: float = 0.0,
    ):
        super().__init__()
        self.config = config
        self.skip_mappings = skip_mappings
        self.host = host
        self.base_port = base_port
        self.timeout = timeout
        self.added_latency_ms = added_latency_ms

        self.skip_layers = sorted({src for src, _ in skip_mappings})
        self.skip_targets: Dict[int, List[int]] = {}
        for source_idx, target_idx in skip_mappings:
            self.skip_targets.setdefault(target_idx, []).append(source_idx)

        self.comm_tracker = CommunicationTracker()

        self._tcp_clients: Dict[int, AsyncTrainingEdgeClient] = {}
        self._async_connectors: Dict[int, AsyncDistributedConnector] = {}
        self._connected = False

        self.embed_tokens: Optional[nn.Module] = None
        self.layers: Optional[nn.ModuleList] = None
        self.norm: Optional[nn.Module] = None

    def _freeze_base_model(self):
        """Freeze all backbone parameters."""
        if self.embed_tokens is not None:
            for param in self.embed_tokens.parameters():
                param.requires_grad = False

        if self.layers is not None:
            for layer in self.layers:
                for param in layer.parameters():
                    param.requires_grad = False

        if self.norm is not None:
            for param in self.norm.parameters():
                param.requires_grad = False

    def connect(self) -> None:
        """Connect to edge servers."""
        if self._connected:
            return

        for source_layer, target_layer in self.skip_mappings:
            port = self.base_port + source_layer
            config = TCPConfig(
                host=self.host,
                port=port,
                timeout=self.timeout,
                added_latency_ms=self.added_latency_ms,
            )
            client = AsyncTrainingEdgeClient(config, source_layer, target_layer)
            client.connect()
            self._tcp_clients[source_layer] = client
            self._async_connectors[source_layer] = AsyncDistributedConnector(
                client, source_layer
            )

        self._connected = True

    def disconnect(self) -> None:
        """Disconnect from all edge servers."""
        for client in self._tcp_clients.values():
            try:
                client.shutdown()
            except Exception:
                pass
        self._tcp_clients.clear()
        self._async_connectors.clear()
        self._connected = False

    def send_optimizer_step(self) -> None:
        """Signal all edge servers to run optimizer step."""
        if not self._connected:
            raise RuntimeError("Not connected to edge servers")

        for client in self._tcp_clients.values():
            client.send_optimizer_step()

    def reset_edge_cache(self) -> None:
        """Signal all edge servers to reset their forward cache."""
        if not self._connected:
            raise RuntimeError("Not connected to edge servers")

        for client in self._tcp_clients.values():
            client.reset_cache()

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_skip_connections: bool = True,
    ) -> torch.Tensor:
        """
        Async forward pass with overlapped backbone/edge computation.

        At source layers: immediately start async send to edge
        At target layers: wait for edge result only when needed
        """
        if use_skip_connections and not self._connected:
            raise RuntimeError("Must call connect() before forward pass")

        batch_size, seq_len = input_ids.shape

        self.comm_tracker.start_step()

        hidden_states = self.embed_tokens(input_ids)

        if attention_mask is None:
            attention_mask = torch.ones(
                batch_size, seq_len, dtype=torch.long, device=input_ids.device
            )
        attention_mask = prepare_causal_mask(
            attention_mask, batch_size, seq_len, seq_len
        )

        pending_ops: Dict[int, Tuple[AsyncDistributedConnector, torch.Tensor]] = {}

        for layer_idx, layer in enumerate(self.layers):
            hidden_states, _ = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )

            if use_skip_connections and layer_idx in self.skip_layers:
                connector = self._async_connectors[layer_idx]
                source_activations = hidden_states.detach().requires_grad_(True)
                connector.start_forward(source_activations)
                pending_ops[layer_idx] = (connector, source_activations)

            if use_skip_connections and layer_idx in self.skip_targets:
                for source_layer_idx in self.skip_targets[layer_idx]:
                    if source_layer_idx in pending_ops:
                        connector, source_activations = pending_ops[source_layer_idx]
                        precomputed_output = connector.finish_forward()
                        step_counter = connector.get_step_counter()

                        # Move to same device and dtype as hidden_states
                        precomputed_output = precomputed_output.to(
                            device=hidden_states.device,
                            dtype=hidden_states.dtype,
                        )

                        skip_output = AsyncDistributedConnectorFunction.apply(
                            source_activations,
                            connector.tcp_client,
                            precomputed_output,
                            step_counter,
                        )

                        tensor_bytes = (
                            source_activations.numel()
                            * source_activations.element_size()
                        )
                        self.comm_tracker.record_edge_transfer(
                            device_id=source_layer_idx,
                            timing={"total_network_ms": 0},
                            tensor_bytes=tensor_bytes * 2,
                        )

                        hidden_states = hidden_states + skip_output
                        del pending_ops[source_layer_idx]

        hidden_states = self.norm(hidden_states)
        self.comm_tracker.end_step()

        return hidden_states


class AsyncDistributedCollaborativeQwen3Model(AsyncDistributedCollaborativeModel):
    """Async Qwen3-4B distributed collaborative model."""

    def __init__(
        self,
        config: Optional[Qwen3Config] = None,
        skip_mappings: Optional[List[Tuple[int, int]]] = None,
        host: str = "localhost",
        base_port: int = 50000,
        timeout: float = 30.0,
        added_latency_ms: float = 0.0,
    ):
        if config is None:
            config = Qwen3Config()

        if skip_mappings is None:
            skip_distance = 2
            max_source = config.num_hidden_layers - skip_distance
            skip_mappings = [
                (src, src + skip_distance)
                for src in range(0, max_source, skip_distance)
            ]

        super().__init__(
            config=config,
            skip_mappings=skip_mappings,
            host=host,
            base_port=base_port,
            timeout=timeout,
            added_latency_ms=added_latency_ms,
        )

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self._freeze_base_model()


class AsyncDistributedCollaborativeQwen3ForCausalLM(nn.Module):
    """Async Qwen3-4B with distributed connectors for causal LM."""

    def __init__(
        self,
        config: Optional[Qwen3Config] = None,
        skip_mappings: Optional[List[Tuple[int, int]]] = None,
        host: str = "localhost",
        base_port: int = 50000,
        timeout: float = 30.0,
        added_latency_ms: float = 0.0,
    ):
        super().__init__()
        if config is None:
            config = Qwen3Config()

        self.config = config
        self.model = AsyncDistributedCollaborativeQwen3Model(
            config=config,
            skip_mappings=skip_mappings,
            host=host,
            base_port=base_port,
            timeout=timeout,
            added_latency_ms=added_latency_ms,
        )

        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        for param in self.lm_head.parameters():
            param.requires_grad = False

    def connect(self) -> None:
        self.model.connect()

    def disconnect(self) -> None:
        self.model.disconnect()

    def send_optimizer_step(self) -> None:
        self.model.send_optimizer_step()

    def reset_edge_cache(self) -> None:
        self.model.reset_edge_cache()

    @property
    def comm_tracker(self) -> CommunicationTracker:
        return self.model.comm_tracker

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_skip_connections: bool = True,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        hidden_states = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_skip_connections=use_skip_connections,
        )

        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        return loss, logits
