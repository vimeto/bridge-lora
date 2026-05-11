"""Collaborative skip models with edge device simulation.

These models run the backbone (non-trainable parameters) on the main GPU,
while connectors run on simulated edge devices with network delays.
"""

import torch
import torch.nn as nn
from typing import Optional, List, Dict, Any, Tuple

from .config import Qwen3Config, LlamaConfig
from .base import TransformerBlock, RMSNorm, KVCache, prepare_causal_mask, count_parameters
from ..connectors import LoRAConfig
from ..collaborative import LayerSplitConfig, LayerSplitter, CommunicationTracker


class CollaborativeSkipModel(nn.Module):
    """
    Base class for collaborative skip models.

    The backbone runs on the main GPU without delays, while connectors
    run on simulated edge devices with configurable network latency.
    """

    def __init__(
        self,
        config,
        lora_config: Optional[LoRAConfig] = None,
        skip_mappings: Optional[List[Tuple[int, int, nn.Module]]] = None,
        collaborative_config: Optional[LayerSplitConfig] = None,
    ):
        super().__init__()
        self.config = config
        self.lora_config = lora_config or LoRAConfig()

        # Initialize collaborative infrastructure
        self.collaborative_config = collaborative_config or LayerSplitConfig()
        self.layer_splitter = LayerSplitter(self.collaborative_config)
        self.comm_tracker = CommunicationTracker()

        # Track skip targets (target_layer -> [(source_layer, ...)])
        self.skip_targets: Dict[int, List[Tuple[int, Any]]] = {}
        self.skip_layers: List[int] = []

        # Register connectors as nn.ModuleList so PyTorch can find trainable parameters
        # This is essential for DDP to work correctly
        self.connectors = nn.ModuleList()

        if skip_mappings:
            self.skip_layers = sorted({s for s, _, _ in skip_mappings})
            for source_idx, target_idx, connector in skip_mappings:
                self.skip_targets.setdefault(target_idx, []).append((source_idx, None))
                # Register connector in ModuleList for proper parameter tracking
                self.connectors.append(connector)

            # Set up edge devices for connectors
            self.layer_splitter.setup_connectors(skip_mappings, distribute_across_devices=True)

        # Will be set by subclasses
        self.embed_tokens: nn.Module = None
        self.layers: nn.ModuleList = None
        self.norm: nn.Module = None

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

    def get_trainable_parameters(self) -> Dict[str, int]:
        """Get count of trainable parameters (from edge device connectors)."""
        result = count_parameters(self)
        # Count connector parameters separately for reporting
        connector_params = sum(
            p.numel() for c in self.connectors for p in c.parameters() if p.requires_grad
        )
        result["connector_trainable"] = connector_params
        return result

    def to(self, device):
        """Move model to device, including connectors inside edge devices."""
        # Call parent's to() which handles nn.Module submodules
        result = super().to(device)
        # Also update the edge device connectors to use the same device
        # The connectors are shared references with self.connectors (nn.ModuleList),
        # so they're already moved, but we need to update the edge device's compute_device
        self.layer_splitter.to(device)
        return result

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_skip_connections: bool = True,
        past_key_values: Optional[List[KVCache]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[KVCache]]]:
        """
        Forward pass with collaborative edge device simulation and KV cache support.

        The backbone runs on GPU without delays. When skip connections are used,
        activations are sent to simulated edge devices (with network delay),
        processed through connectors, and returned (with network delay).

        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len)
            attention_mask: Attention mask of shape (batch_size, seq_len)
            position_ids: Position IDs (optional)
            use_skip_connections: Whether to use skip connections
            past_key_values: List of cached (key, value) tuples per layer
            use_cache: Whether to return updated cache

        Returns:
            Tuple of (hidden_states, optional new_past_key_values)
        """
        batch_size, seq_len = input_ids.shape

        # Start tracking this step
        self.comm_tracker.start_step()

        # Embed tokens (on main GPU, no delay)
        hidden_states = self.embed_tokens(input_ids)

        # Determine total sequence length with cache
        past_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        total_seq_len = seq_len + past_length

        # Prepare attention mask
        if attention_mask is None:
            attention_mask = torch.ones(batch_size, total_seq_len, dtype=torch.long, device=input_ids.device)

        attention_mask = prepare_causal_mask(attention_mask, batch_size, seq_len, total_seq_len)

        # Cache for skip connections
        skip_cache: Dict[int, torch.Tensor] = {}

        # KV cache for next forward pass
        new_past_key_values = [] if use_cache else None

        # Forward through backbone layers (on main GPU, no delay)
        for layer_idx, layer in enumerate(self.layers):
            past_kv = past_key_values[layer_idx] if past_key_values is not None else None

            # Run backbone layer (no delay - this is on main GPU)
            hidden_states, new_cache = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_kv,
                use_cache=use_cache,
            )

            if use_cache:
                new_past_key_values.append(new_cache)

            # Apply skip connections from edge devices
            if use_skip_connections and layer_idx in self.skip_targets:
                for source_layer_idx, _ in self.skip_targets[layer_idx]:
                    if source_layer_idx in skip_cache:
                        # Get cached activations
                        source_activations = skip_cache[source_layer_idx]

                        # Process through edge device (WITH network delay)
                        if self.layer_splitter.has_connector(source_layer_idx):
                            edge_device = self.layer_splitter.get_edge_device(source_layer_idx)
                            skip_output, timing = edge_device.forward(source_activations)

                            # Track communication
                            tensor_bytes = source_activations.numel() * source_activations.element_size()
                            self.comm_tracker.record_edge_transfer(
                                device_id=edge_device.device_id,
                                timing=timing,
                                tensor_bytes=tensor_bytes * 2,  # Round trip
                            )

                            # Add skip connection output
                            hidden_states = hidden_states + skip_output

            # Cache hidden states for skip connections
            if layer_idx in self.skip_layers:
                skip_cache[layer_idx] = hidden_states.clone()

        # Final normalization (on main GPU, no delay)
        hidden_states = self.norm(hidden_states)

        # End tracking this step
        self.comm_tracker.end_step()

        return hidden_states, new_past_key_values

    def get_communication_stats(self) -> Dict[str, Any]:
        """Get communication statistics from the tracker."""
        return self.comm_tracker.get_full_report()

    def get_edge_stats(self) -> Dict[str, Any]:
        """Get statistics from edge devices."""
        return self.layer_splitter.get_all_stats()

    def reset_stats(self):
        """Reset all statistics."""
        self.comm_tracker.reset()
        self.layer_splitter.reset_stats()

    def train(self, mode: bool = True):
        """Set training mode for both backbone and edge connectors."""
        super().train(mode)
        if mode:
            self.layer_splitter.train()
        else:
            self.layer_splitter.eval()
        return self

    def eval(self):
        """Set evaluation mode."""
        return self.train(False)

    def set_simulate_delays(self, enabled: bool):
        """Enable or disable actual time.sleep() delays for network simulation.

        Disabling delays dramatically speeds up training/evaluation while still
        tracking all communication metrics for analysis.
        """
        self.layer_splitter.set_simulate_delays(enabled)

    # NOTE: We do NOT override parameters() or named_parameters().
    # Connectors are registered in self.connectors (nn.ModuleList), so
    # PyTorch's default parameter iteration will correctly find them.
    # This is essential for DDP to work properly.


class CollaborativeSkipQwen3Model(CollaborativeSkipModel):
    """Qwen3-4B with collaborative edge device simulation."""

    def __init__(
        self,
        config: Optional[Qwen3Config] = None,
        lora_config: Optional[LoRAConfig] = None,
        skip_mappings: Optional[List[Tuple[int, int, nn.Module]]] = None,
        collaborative_config: Optional[LayerSplitConfig] = None,
    ):
        if config is None:
            config = Qwen3Config()

        super().__init__(config, lora_config, skip_mappings, collaborative_config)

        # Build backbone
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Freeze backbone
        self._freeze_base_model()


class CollaborativeSkipLlamaModel(CollaborativeSkipModel):
    """Llama-3.2-3B with collaborative edge device simulation."""

    def __init__(
        self,
        config: Optional[LlamaConfig] = None,
        lora_config: Optional[LoRAConfig] = None,
        skip_mappings: Optional[List[Tuple[int, int, nn.Module]]] = None,
        collaborative_config: Optional[LayerSplitConfig] = None,
    ):
        if config is None:
            config = LlamaConfig()

        super().__init__(config, lora_config, skip_mappings, collaborative_config)

        # Build backbone
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Freeze backbone
        self._freeze_base_model()


class CollaborativeSkipQwen3ForCausalLM(nn.Module):
    """Qwen3 with collaborative edge simulation and LM head."""

    def __init__(
        self,
        config: Optional[Qwen3Config] = None,
        lora_config: Optional[LoRAConfig] = None,
        skip_mappings: Optional[List[Tuple[int, int, nn.Module]]] = None,
        collaborative_config: Optional[LayerSplitConfig] = None,
    ):
        super().__init__()
        if config is None:
            config = Qwen3Config()

        self.config = config
        self.model = CollaborativeSkipQwen3Model(config, lora_config, skip_mappings, collaborative_config)

        # LM head (frozen)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        for param in self.lm_head.parameters():
            param.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_skip_connections: bool = True,
        past_key_values: Optional[List[KVCache]] = None,
        use_cache: bool = False,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """Forward pass with optional loss computation and KV cache support.

        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            labels: Labels for language modeling loss
            use_skip_connections: Whether to use skip connections
            past_key_values: KV cache from previous forward pass
            use_cache: Whether to return KV cache

        Returns:
            If labels provided: (loss, logits) or (loss, logits, past_key_values)
            Otherwise: logits or (logits, past_key_values)
        """
        hidden_states, new_past_key_values = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_skip_connections=use_skip_connections,
            past_key_values=past_key_values,
            use_cache=use_cache,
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

        # Return format: match expected interface
        if use_cache:
            if loss is not None:
                return loss, logits, new_past_key_values
            return logits, new_past_key_values
        else:
            if loss is not None:
                return loss, logits
            return logits

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        use_cache: bool = True,
        use_skip_connections: bool = True,
    ) -> torch.Tensor:
        """Generate tokens with KV cache support for efficient autoregressive decoding.

        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len)
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling (None for greedy)
            use_cache: Whether to use KV cache (default True for efficiency)
            use_skip_connections: Whether to use skip connections

        Returns:
            Generated token IDs of shape (batch_size, seq_len + max_new_tokens)
        """
        batch_size = input_ids.shape[0]
        past_key_values = None
        generated_ids = input_ids

        for step in range(max_new_tokens):
            # On first step, process full sequence; afterwards, only the new token
            if past_key_values is None:
                current_input = generated_ids
                # Create attention mask for full sequence
                attention_mask = torch.ones(
                    batch_size, generated_ids.shape[1],
                    dtype=torch.long, device=input_ids.device
                )
            else:
                # Only process the last generated token
                current_input = generated_ids[:, -1:]
                # Extend attention mask for the new token
                attention_mask = torch.ones(
                    batch_size, generated_ids.shape[1],
                    dtype=torch.long, device=input_ids.device
                )

            # Forward pass with cache
            if use_cache:
                outputs = self.forward(
                    current_input,
                    attention_mask=attention_mask,
                    use_skip_connections=use_skip_connections,
                    past_key_values=past_key_values,
                    use_cache=True,
                )
                logits, past_key_values = outputs
            else:
                logits = self.forward(
                    current_input,
                    attention_mask=attention_mask,
                    use_skip_connections=use_skip_connections,
                    use_cache=False,
                )

            # Get logits for last token
            next_token_logits = logits[:, -1, :] / temperature

            # Sample next token
            if top_k is not None:
                indices_to_remove = next_token_logits < torch.topk(next_token_logits, top_k)[0][..., -1, None]
                next_token_logits[indices_to_remove] = float('-inf')
                probs = torch.softmax(next_token_logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                # Greedy
                next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)

            # Append to sequence
            generated_ids = torch.cat([generated_ids, next_token], dim=-1)

        return generated_ids

    def get_trainable_parameters(self) -> Dict[str, int]:
        """Get trainable parameter counts."""
        return self.model.get_trainable_parameters()

    def get_communication_stats(self) -> Dict[str, Any]:
        """Get communication statistics."""
        return self.model.get_communication_stats()

    def get_edge_stats(self) -> Dict[str, Any]:
        """Get edge device statistics."""
        return self.model.get_edge_stats()

    def reset_stats(self):
        """Reset all statistics."""
        self.model.reset_stats()

    def set_simulate_delays(self, enabled: bool):
        """Enable or disable actual time.sleep() delays for network simulation."""
        self.model.set_simulate_delays(enabled)


class CollaborativeSkipLlamaForCausalLM(nn.Module):
    """Llama with collaborative edge simulation and LM head."""

    def __init__(
        self,
        config: Optional[LlamaConfig] = None,
        lora_config: Optional[LoRAConfig] = None,
        skip_mappings: Optional[List[Tuple[int, int, nn.Module]]] = None,
        collaborative_config: Optional[LayerSplitConfig] = None,
    ):
        super().__init__()
        if config is None:
            config = LlamaConfig()

        self.config = config
        self.model = CollaborativeSkipLlamaModel(config, lora_config, skip_mappings, collaborative_config)

        # LM head (frozen)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        for param in self.lm_head.parameters():
            param.requires_grad = False

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_skip_connections: bool = True,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """Forward pass with optional loss computation."""
        hidden_states, _ = self.model(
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

        if loss is not None:
            return loss, logits
        return logits

    def get_trainable_parameters(self) -> Dict[str, int]:
        """Get trainable parameter counts."""
        return self.model.get_trainable_parameters()

    def get_communication_stats(self) -> Dict[str, Any]:
        """Get communication statistics."""
        return self.model.get_communication_stats()

    def get_edge_stats(self) -> Dict[str, Any]:
        """Get edge device statistics."""
        return self.model.get_edge_stats()

    def reset_stats(self):
        """Reset all statistics."""
        self.model.reset_stats()

    def set_simulate_delays(self, enabled: bool):
        """Enable or disable actual time.sleep() delays for network simulation."""
        self.model.set_simulate_delays(enabled)
