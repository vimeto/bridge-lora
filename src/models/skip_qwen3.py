"""Qwen3-4B model with LoRA skip connectors."""

import torch
import torch.nn as nn
from typing import Optional, List, Dict, Any

from .config import Qwen3Config
from .base import TransformerBlock, RMSNorm, prepare_causal_mask, count_parameters
from ..connectors import (
    LoRAConfig,
    LoRAConnector,
    LoRAEmbedding,
    LoRALinear,
    TiedLoRALMHead,
    wrap_embedding_with_lora,
    wrap_linear_with_lora,
)
from ..config.schema import EmbeddingLoRAConfig


class SkipQwen3Model(nn.Module):
    """
    Qwen3-4B transformer model with LoRA skip connectors.

    Skip connectors are inserted AFTER self-attention in specified layers,
    allowing hidden states to skip from layer N to layer N+skip_distance.
    """

    def __init__(
        self,
        config: Optional[Qwen3Config] = None,
        lora_config: Optional[LoRAConfig] = None,
        skip_layers: Optional[List[int]] = None,
        skip_mappings: Optional[List[tuple]] = None,
    ):
        """
        Initialize skip-enabled Qwen3 model.

        Args:
            config: Qwen3 model configuration
            lora_config: LoRA connector configuration
            skip_layers: List of layer indices that have skip connectors
                        If None, adds connectors to all valid layers
        """
        super().__init__()
        if config is None:
            config = Qwen3Config()
        if lora_config is None:
            lora_config = LoRAConfig()

        self.config = config
        self.lora_config = lora_config

        if skip_mappings is None:
            # Determine which layers get skip connectors using uniform skip_distance
            max_source_layer = config.num_hidden_layers - lora_config.skip_distance
            if skip_layers is None:
                skip_layers = list(range(max_source_layer))
            else:
                for layer_idx in skip_layers:
                    if layer_idx >= max_source_layer:
                        raise ValueError(
                            f"Layer {layer_idx} cannot have a skip connector "
                            f"(max source layer is {max_source_layer-1} for skip_distance={lora_config.skip_distance})"
                        )
            self.skip_layers = skip_layers
            self.skip_targets = {
                layer_idx + lora_config.skip_distance: [(layer_idx, None)] for layer_idx in skip_layers
            }
        else:
            # Skip mappings: list of (source_idx, target_idx, connector_module)
            self.skip_layers = sorted({s for s, _, _ in skip_mappings})
            self.skip_targets = {}
            for source_idx, target_idx, connector in skip_mappings:
                self.skip_targets.setdefault(target_idx, []).append((source_idx, connector))

        # Embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # Transformer layers
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )

        # Skip connectors (ModuleDict only for mappings with connectors)
        self.skip_connectors = nn.ModuleDict()
        if skip_mappings is None:
            self.skip_connectors.update({
                str(layer_idx): LoRAConnector(config.hidden_size, lora_config)
                for layer_idx in self.skip_layers
            })
        else:
            for source_idx, _, connector in skip_mappings:
                # Only store connectors that are modules (None when not yet set)
                if connector is not None:
                    self.skip_connectors[str(source_idx)] = connector

        # Final norm
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # Freeze base model parameters
        self._freeze_base_model()

    def _freeze_base_model(self):
        """Freeze all non-LoRA parameters so only LoRA connectors are trained."""
        # Freeze embeddings
        for param in self.embed_tokens.parameters():
            param.requires_grad = False

        # Freeze transformer layers
        for layer in self.layers:
            for param in layer.parameters():
                param.requires_grad = False

        # Freeze final norm
        for param in self.norm.parameters():
            param.requires_grad = False

        # LoRA connectors remain trainable (requires_grad=True by default)

    def get_trainable_parameters(self) -> Dict[str, int]:
        """Get count of trainable vs frozen parameters."""
        return count_parameters(self)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        use_skip_connections: bool = True,
    ) -> torch.Tensor:
        """
        Forward pass with optional skip connections.

        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len)
            attention_mask: Attention mask of shape (batch_size, seq_len)
            position_ids: Position IDs (optional)
            use_skip_connections: Whether to use skip connections (default True)

        Returns:
            Hidden states of shape (batch_size, seq_len, hidden_size)
        """
        batch_size, seq_len = input_ids.shape

        # Embed tokens
        hidden_states = self.embed_tokens(input_ids)

        # Prepare attention mask
        if attention_mask is None:
            # Create default causal mask
            attention_mask = torch.ones(batch_size, seq_len, dtype=torch.long, device=input_ids.device)

        # Convert to 4D attention mask (batch_size, 1, seq_len, seq_len)
        attention_mask = prepare_causal_mask(attention_mask, batch_size, seq_len, seq_len)

        # Store hidden states from source layers for skip connections
        skip_cache: Dict[int, torch.Tensor] = {}

        # Forward through transformer layers
        for layer_idx, layer in enumerate(self.layers):
            # Process through current layer (unpack tuple, ignore cache)
            hidden_states, _ = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
            )

            # Apply skip connection if this is a target layer
            if use_skip_connections and layer_idx in self.skip_targets:
                for source_layer_idx, connector in self.skip_targets[layer_idx]:
                    if source_layer_idx in skip_cache:
                        skip_output = skip_cache[source_layer_idx]
                        if connector is None:
                            key = str(source_layer_idx)
                            if key in self.skip_connectors:
                                connector = self.skip_connectors[key]
                        if connector is not None:
                            skip_output = connector(skip_output)
                        hidden_states = hidden_states + skip_output

            # Cache hidden states if this is a source layer for future skip
            if layer_idx in self.skip_layers:
                skip_cache[layer_idx] = hidden_states

        # Final normalization
        hidden_states = self.norm(hidden_states)

        return hidden_states

class SkipQwen3ForCausalLM(nn.Module):
    """Qwen3 model with LoRA skip connectors and language modeling head.

    Supports optional LoRA adapters for embedding and LM head layers,
    enabling edge device deployment with reduced parameter size.
    """

    def __init__(
        self,
        config: Optional[Qwen3Config] = None,
        lora_config: Optional[LoRAConfig] = None,
        skip_layers: Optional[List[int]] = None,
        skip_mappings: Optional[List[tuple]] = None,
        embedding_lora_config: Optional[EmbeddingLoRAConfig] = None,
    ):
        """
        Initialize Qwen3 model with skip connectors and optional embedding LoRA.

        Args:
            config: Qwen3 model configuration
            lora_config: LoRA skip connector configuration
            skip_layers: List of layer indices with skip connectors
            skip_mappings: Explicit skip connection mappings
            embedding_lora_config: Configuration for embedding/LM head LoRA (optional)
        """
        super().__init__()
        if config is None:
            config = Qwen3Config()

        self.config = config
        self.embedding_lora_config = embedding_lora_config
        self.model = SkipQwen3Model(config, lora_config, skip_layers, skip_mappings)

        # LM head (shares weights with embeddings if tie_word_embeddings=True)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        # Freeze LM head
        for param in self.lm_head.parameters():
            param.requires_grad = False

        # Apply embedding LoRA if configured
        if embedding_lora_config is not None and embedding_lora_config.enabled:
            self._apply_embedding_lora(embedding_lora_config)

    def _apply_embedding_lora(self, config: EmbeddingLoRAConfig):
        """
        Apply LoRA adapters to embedding and/or LM head layers.

        This replaces the embedding and/or LM head with LoRA-wrapped versions
        that can optionally be trainable or frozen for edge deployment.

        Args:
            config: EmbeddingLoRAConfig specifying LoRA parameters and which layers to apply to
        """
        # Create a LoRAConfig from the embedding config
        lora_cfg = LoRAConfig(
            rank=config.rank,
            alpha=config.alpha,
            dropout=config.dropout,
        )

        if config.tie_weights:
            # Tied weights: share LoRA parameters between embedding and LM head
            # First, wrap embedding with LoRA
            original_embed = self.model.embed_tokens
            self.model.embed_tokens = wrap_embedding_with_lora(
                original_embed,
                lora_cfg,
                trainable=config.trainable,
                init_mode=config.init_mode,
            )
            # Then, create tied LM head that shares weights with embedding
            original_lm_head = self.lm_head
            self.lm_head = TiedLoRALMHead(
                original_lm_head,
                self.model.embed_tokens,
            )
        else:
            # Separate weights: independent LoRA for embedding and LM head
            # Wrap embedding with LoRA if configured
            if config.apply_to_embedding:
                original_embed = self.model.embed_tokens
                self.model.embed_tokens = wrap_embedding_with_lora(
                    original_embed,
                    lora_cfg,
                    trainable=config.trainable,
                    init_mode=config.init_mode,
                )

            # Wrap LM head with LoRA if configured
            if config.apply_to_lm_head:
                original_lm_head = self.lm_head
                self.lm_head = wrap_linear_with_lora(
                    original_lm_head,
                    lora_cfg,
                    trainable=config.trainable,
                    init_mode=config.init_mode,
                )

    def has_embedding_lora(self) -> bool:
        """Check if embedding LoRA is enabled."""
        return (
            self.embedding_lora_config is not None
            and self.embedding_lora_config.enabled
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_skip_connections: bool = True,
    ) -> tuple:
        """
        Forward pass with optional labels for training.

        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len)
            attention_mask: Attention mask of shape (batch_size, seq_len)
            labels: Labels for language modeling (batch_size, seq_len), optional
            use_skip_connections: Whether to use skip connections

        Returns:
            Tuple of (loss, logits) if labels provided, else just logits
        """
        # Get hidden states from model
        hidden_states = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_skip_connections=use_skip_connections,
        )

        # Compute logits
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Shift so that tokens < n predict n
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Flatten the tokens
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
            )

        if loss is not None:
            return loss, logits
        return logits

    def get_trainable_parameters(self) -> Dict[str, int]:
        """Get trainable parameter counts from the model."""
        return self.model.get_trainable_parameters()
