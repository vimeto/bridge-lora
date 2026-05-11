"""Baseline model implementations for comparison experiments.

This module provides model wrappers for Phase 3 baseline experiments:
- FullFinetuneModel: All parameters trainable (upper bound)
- LoRAAllLayersModel: Standard PEFT with LoRA on attention projections
- LoRASkipPositionsModel: LoRA on skip positions without skip connections
"""

import torch
import torch.nn as nn
from typing import Optional, List, Dict, Tuple

from .config import Qwen3Config, LlamaConfig, ModelConfig
from .qwen3 import Qwen3Model, Qwen3ForCausalLM
from .llama import LlamaModel, LlamaForCausalLM
from .base import (
    TransformerBlock,
    GroupedQueryAttention,
    count_parameters,
    enable_gradient_checkpointing,
)
from ..connectors.lora_layers import wrap_linear_with_lora
from ..connectors.config import LoRAConfig


class FullFinetuneQwen3ForCausalLM(nn.Module):
    """Qwen3 model with all parameters trainable (full fine-tuning baseline).

    This model unfreezes all parameters and supports gradient checkpointing
    for memory-efficient training.
    """

    def __init__(
        self,
        config: Optional[Qwen3Config] = None,
        gradient_checkpointing: bool = False,
        checkpoint_every_n_layers: Optional[int] = None,
    ):
        super().__init__()
        if config is None:
            config = Qwen3Config()
        self.config = config

        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Tie weights if specified
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        # All parameters are trainable by default - no freezing

        # Enable gradient checkpointing if requested
        if gradient_checkpointing:
            enable_gradient_checkpointing(self.model, checkpoint_every_n_layers)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_skip_connections: bool = False,  # Ignored, for API compatibility
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        """Forward pass."""
        # Get hidden states
        hidden_states, _ = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # Compute logits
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
        return count_parameters(self)


class FullFinetuneLlamaForCausalLM(nn.Module):
    """Llama model with all parameters trainable (full fine-tuning baseline)."""

    def __init__(
        self,
        config: Optional[LlamaConfig] = None,
        gradient_checkpointing: bool = False,
        checkpoint_every_n_layers: Optional[int] = None,
    ):
        super().__init__()
        if config is None:
            config = LlamaConfig()
        self.config = config

        self.model = LlamaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        if gradient_checkpointing:
            enable_gradient_checkpointing(self.model, checkpoint_every_n_layers)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_skip_connections: bool = False,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        hidden_states, _ = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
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
        return count_parameters(self)


def _apply_lora_to_attention(
    attention: GroupedQueryAttention,
    rank: int,
    alpha: float,
    dropout: float,
    target_modules: List[str],
) -> None:
    """Replace attention projections with LoRA-wrapped versions.

    Args:
        attention: GroupedQueryAttention module to modify
        rank: LoRA rank
        alpha: LoRA alpha for scaling
        dropout: LoRA dropout rate
        target_modules: List of projection names to apply LoRA to
    """
    # Create LoRA config
    lora_config = LoRAConfig(rank=rank, alpha=alpha, dropout=dropout)

    if "q_proj" in target_modules:
        attention.q_proj = wrap_linear_with_lora(
            attention.q_proj, lora_config, trainable=True
        )

    if "k_proj" in target_modules:
        attention.k_proj = wrap_linear_with_lora(
            attention.k_proj, lora_config, trainable=True
        )

    if "v_proj" in target_modules:
        attention.v_proj = wrap_linear_with_lora(
            attention.v_proj, lora_config, trainable=True
        )

    if "o_proj" in target_modules:
        attention.o_proj = wrap_linear_with_lora(
            attention.o_proj, lora_config, trainable=True
        )


class LoRAAllLayersQwen3ForCausalLM(nn.Module):
    """Qwen3 model with LoRA applied to all transformer layers.

    This is the standard PEFT baseline where LoRA adapters are added to
    attention projections (Q, K, V, O) in every transformer block.
    """

    def __init__(
        self,
        config: Optional[Qwen3Config] = None,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        target_modules: Optional[List[str]] = None,
    ):
        super().__init__()
        if config is None:
            config = Qwen3Config()
        self.config = config

        if target_modules is None:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        # Freeze all parameters first
        for param in self.parameters():
            param.requires_grad = False

        # Apply LoRA to all attention layers
        for layer in self.model.layers:
            _apply_lora_to_attention(
                layer.self_attn,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                target_modules=target_modules,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_skip_connections: bool = False,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        hidden_states, _ = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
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
        return count_parameters(self)


class LoRAAllLayersLlamaForCausalLM(nn.Module):
    """Llama model with LoRA applied to all transformer layers."""

    def __init__(
        self,
        config: Optional[LlamaConfig] = None,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        target_modules: Optional[List[str]] = None,
    ):
        super().__init__()
        if config is None:
            config = LlamaConfig()
        self.config = config

        if target_modules is None:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

        self.model = LlamaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        for param in self.parameters():
            param.requires_grad = False

        for layer in self.model.layers:
            _apply_lora_to_attention(
                layer.self_attn,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                target_modules=target_modules,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_skip_connections: bool = False,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        hidden_states, _ = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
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
        return count_parameters(self)


class LoRASkipPositionsQwen3ForCausalLM(nn.Module):
    """Qwen3 with LoRA only on skip positions (no skip connections).

    This baseline applies LoRA to layers at positions 0, skip_distance, 2*skip_distance, etc.
    but does NOT use skip connections. This isolates the benefit of the skip connection
    mechanism from simply having trainable parameters at certain layers.
    """

    def __init__(
        self,
        config: Optional[Qwen3Config] = None,
        skip_distance: int = 2,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        target_modules: Optional[List[str]] = None,
    ):
        super().__init__()
        if config is None:
            config = Qwen3Config()
        self.config = config
        self.skip_distance = skip_distance

        if target_modules is None:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        # Freeze all parameters first
        for param in self.parameters():
            param.requires_grad = False

        # Apply LoRA only to skip position layers
        num_layers = config.num_hidden_layers
        self.lora_layers = []
        for layer_idx in range(0, num_layers, skip_distance):
            self.lora_layers.append(layer_idx)
            _apply_lora_to_attention(
                self.model.layers[layer_idx].self_attn,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                target_modules=target_modules,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_skip_connections: bool = False,  # Always False for this baseline
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        hidden_states, _ = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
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
        return count_parameters(self)


class LoRASkipPositionsLlamaForCausalLM(nn.Module):
    """Llama with LoRA only on skip positions (no skip connections)."""

    def __init__(
        self,
        config: Optional[LlamaConfig] = None,
        skip_distance: int = 2,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.0,
        target_modules: Optional[List[str]] = None,
    ):
        super().__init__()
        if config is None:
            config = LlamaConfig()
        self.config = config
        self.skip_distance = skip_distance

        if target_modules is None:
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj"]

        self.model = LlamaModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

        for param in self.parameters():
            param.requires_grad = False

        num_layers = config.num_hidden_layers
        self.lora_layers = []
        for layer_idx in range(0, num_layers, skip_distance):
            self.lora_layers.append(layer_idx)
            _apply_lora_to_attention(
                self.model.layers[layer_idx].self_attn,
                rank=rank,
                alpha=alpha,
                dropout=dropout,
                target_modules=target_modules,
            )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        use_skip_connections: bool = False,
    ) -> Tuple[Optional[torch.Tensor], torch.Tensor]:
        hidden_states, _ = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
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
        return count_parameters(self)
