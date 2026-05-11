"""Qwen3-4B model implementation."""

import torch
import torch.nn as nn
from typing import Optional, List, Tuple

from .config import Qwen3Config
from .base import TransformerBlock, RMSNorm, KVCache, prepare_causal_mask


class Qwen3Model(nn.Module):
    """Qwen3-4B transformer model."""

    def __init__(self, config: Optional[Qwen3Config] = None):
        super().__init__()
        if config is None:
            config = Qwen3Config()
        self.config = config

        # Embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # Transformer layers
        self.layers = nn.ModuleList(
            [TransformerBlock(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )

        # Final norm
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[KVCache]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[List[KVCache]]]:
        """
        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len)
            attention_mask: Attention mask of shape (batch_size, seq_len)
            position_ids: Position IDs (optional)
            past_key_values: List of cached (key, value) tuples per layer
            use_cache: Whether to return updated cache

        Returns:
            Tuple of (hidden_states, optional new_past_key_values)
        """
        batch_size, seq_len = input_ids.shape

        # Embed tokens
        hidden_states = self.embed_tokens(input_ids)

        # Determine total sequence length with cache
        past_length = past_key_values[0][0].shape[2] if past_key_values is not None else 0
        total_seq_len = seq_len + past_length

        # Prepare attention mask
        if attention_mask is None:
            # Create default causal mask for full sequence
            attention_mask = torch.ones(batch_size, total_seq_len, dtype=torch.long, device=input_ids.device)

        # Convert to 4D attention mask (batch_size, 1, seq_len, total_seq_len)
        attention_mask = prepare_causal_mask(
            attention_mask, batch_size, seq_len, total_seq_len
        )

        # Forward through transformer layers
        new_past_key_values = [] if use_cache else None
        for i, layer in enumerate(self.layers):
            past_kv = past_key_values[i] if past_key_values is not None else None
            hidden_states, new_cache = layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_kv,
                use_cache=use_cache,
            )
            if use_cache:
                new_past_key_values.append(new_cache)

        # Final normalization
        hidden_states = self.norm(hidden_states)

        return hidden_states, new_past_key_values

class Qwen3ForCausalLM(nn.Module):
    """Qwen3-4B model with language modeling head."""

    def __init__(self, config: Optional[Qwen3Config] = None):
        super().__init__()
        if config is None:
            config = Qwen3Config()
        self.config = config

        self.model = Qwen3Model(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)

        # Tie weights if specified
        if config.tie_word_embeddings:
            self.lm_head.weight = self.model.embed_tokens.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        past_key_values: Optional[List[KVCache]] = None,
        use_cache: bool = False,
    ) -> dict:
        """
        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len)
            attention_mask: Attention mask of shape (batch_size, seq_len)
            labels: Labels for language modeling of shape (batch_size, seq_len)
            past_key_values: List of cached (key, value) tuples per layer
            use_cache: Whether to return updated cache

        Returns:
            Dictionary with 'logits', optionally 'loss', and optionally 'past_key_values'
        """
        # Forward through model
        hidden_states, new_past_key_values = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

        # Language modeling head
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            # Shift logits and labels for next-token prediction
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            # Calculate loss
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
            )

        result = {"logits": logits, "loss": loss}
        if use_cache:
            result["past_key_values"] = new_past_key_values
        return result

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 100,
        temperature: float = 1.0,
        top_k: Optional[int] = None,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """
        Generation with KV cache support for efficient autoregressive decoding.

        Args:
            input_ids: Input token IDs of shape (batch_size, seq_len)
            max_new_tokens: Maximum number of tokens to generate
            temperature: Sampling temperature
            top_k: Top-k sampling (None for greedy)
            use_cache: Whether to use KV cache (default True for efficiency)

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
            outputs = self.forward(
                current_input,
                attention_mask=attention_mask,
                past_key_values=past_key_values if use_cache else None,
                use_cache=use_cache,
            )
            logits = outputs["logits"]

            if use_cache:
                past_key_values = outputs.get("past_key_values")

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
