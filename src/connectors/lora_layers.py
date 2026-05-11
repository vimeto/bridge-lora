"""LoRA adapters for embedding and linear layers.

These wrap frozen pretrained layers and add low-rank adaptations,
following the original LoRA paper (Hu et al., 2021).

Key feature: The LoRA adapters can be optionally trainable or frozen.
This enables:
1. Edge device deployment: frozen embedding/LM head with frozen LoRA
2. Fine-tuning: frozen base layers with trainable LoRA adapters

SVD initialization: For edge deployment, LoRA can be initialized using
SVD to approximate the original weight matrix. This allows the LoRA
matrices to REPLACE (not augment) the embedding/LM head while using
significantly fewer parameters.
"""

import torch
import torch.nn as nn
from typing import Optional, Literal

from .config import LoRAConfig


# Initialization modes
InitMode = Literal["zeros", "svd"]


class LoRAEmbedding(nn.Module):
    """
    LoRA adapter for embedding layers.

    Wraps a frozen embedding layer and adds LoRA matrices that
    transform the embedding output: output = frozen_embed(x) + lora_B(lora_A(x))

    Unlike standard LoRA which operates on activations, LoRAEmbedding uses
    a separate small embedding table (lora_A) that maps tokens to low-rank
    space, then projects up via lora_B.

    The LoRA parameters can be trainable or frozen (for edge deployment).

    Initialization modes:
    - "zeros": Standard LoRA init (A=random, B=zeros) - LoRA initially contributes nothing
    - "svd": SVD decomposition of original embedding - LoRA approximates original matrix

    For vocab_size=151936, rank=8, hidden_size=2560:
    - lora_A: 151936 * 8 = 1,215,488 params
    - lora_B: 8 * 2560 = 20,480 params
    - Total: ~1.2M params (vs 389M for full embedding)
    """

    def __init__(
        self,
        frozen_embedding: nn.Embedding,
        config: LoRAConfig,
        trainable: bool = True,
        init_mode: InitMode = "zeros",
    ):
        """
        Initialize LoRA embedding adapter.

        Args:
            frozen_embedding: Frozen pretrained embedding layer
            config: LoRA configuration (rank, alpha, dropout)
            trainable: Whether LoRA parameters should be trainable (default True)
            init_mode: Initialization mode - "zeros" for standard LoRA, "svd" for
                       SVD approximation of the original embedding matrix
        """
        super().__init__()
        self.frozen_embedding = frozen_embedding
        self.num_embeddings = frozen_embedding.num_embeddings
        self.embedding_dim = frozen_embedding.embedding_dim
        self.rank = config.rank
        self.alpha = config.alpha
        self.scaling = config.get_scaling()
        self.trainable = trainable
        self.init_mode = init_mode

        # Freeze the original embedding
        for param in self.frozen_embedding.parameters():
            param.requires_grad = False

        # LoRA matrices for embedding
        # A: small embedding table (vocab_size, rank)
        self.lora_A = nn.Embedding(self.num_embeddings, self.rank)
        # B: project from rank to embedding_dim
        self.lora_B = nn.Linear(self.rank, self.embedding_dim, bias=False)

        # Dropout (optional, only used during training)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else None

        self._initialize_weights(init_mode)

        # Set LoRA trainability
        if not trainable:
            self._freeze_lora()

    def _initialize_weights(self, init_mode: InitMode = "zeros"):
        """
        Initialize LoRA weights.

        Args:
            init_mode: "zeros" for standard LoRA, "svd" for SVD approximation

        For "zeros" mode (standard LoRA):
        - A: normal initialization (small values)
        - B: zeros (so initially LoRA contributes nothing)

        For "svd" mode:
        - Compute SVD of frozen embedding: W = U @ S @ V^T
        - Set lora_A = U[:, :rank] @ diag(sqrt(S[:rank]))
        - Set lora_B = diag(sqrt(S[:rank])) @ V[:rank, :]
        - The output is scaled by self.scaling, so we adjust for that
        """
        if init_mode == "zeros":
            nn.init.normal_(self.lora_A.weight, mean=0.0, std=0.02)
            nn.init.zeros_(self.lora_B.weight)
        elif init_mode == "svd":
            self._initialize_from_svd()
        else:
            raise ValueError(f"Unknown init_mode: {init_mode}")

    def _initialize_from_svd(self):
        """
        Initialize LoRA weights using SVD of the frozen embedding.

        The frozen embedding has shape (vocab_size, embedding_dim).
        We want: lora_B(lora_A(x)) * scaling ≈ frozen_embedding(x)

        SVD gives us: W = U @ S @ V^T
        - U: (vocab_size, vocab_size) - left singular vectors
        - S: (min(vocab_size, embedding_dim),) - singular values
        - V^T: (embedding_dim, embedding_dim) - right singular vectors (transposed)

        We take top-r components and distribute sqrt(S) between A and B:
        - lora_A.weight = U[:, :r] @ diag(sqrt(S[:r])) → (vocab_size, r)
        - lora_B.weight = (diag(sqrt(S[:r])) @ V[:r, :])^T → (embedding_dim, r)

        Since output is scaled by self.scaling, we divide by it.
        """
        with torch.no_grad():
            # Get the frozen embedding weights: (vocab_size, embedding_dim)
            W = self.frozen_embedding.weight.data.float()

            # Compute SVD (full_matrices=False for efficiency)
            # U: (vocab_size, k), S: (k,), Vh: (k, embedding_dim)
            # where k = min(vocab_size, embedding_dim)
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)

            # Take top-r components
            r = self.rank
            U_r = U[:, :r]  # (vocab_size, r)
            S_r = S[:r]  # (r,)
            Vh_r = Vh[:r, :]  # (r, embedding_dim)

            # Distribute sqrt(S) between A and B, and account for scaling
            sqrt_S = torch.sqrt(S_r) / (self.scaling ** 0.5)

            # lora_A: (vocab_size, r) - this is an Embedding, so weight is (num_embeddings, embedding_dim)
            # For Embedding, weight[i] is the embedding for token i
            self.lora_A.weight.data = (U_r * sqrt_S.unsqueeze(0)).to(
                self.frozen_embedding.weight.dtype
            )

            # lora_B: Linear(r, embedding_dim), weight is (embedding_dim, r)
            # lora_B.weight @ x gives (embedding_dim,) from (r,)
            # So we need: (embedding_dim, r) = (Vh_r.T * sqrt_S)
            self.lora_B.weight.data = (Vh_r.T * sqrt_S.unsqueeze(0)).to(
                self.frozen_embedding.weight.dtype
            )

    def _freeze_lora(self):
        """Freeze LoRA parameters for edge device deployment."""
        for param in self.lora_A.parameters():
            param.requires_grad = False
        for param in self.lora_B.parameters():
            param.requires_grad = False

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with LoRA adaptation.

        Args:
            input_ids: Token indices (batch_size, seq_len)

        Returns:
            Embeddings with LoRA adaptation (batch_size, seq_len, embedding_dim)

        Behavior depends on init_mode:
        - "zeros": output = frozen_embed(x) + lora_B(lora_A(x)) * scaling
        - "svd": output = lora_B(lora_A(x)) * scaling (replaces frozen embedding)
        """
        # LoRA path: input_ids -> small embedding -> project up
        lora_output = self.lora_A(input_ids)  # (batch, seq, rank)

        if self.dropout is not None:
            lora_output = self.dropout(lora_output)

        lora_output = self.lora_B(lora_output)  # (batch, seq, embedding_dim)
        lora_output = lora_output * self.scaling

        # For SVD mode, LoRA replaces the frozen embedding
        # For zeros mode, LoRA adds to the frozen embedding
        if self.init_mode == "svd":
            return lora_output
        else:
            frozen_output = self.frozen_embedding(input_ids)
            return frozen_output + lora_output

    @property
    def weight(self) -> torch.Tensor:
        """Return frozen embedding weight (for compatibility with tie_weights)."""
        return self.frozen_embedding.weight

    def extra_repr(self) -> str:
        """String representation for debugging."""
        return (
            f"num_embeddings={self.num_embeddings}, "
            f"embedding_dim={self.embedding_dim}, "
            f"rank={self.rank}, alpha={self.alpha}, scaling={self.scaling:.2f}"
        )


class LoRALinear(nn.Module):
    """
    LoRA adapter for linear layers.

    Wraps a frozen linear layer and adds LoRA matrices:
    output = frozen_linear(x) + lora_B(lora_A(x)) * scaling

    Commonly used for LM heads where the weight may be tied to embeddings.

    The LoRA parameters can be trainable or frozen (for edge deployment).

    Initialization modes:
    - "zeros": Standard LoRA init (A=random, B=zeros) - LoRA initially contributes nothing
    - "svd": SVD decomposition of original weight - LoRA approximates original matrix

    For hidden_size=2560, vocab_size=151936, rank=8:
    - lora_A: 2560 * 8 = 20,480 params
    - lora_B: 8 * 151936 = 1,215,488 params
    - Total: ~1.2M params (vs 389M for full LM head)
    """

    def __init__(
        self,
        frozen_linear: nn.Linear,
        config: LoRAConfig,
        trainable: bool = True,
        init_mode: InitMode = "zeros",
    ):
        """
        Initialize LoRA linear adapter.

        Args:
            frozen_linear: Frozen pretrained linear layer
            config: LoRA configuration (rank, alpha, dropout)
            trainable: Whether LoRA parameters should be trainable (default True)
            init_mode: Initialization mode - "zeros" for standard LoRA, "svd" for
                       SVD approximation of the original weight matrix
        """
        super().__init__()
        self.frozen_linear = frozen_linear
        self.in_features = frozen_linear.in_features
        self.out_features = frozen_linear.out_features
        self.rank = config.rank
        self.alpha = config.alpha
        self.scaling = config.get_scaling()
        self.trainable = trainable
        self.init_mode = init_mode

        # Freeze the original linear layer
        for param in self.frozen_linear.parameters():
            param.requires_grad = False

        # LoRA matrices
        # A: project down from in_features to rank
        self.lora_A = nn.Linear(self.in_features, self.rank, bias=False)
        # B: project up from rank to out_features
        self.lora_B = nn.Linear(self.rank, self.out_features, bias=False)

        # Dropout (optional)
        self.dropout = nn.Dropout(config.dropout) if config.dropout > 0.0 else None

        self._initialize_weights(init_mode)

        # Set LoRA trainability
        if not trainable:
            self._freeze_lora()

    def _initialize_weights(self, init_mode: InitMode = "zeros"):
        """
        Initialize LoRA weights.

        Args:
            init_mode: "zeros" for standard LoRA, "svd" for SVD approximation

        For "zeros" mode (standard LoRA):
        - A: kaiming_uniform (random initialization)
        - B: zeros (so initially LoRA contributes nothing)

        For "svd" mode:
        - Compute SVD of frozen linear weight: W = U @ S @ V^T
        - Set lora_A and lora_B to approximate W
        """
        if init_mode == "zeros":
            nn.init.kaiming_uniform_(self.lora_A.weight, a=5**0.5)
            nn.init.zeros_(self.lora_B.weight)
        elif init_mode == "svd":
            self._initialize_from_svd()
        else:
            raise ValueError(f"Unknown init_mode: {init_mode}")

    def _initialize_from_svd(self):
        """
        Initialize LoRA weights using SVD of the frozen linear weight.

        The frozen linear weight has shape (out_features, in_features).
        Forward: output = x @ W^T = x @ (V @ S @ U^T)

        We want: lora_B(lora_A(x)) * scaling ≈ frozen_linear(x) = x @ W^T

        For nn.Linear:
        - lora_A.weight: (rank, in_features) - computes x @ A^T
        - lora_B.weight: (out_features, rank) - computes x @ B^T

        So: x @ A^T @ B^T = x @ (B @ A)^T

        We need: B @ A ≈ W (up to scaling)

        SVD of W: W = U @ S @ V^T
        - U: (out_features, k)
        - S: (k,)
        - V^T: (k, in_features)

        Set:
        - A = sqrt(S[:r]) @ V[:r, :] → (r, in_features)
        - B = U[:, :r] @ sqrt(S[:r]) → (out_features, r)

        Then B @ A = U[:,:r] @ S[:r] @ V[:r,:] ≈ W
        """
        with torch.no_grad():
            # Get the frozen linear weights: (out_features, in_features)
            W = self.frozen_linear.weight.data.float()

            # Compute SVD (full_matrices=False for efficiency)
            # U: (out_features, k), S: (k,), Vh: (k, in_features)
            # where k = min(out_features, in_features)
            U, S, Vh = torch.linalg.svd(W, full_matrices=False)

            # Take top-r components
            r = self.rank
            U_r = U[:, :r]  # (out_features, r)
            S_r = S[:r]  # (r,)
            Vh_r = Vh[:r, :]  # (r, in_features)

            # Distribute sqrt(S) between A and B, and account for scaling
            sqrt_S = torch.sqrt(S_r) / (self.scaling ** 0.5)

            # lora_A: Linear(in_features, rank), weight is (rank, in_features)
            # We want A such that x @ A^T projects to rank space
            # A = diag(sqrt_S) @ Vh_r → (r, in_features)
            self.lora_A.weight.data = (sqrt_S.unsqueeze(1) * Vh_r).to(
                self.frozen_linear.weight.dtype
            )

            # lora_B: Linear(rank, out_features), weight is (out_features, rank)
            # We want B such that y @ B^T projects from rank to out_features
            # B = U_r @ diag(sqrt_S) → (out_features, r)
            self.lora_B.weight.data = (U_r * sqrt_S.unsqueeze(0)).to(
                self.frozen_linear.weight.dtype
            )

    def _freeze_lora(self):
        """Freeze LoRA parameters for edge device deployment."""
        for param in self.lora_A.parameters():
            param.requires_grad = False
        for param in self.lora_B.parameters():
            param.requires_grad = False

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with LoRA adaptation.

        Args:
            hidden_states: Input tensor (batch_size, seq_len, in_features)

        Returns:
            Output with LoRA adaptation (batch_size, seq_len, out_features)

        Behavior depends on init_mode:
        - "zeros": output = frozen_linear(x) + lora_B(lora_A(x)) * scaling
        - "svd": output = lora_B(lora_A(x)) * scaling (replaces frozen linear)
        """
        # LoRA path
        lora_output = self.lora_A(hidden_states)  # (batch, seq, rank)

        if self.dropout is not None:
            lora_output = self.dropout(lora_output)

        lora_output = self.lora_B(lora_output)  # (batch, seq, out_features)
        lora_output = lora_output * self.scaling

        # For SVD mode, LoRA replaces the frozen linear
        # For zeros mode, LoRA adds to the frozen linear
        if self.init_mode == "svd":
            return lora_output
        else:
            frozen_output = self.frozen_linear(hidden_states)
            return frozen_output + lora_output

    @property
    def weight(self) -> torch.Tensor:
        """Return frozen linear weight (for compatibility)."""
        return self.frozen_linear.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        """Return frozen linear bias (for compatibility)."""
        return self.frozen_linear.bias

    def extra_repr(self) -> str:
        """String representation for debugging."""
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"rank={self.rank}, alpha={self.alpha}, scaling={self.scaling:.2f}"
        )


def wrap_embedding_with_lora(
    embedding: nn.Embedding,
    config: LoRAConfig,
    trainable: bool = True,
    init_mode: InitMode = "zeros",
) -> LoRAEmbedding:
    """
    Wrap an embedding layer with LoRA adaptation.

    Args:
        embedding: Embedding layer to wrap
        config: LoRA configuration
        trainable: Whether LoRA parameters should be trainable (default True)
        init_mode: Initialization mode - "zeros" (standard LoRA) or "svd" (approximate original)

    Returns:
        LoRAEmbedding wrapping the original
    """
    return LoRAEmbedding(embedding, config, trainable=trainable, init_mode=init_mode)


def wrap_linear_with_lora(
    linear: nn.Linear,
    config: LoRAConfig,
    trainable: bool = True,
    init_mode: InitMode = "zeros",
) -> LoRALinear:
    """
    Wrap a linear layer with LoRA adaptation.

    Args:
        linear: Linear layer to wrap
        config: LoRA configuration
        trainable: Whether LoRA parameters should be trainable (default True)
        init_mode: Initialization mode - "zeros" (standard LoRA) or "svd" (approximate original)

    Returns:
        LoRALinear wrapping the original
    """
    return LoRALinear(linear, config, trainable=trainable, init_mode=init_mode)


class TiedLoRALMHead(nn.Module):
    """
    LM head that shares LoRA weights with a LoRAEmbedding.

    This class creates a tied relationship between embedding and LM head LoRA,
    similar to how the base model ties embedding and LM head weights.

    For embedding: output = frozen_embed(x) + lora_B(lora_A(x)) * scaling
    For LM head: output = frozen_lm_head(x) + (x @ lora_A.weight.T @ lora_B.weight.T) * scaling

    The LoRA matrices are shared, but applied differently:
    - Embedding: token_id -> lora_A -> lora_B -> hidden
    - LM head: hidden -> lora_A.T -> lora_B.T -> logits

    Since embedding goes vocab->hidden and LM head goes hidden->vocab,
    we transpose the operation for the LM head.
    """

    def __init__(
        self,
        frozen_lm_head: nn.Linear,
        lora_embedding: LoRAEmbedding,
    ):
        """
        Initialize tied LM head.

        Args:
            frozen_lm_head: Frozen pretrained LM head linear layer
            lora_embedding: LoRAEmbedding whose weights we share
        """
        super().__init__()
        self.frozen_lm_head = frozen_lm_head
        self.lora_embedding = lora_embedding
        self.in_features = frozen_lm_head.in_features  # hidden_size
        self.out_features = frozen_lm_head.out_features  # vocab_size
        self.init_mode = lora_embedding.init_mode

        # Freeze the original LM head
        for param in self.frozen_lm_head.parameters():
            param.requires_grad = False

    @property
    def scaling(self) -> float:
        """Get scaling from the tied embedding."""
        return self.lora_embedding.scaling

    @property
    def rank(self) -> int:
        """Get rank from the tied embedding."""
        return self.lora_embedding.rank

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with tied LoRA weights.

        Args:
            hidden_states: Input tensor (batch_size, seq_len, hidden_size)

        Returns:
            Logits (batch_size, seq_len, vocab_size)

        The tied LoRA operation:
        - lora_A.weight: (vocab_size, rank) - embedding table
        - lora_B.weight: (hidden_size, rank) - projection matrix

        For LM head, we want hidden -> vocab:
        output = hidden @ lora_B.weight @ lora_A.weight.T
        """
        # Get shared LoRA weights
        lora_A = self.lora_embedding.lora_A  # Embedding(vocab_size, rank)
        lora_B = self.lora_embedding.lora_B  # Linear(rank, hidden_size)

        # Compute LoRA output for LM head
        # hidden @ lora_B.weight @ lora_A.weight.T
        # hidden: (batch, seq, hidden_size)
        # lora_B.weight: (hidden_size, rank)
        # lora_A.weight: (vocab_size, rank)

        # First: hidden @ lora_B.weight -> (batch, seq, rank)
        lora_output = hidden_states @ lora_B.weight  # (batch, seq, rank)

        # Apply dropout if embedding has it
        if self.lora_embedding.dropout is not None:
            lora_output = self.lora_embedding.dropout(lora_output)

        # Then: @ lora_A.weight.T -> (batch, seq, vocab_size)
        lora_output = lora_output @ lora_A.weight.T  # (batch, seq, vocab_size)

        lora_output = lora_output * self.scaling

        # For SVD mode, LoRA replaces the frozen LM head
        # For zeros mode, LoRA adds to the frozen LM head
        if self.init_mode == "svd":
            return lora_output
        else:
            frozen_output = self.frozen_lm_head(hidden_states)
            return frozen_output + lora_output

    @property
    def weight(self) -> torch.Tensor:
        """Return frozen LM head weight (for compatibility)."""
        return self.frozen_lm_head.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        """Return frozen LM head bias (for compatibility)."""
        return self.frozen_lm_head.bias

    def extra_repr(self) -> str:
        """String representation for debugging."""
        return (
            f"in_features={self.in_features}, "
            f"out_features={self.out_features}, "
            f"tied_rank={self.rank}, scaling={self.scaling:.2f}"
        )
