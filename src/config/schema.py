"""Configuration schema for training with skip connectors."""

from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any, Union
from enum import Enum


class ConnectorType(str, Enum):
    """Supported connector types."""
    LORA = "lora"
    FFN = "ffn"
    TRANSFORMER = "transformer"


class SchedulerType(str, Enum):
    """Supported learning rate schedulers."""
    COSINE = "cosine"
    LINEAR = "linear"
    CONSTANT = "constant"


class TrainingMode(str, Enum):
    """Training mode for determining what parameters to train.

    - skip_connectors: Train only skip connectors (default, original behavior)
    - full_finetune: Train all model parameters (requires gradient checkpointing)
    - lora_all_layers: Apply LoRA to all transformer layers (standard PEFT baseline)
    - lora_skip_positions: Apply LoRA to layers at skip positions without skip connections
    """
    SKIP_CONNECTORS = "skip_connectors"
    FULL_FINETUNE = "full_finetune"
    LORA_ALL_LAYERS = "lora_all_layers"
    LORA_SKIP_POSITIONS = "lora_skip_positions"


class ActivationType(str, Enum):
    """Supported activation functions."""
    SILU = "silu"
    GELU = "gelu"
    RELU = "relu"
    SWIGLU = "swiglu"


@dataclass
class ModelConfig:
    """Model configuration."""
    name: str = "qwen3"  # qwen3 or llama
    # Use instruct variant (required for SFT datasets like openthoughts, magpie)
    # When True, uses Qwen3-4B-Instruct-2507 or Llama-3.2-3B-Instruct
    use_instruct: bool = False


@dataclass
class SchedulerConfig:
    """Learning rate scheduler configuration."""
    type: str = "cosine"  # cosine, linear, constant
    min_lr: float = 1e-6
    warmup_steps: int = 100

    def __post_init__(self):
        if self.type not in ["cosine", "linear", "constant"]:
            raise ValueError(f"Invalid scheduler type: {self.type}")


@dataclass
class GradientCheckpointConfig:
    """Gradient checkpointing configuration for memory-efficient training.

    Gradient checkpointing (also called activation checkpointing) trades compute
    for memory by not storing intermediate activations during forward pass, and
    recomputing them during backward pass. This significantly reduces memory
    usage at the cost of ~20-30% slower training.

    Useful for:
    - Full fine-tuning of large models
    - Training with larger batch sizes
    - Training longer sequences
    """
    enabled: bool = False
    # Checkpoint every N transformer blocks (lower = more memory savings, slower)
    # None means checkpoint every block
    checkpoint_every_n_layers: Optional[int] = None
    # Use selective checkpointing (only checkpoint attention, not FFN)
    selective: bool = False

    def __post_init__(self):
        if self.checkpoint_every_n_layers is not None and self.checkpoint_every_n_layers < 1:
            raise ValueError("checkpoint_every_n_layers must be >= 1")


@dataclass
class LoRAAllLayersConfig:
    """Configuration for applying LoRA to all transformer layers.

    This is the standard PEFT approach where LoRA adapters are added to
    attention layers (Q, K, V, O projections) in every transformer block.
    """
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    # Which projections to apply LoRA to
    target_modules: List[str] = field(default_factory=lambda: ["q_proj", "k_proj", "v_proj", "o_proj"])

    def get_scaling(self) -> float:
        """Get LoRA scaling factor."""
        return self.alpha / self.rank


@dataclass
class TrainingConfig:
    """Training configuration."""
    learning_rate: float = 1e-4
    epochs: int = 3
    max_steps: Optional[int] = None
    batch_size: int = 4
    effective_batch_size: Optional[int] = None  # uses grad accumulation if set
    grad_accum_steps: Optional[int] = None  # explicit grad accumulation override
    gradient_clip: float = 1.0
    weight_decay: float = 0.01
    scheduler: SchedulerConfig = field(default_factory=SchedulerConfig)
    seed: int = 42
    torch_compile: bool = True

    # Training mode: skip_connectors (default), full_finetune, lora_all_layers, lora_skip_positions
    mode: str = "skip_connectors"

    # Gradient checkpointing for memory efficiency (required for full_finetune)
    gradient_checkpointing: GradientCheckpointConfig = field(default_factory=GradientCheckpointConfig)

    # LoRA config for lora_all_layers and lora_skip_positions modes
    lora_config: Optional[LoRAAllLayersConfig] = None

    def __post_init__(self):
        if isinstance(self.scheduler, dict):
            self.scheduler = SchedulerConfig(**self.scheduler)
        if isinstance(self.gradient_checkpointing, dict):
            self.gradient_checkpointing = GradientCheckpointConfig(**self.gradient_checkpointing)
        if isinstance(self.lora_config, dict):
            self.lora_config = LoRAAllLayersConfig(**self.lora_config)

        # Validate training mode
        valid_modes = ["skip_connectors", "full_finetune", "lora_all_layers", "lora_skip_positions"]
        if self.mode not in valid_modes:
            raise ValueError(f"Invalid training mode: {self.mode}. Must be one of {valid_modes}")

        # Auto-enable gradient checkpointing for full_finetune if not explicitly set
        # (user can override by explicitly setting enabled=False)
        if self.mode == "full_finetune" and not self.gradient_checkpointing.enabled:
            import warnings
            warnings.warn(
                "full_finetune mode requires significant GPU memory. "
                "Consider enabling gradient_checkpointing for memory efficiency."
            )

        # Require lora_config for lora modes
        if self.mode in ["lora_all_layers", "lora_skip_positions"] and self.lora_config is None:
            self.lora_config = LoRAAllLayersConfig()


@dataclass
class LoRAConnectorConfig:
    """LoRA connector configuration."""
    rank: int = 4
    alpha: float = 8.0
    dropout: float = 0.0

    def get_scaling(self) -> float:
        """Get LoRA scaling factor."""
        return self.alpha / self.rank


@dataclass
class FFNConnectorConfig:
    """FFN connector configuration."""
    hidden_dim: int = 512
    activation: str = "silu"
    use_glu: bool = True
    dropout: float = 0.1
    layer_norm: bool = True

    def __post_init__(self):
        if self.activation not in ["silu", "gelu", "relu", "swiglu"]:
            raise ValueError(f"Invalid activation: {self.activation}")


@dataclass
class TransformerConnectorConfig:
    """Transformer block connector configuration."""
    num_heads: int = 8
    head_dim: int = 64
    use_sliding_window: bool = False
    window_size: Optional[int] = None
    has_ffn: bool = True
    bottleneck_dim: Optional[int] = None  # optional down-projection
    tie_projections: bool = False  # share down weight for up-proj (transpose)
    ffn_config: Optional[FFNConnectorConfig] = None
    dropout: float = 0.1

    def __post_init__(self):
        # Create default FFN config if has_ffn but no config provided
        if self.has_ffn and self.ffn_config is None:
            base_hidden = self.num_heads * self.head_dim * 4
            self.ffn_config = FFNConnectorConfig(hidden_dim=base_hidden)
        elif isinstance(self.ffn_config, dict):
            self.ffn_config = FFNConnectorConfig(**self.ffn_config)


@dataclass
class ConnectorLayerRange:
    """Configuration for a range of layers."""
    start: int
    end: int
    type: str
    config: Union[LoRAConnectorConfig, FFNConnectorConfig, TransformerConnectorConfig]

    def contains(self, layer_idx: int) -> bool:
        """Check if layer index is in this range."""
        return self.start <= layer_idx <= self.end


@dataclass
class EmbeddingLoRAConfig:
    """Configuration for LoRA on embedding and LM head layers.

    This config controls LoRA adapters for the embedding and LM head layers,
    which are separate from skip connectors. The primary use case is enabling
    edge device deployment where the large embedding/LM head matrices are
    replaced with smaller LoRA approximations.

    The LoRA adapters can be:
    1. Frozen (trainable=False): For edge deployment with pretrained LoRA weights
    2. Trainable (trainable=True): For fine-tuning the LoRA parameters

    Initialization modes:
    - "zeros": Standard LoRA init - LoRA initially contributes nothing
    - "svd": SVD decomposition - LoRA approximates original matrix (for replacement)

    Weight tying:
    - tie_weights=True: Share LoRA weights between embedding and LM head (like original model)
    - tie_weights=False: Separate LoRA weights for embedding and LM head
    """
    enabled: bool = False
    rank: int = 8
    alpha: float = 16.0
    dropout: float = 0.0
    # Which layers to apply LoRA to
    apply_to_embedding: bool = True
    apply_to_lm_head: bool = True
    # Whether to tie LoRA weights between embedding and LM head
    # When True, the same LoRA matrices are used for both (transposed for LM head)
    tie_weights: bool = False
    # Whether LoRA parameters should be trainable (False for edge deployment)
    trainable: bool = True
    # Initialization mode: "zeros" (standard) or "svd" (approximate original matrix)
    init_mode: str = "zeros"

    def __post_init__(self):
        if self.init_mode not in ["zeros", "svd"]:
            raise ValueError(f"Invalid init_mode: {self.init_mode}. Must be 'zeros' or 'svd'")
        # Tied weights requires both embedding and LM head to be enabled
        if self.tie_weights and not (self.apply_to_embedding and self.apply_to_lm_head):
            raise ValueError("tie_weights=True requires both apply_to_embedding and apply_to_lm_head to be True")

    def get_scaling(self) -> float:
        """Get LoRA scaling factor."""
        return self.alpha / self.rank


@dataclass
class ConnectorConfig:
    """Connector configuration supporting different strategies."""
    type: str = "lora"  # lora, ffn, transformer
    skip_distance: int = 2
    strategy: str = "uniform"  # uniform, mixed, custom
    custom_mappings: Optional[List[Dict[str, int]]] = None  # list of {source: int, target: int}

    # Uniform strategy: single config for all layers
    config: Optional[Union[LoRAConnectorConfig, FFNConnectorConfig, TransformerConnectorConfig]] = None

    # Mixed/custom strategy: layer ranges with different configs
    layers: Optional[List[ConnectorLayerRange]] = None

    # LoRA for embedding and LM head (separate from skip connectors)
    embedding_lora: Optional[EmbeddingLoRAConfig] = None

    def __post_init__(self):
        """Validate and parse configuration."""
        if self.type not in ["lora", "ffn", "transformer"]:
            raise ValueError(f"Invalid connector type: {self.type}")

        if self.strategy not in ["uniform", "mixed", "custom"]:
            raise ValueError(f"Invalid strategy: {self.strategy}")

        # For uniform strategy, create config if dict
        if self.strategy == "uniform":
            if self.config is None:
                # Create default config based on type
                if self.type == "lora":
                    self.config = LoRAConnectorConfig()
                elif self.type == "ffn":
                    self.config = FFNConnectorConfig()
                elif self.type == "transformer":
                    self.config = TransformerConnectorConfig()
            elif isinstance(self.config, dict):
                # Convert dict to appropriate config type
                if self.type == "lora":
                    self.config = LoRAConnectorConfig(**self.config)
                elif self.type == "ffn":
                    self.config = FFNConnectorConfig(**self.config)
                elif self.type == "transformer":
                    self.config = TransformerConnectorConfig(**self.config)

        # For custom strategy with custom_mappings, also parse the default config
        elif self.strategy == "custom" and self.custom_mappings:
            if self.config is None:
                # Create default config based on type
                if self.type == "lora":
                    self.config = LoRAConnectorConfig()
                elif self.type == "ffn":
                    self.config = FFNConnectorConfig()
                elif self.type == "transformer":
                    self.config = TransformerConnectorConfig()
            elif isinstance(self.config, dict):
                # Convert dict to appropriate config type
                if self.type == "lora":
                    self.config = LoRAConnectorConfig(**self.config)
                elif self.type == "ffn":
                    self.config = FFNConnectorConfig(**self.config)
                elif self.type == "transformer":
                    self.config = TransformerConnectorConfig(**self.config)

        # For mixed strategy, parse layer ranges
        if self.strategy == "mixed" and self.layers:
            parsed_layers = []
            for layer_spec in self.layers:
                if isinstance(layer_spec, dict):
                    # Parse layer range config
                    start = layer_spec.get("start")
                    end = layer_spec.get("end")
                    layer_type = layer_spec.get("type")
                    layer_config = layer_spec.get("config")

                    # Create appropriate config
                    if layer_type == "lora":
                        cfg = LoRAConnectorConfig(**layer_config) if isinstance(layer_config, dict) else layer_config
                    elif layer_type == "ffn":
                        cfg = FFNConnectorConfig(**layer_config) if isinstance(layer_config, dict) else layer_config
                    elif layer_type == "transformer":
                        cfg = TransformerConnectorConfig(**layer_config) if isinstance(layer_config, dict) else layer_config
                    else:
                        raise ValueError(f"Invalid layer type: {layer_type}")

                    parsed_layers.append(ConnectorLayerRange(start, end, layer_type, cfg))
                else:
                    parsed_layers.append(layer_spec)

            self.layers = parsed_layers

        # Parse embedding_lora config if it's a dict
        if isinstance(self.embedding_lora, dict):
            self.embedding_lora = EmbeddingLoRAConfig(**self.embedding_lora)

    def get_config_for_layer(self, layer_idx: int) -> Optional[tuple]:
        """
        Get connector config for a specific layer.

        Returns:
            Tuple of (connector_type, config) or None if no connector for this layer
        """
        if self.strategy == "uniform":
            return (self.type, self.config)

        # For custom strategy with custom_mappings, use the default config
        # custom_mappings only specifies source->target mappings, not per-layer configs
        if self.strategy == "custom" and self.custom_mappings:
            # Check if this layer is a source in custom_mappings
            source_layers = [m["source"] for m in self.custom_mappings]
            if layer_idx in source_layers:
                return (self.type, self.config)
            return None

        # For mixed strategy, find matching layer range
        if self.layers:
            for layer_range in self.layers:
                if layer_range.contains(layer_idx):
                    return (layer_range.type, layer_range.config)

        return None


@dataclass
class DataConfig:
    """Data configuration."""
    # Dataset options:
    # - wikitext: WikiText-2 (text, base model)
    # - aya-sft: Aya multilingual instruction (SFT, base model)
    # - c4: C4 validation (text, base model)
    # - finemath: FineMath-4+ mathematical text (text, base model)
    # - fineweb2hq: FineWeb2-HQ high-quality text (text, base model)
    # - openthoughts: OpenThoughts-114k reasoning (SFT, REQUIRES instruct model)
    # - magpie: Magpie-Qwen2.5-Pro-300K (SFT, REQUIRES instruct model)
    dataset: str = "wikitext"
    languages: List[str] = field(default_factory=lambda: ["Finnish", "Swedish", "English", "Spanish"])
    max_length: int = 512
    max_samples: Optional[int] = None
    streaming: bool = False
    val_split: float = 0.05
    val_seed: int = 123
    # For fineweb2hq: language code
    # Available: rus_Cyrl, cmn_Hani, deu_Latn, spa_Latn, jpn_Jpan, fra_Latn,
    #            ita_Latn, por_Latn, pol_Latn, nld_Latn, ind_Latn, tur_Latn,
    #            ces_Latn, arb_Arab, fas_Arab, hun_Latn, swe_Latn, ell_Grek,
    #            dan_Latn, vie_Latn
    fineweb_language: str = "spa_Latn"
    # For finemath: subset ("finemath-4plus" or "finemath-3plus")
    finemath_subset: str = "finemath-4plus"


@dataclass
class HardwareConfig:
    """Hardware configuration."""
    device: str = "auto"  # auto, cuda, mps, cpu
    precision: str = "fp32"  # fp32, fp16, bf16
    distributed: bool = False


@dataclass
class LoggingConfig:
    """Logging and checkpointing configuration."""
    log_interval: int = 50
    val_interval: int = 500
    save_interval: Optional[int] = 1000
    save_dir: str = "./model_checkpoints"
    experiment_name: Optional[str] = None
    use_wandb: bool = False
    wandb_project: Optional[str] = None
    tags: Optional[List[str]] = None


@dataclass
class ReferenceEvalConfig:
    """Reference evaluation configuration for catastrophic forgetting checks.

    Attributes:
        datasets: List of datasets to evaluate on (wikitext, c4, aya-test)
        max_samples: Maximum samples to evaluate
        max_length: Maximum sequence length
        batch_size: Batch size for evaluation
        eval_at_start: Run evaluation before training starts
        eval_interval: Run evaluation every N optimizer steps (None = only at end)
        eval_at_end: Run evaluation after training ends
    """
    datasets: List[str] = field(default_factory=lambda: ["wikitext", "c4"])
    max_samples: int = 1024
    max_length: int = 512
    batch_size: int = 4
    # Periodic evaluation settings
    eval_at_start: bool = True
    eval_interval: Optional[int] = None  # Every N steps (None = disabled)
    eval_at_end: bool = True


class EdgeMode(str, Enum):
    """Edge mode for distributed training.

    Determines where embedding, LM head, and loss computation run:
    - server: Embedding, LM head, and loss on server (backbone process)
    - edge: Embedding, LM head, and loss on edge (connector process)
    """
    SERVER = "server"
    EDGE = "edge"


@dataclass
class TopKCompressionConfig:
    """Configuration for top-k gradient compression.

    Top-k compression keeps only the k largest magnitude gradients, significantly
    reducing communication bandwidth. Error feedback (residual accumulation)
    helps recover lost information over time.

    Compression ratio depends on k:
    - k=0.01 (1%): ~50-100x compression
    - k=0.05 (5%): ~10-20x compression
    - k=0.1 (10%): ~5-10x compression

    Attributes:
        enabled: Master switch to enable/disable top-k compression
        k: Number of elements to keep. If float in (0, 1), treated as fraction.
           If integer > 1, treated as absolute count.
        residual_accumulation: Whether to accumulate residuals for error feedback.
           Helps recover information lost during compression.
        apply_to_activations: Apply top-k to activation tensors (forward pass)
        apply_to_gradients: Apply top-k to gradient tensors (backward pass)
        combine_with_int8: Also quantize kept values to INT8 for ~44x compression
    """
    enabled: bool = False
    k: float = 0.01  # Keep top 1% by default
    residual_accumulation: bool = True
    apply_to_activations: bool = False  # Usually not useful for activations
    apply_to_gradients: bool = True  # Main use case
    combine_with_int8: bool = False  # Combine top-k with INT8 quantization

    def __post_init__(self):
        if self.k <= 0:
            raise ValueError("k must be positive")
        # If k > 1.0, it's an absolute count, which is valid

    def get_k_for_tensor(self, num_elements: int) -> int:
        """Get the actual k value for a tensor with given number of elements.

        Args:
            num_elements: Total number of elements in tensor

        Returns:
            Number of elements to keep
        """
        if isinstance(self.k, float) and self.k <= 1.0:
            # k is a fraction
            return max(1, int(self.k * num_elements))
        else:
            # k is an absolute count
            return min(int(self.k), num_elements)


@dataclass
class CommunicationQuantizationConfig:
    """Configuration for INT8 quantization of network communication.

    INT8 quantization reduces communication bandwidth by ~50% for bf16/fp16 tensors.
    This is especially useful for distributed training where network bandwidth
    is a bottleneck.

    The quantization uses symmetric per-tensor quantization:
    - scale = max(abs(tensor)) / 127
    - quantized = round(tensor / scale).clamp(-128, 127)
    - dequantized = quantized * scale

    Attributes:
        enabled: Master switch to enable/disable quantization
        quantize_activations: Quantize activation tensors (forward pass)
        quantize_gradients: Quantize gradient tensors (backward pass)
    """
    enabled: bool = False
    quantize_activations: bool = True
    quantize_gradients: bool = True

    def __post_init__(self):
        # If master switch is off, disable all quantization
        if not self.enabled:
            # Don't modify the values - just note that they won't be used
            pass


@dataclass
class DistributedConfig:
    """Configuration for real distributed edge-server communication.

    When enabled, this replaces the simulated time.sleep() delays with actual
    TCP socket communication between server (backbone) and edge (connectors) processes.

    Architecture (server mode - default):
        Server Process: Runs embedding, frozen backbone, LM head, loss on GPU(s)
        Edge Process: Runs trainable connectors on separate GPU

    Architecture (edge mode):
        Server Process: Runs only frozen backbone transformer layers
        Edge Process: Runs embedding, connectors, LM head, and loss computation

    Usage:
        1. Start edge server: python scripts/edge_training_server.py --config config.yaml
        2. Run training: python scripts/distributed_train.py --config config.yaml
    """

    enabled: bool = False
    # TCP communication settings
    host: str = "localhost"
    base_port: int = 50000  # Each connector gets base_port + source_layer
    # Additional simulated latency on top of real network latency (ms)
    # Useful for simulating WAN conditions on local network
    added_latency_ms: float = 0.0
    # Edge device settings
    edge_device: str = "cuda:0"  # Device for edge computations
    # Connection settings
    timeout: float = 60.0  # Socket timeout in seconds
    tcp_nodelay: bool = True  # Disable Nagle's algorithm for lower latency

    # Edge mode: where embedding/lm_head/loss are computed
    # "server" (default): embedding, lm_head, loss on server (backbone process)
    # "edge": embedding, lm_head, loss on edge (connector process)
    edge_mode: str = "server"

    # Async mode: overlap backbone computation with edge communication
    # When True, uses AsyncTrainingEdgeClient for non-blocking sends
    async_mode: bool = False

    # INT8 quantization for communication compression
    # Reduces bandwidth by ~50% for bf16/fp16 tensors
    quantization: CommunicationQuantizationConfig = field(default_factory=CommunicationQuantizationConfig)

    # Top-k gradient compression
    # Keeps only k largest magnitude gradients for significant bandwidth reduction
    topk: TopKCompressionConfig = field(default_factory=TopKCompressionConfig)

    def __post_init__(self):
        if self.base_port < 1024 or self.base_port > 65000:
            raise ValueError(f"base_port must be between 1024 and 65000: {self.base_port}")
        if self.added_latency_ms < 0:
            raise ValueError("added_latency_ms must be non-negative")
        if self.timeout <= 0:
            raise ValueError("timeout must be positive")
        if self.edge_mode not in ["server", "edge"]:
            raise ValueError(f"Invalid edge_mode: {self.edge_mode}. Must be 'server' or 'edge'")
        # Parse quantization config if dict
        if isinstance(self.quantization, dict):
            self.quantization = CommunicationQuantizationConfig(**self.quantization)
        # Parse top-k config if dict
        if isinstance(self.topk, dict):
            self.topk = TopKCompressionConfig(**self.topk)


@dataclass
class CollaborativeConfig:
    """Configuration for collaborative inference with simulated or real edge devices.

    Supports two modes:
    1. Simulated (distributed.enabled=False): Uses time.sleep() to simulate network delays
    2. Distributed (distributed.enabled=True): Uses real TCP communication between processes
    """

    enabled: bool = False
    num_edge_devices: int = 1  # Number of simulated edge devices
    edge_compute_device: str = "cpu"  # Device for edge computations ("cpu" or "cuda:N")

    # Network simulation parameters (used when distributed.enabled=False)
    min_latency_ms: float = 10.0  # Minimum network latency in milliseconds
    max_latency_ms: float = 100.0  # Maximum network latency in milliseconds
    bandwidth_mbps: float = 100.0  # Simulated bandwidth in Mbps
    jitter_factor: float = 0.1  # Random jitter as fraction of latency
    packet_loss_rate: float = 0.0  # Probability of packet loss (0-1)

    # Performance settings
    simulate_delays: bool = False  # Whether to actually sleep (False = fast training)

    # Strategy for splitting
    strategy: str = "connector_only"  # connector_only, layer_split, pipeline

    # Logging
    log_communication_stats: bool = True
    save_communication_report: bool = True

    # Real distributed communication (replaces simulation when enabled)
    distributed: DistributedConfig = field(default_factory=DistributedConfig)

    def __post_init__(self):
        if self.strategy not in ["connector_only", "layer_split", "pipeline"]:
            raise ValueError(f"Invalid collaborative strategy: {self.strategy}")
        if self.min_latency_ms < 0 or self.max_latency_ms < 0:
            raise ValueError("Latency values must be non-negative")
        if self.min_latency_ms > self.max_latency_ms:
            raise ValueError("min_latency_ms must be <= max_latency_ms")
        if self.bandwidth_mbps <= 0:
            raise ValueError("bandwidth_mbps must be positive")
        if isinstance(self.distributed, dict):
            self.distributed = DistributedConfig(**self.distributed)


@dataclass
class ExperimentConfig:
    """Complete experiment configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    connectors: ConnectorConfig = field(default_factory=ConnectorConfig)
    data: DataConfig = field(default_factory=DataConfig)
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    reference_eval: ReferenceEvalConfig = field(default_factory=ReferenceEvalConfig)
    collaborative: CollaborativeConfig = field(default_factory=CollaborativeConfig)

    def __post_init__(self):
        """Convert dict fields to dataclass instances."""
        if isinstance(self.model, dict):
            self.model = ModelConfig(**self.model)
        if isinstance(self.training, dict):
            self.training = TrainingConfig(**self.training)
        if isinstance(self.connectors, dict):
            self.connectors = ConnectorConfig(**self.connectors)
        if isinstance(self.data, dict):
            self.data = DataConfig(**self.data)
        if isinstance(self.hardware, dict):
            self.hardware = HardwareConfig(**self.hardware)
        if isinstance(self.logging, dict):
            self.logging = LoggingConfig(**self.logging)
        if isinstance(self.reference_eval, dict):
            self.reference_eval = ReferenceEvalConfig(**self.reference_eval)
        if isinstance(self.collaborative, dict):
            self.collaborative = CollaborativeConfig(**self.collaborative)

    def validate(self) -> List[str]:
        """
        Validate configuration and return list of errors.

        Returns:
            List of error messages (empty if valid)
        """
        errors = []

        # Validate model
        if self.model.name not in ["qwen3", "llama"]:
            errors.append(f"Invalid model name: {self.model.name}")

        # Validate training
        if self.training.learning_rate <= 0:
            errors.append(f"Learning rate must be positive: {self.training.learning_rate}")
        if self.training.batch_size <= 0:
            errors.append(f"Batch size must be positive: {self.training.batch_size}")

        # Validate data
        valid_datasets = [
            "wikitext", "aya-sft", "c4",
            "finemath", "fineweb2hq",  # Text datasets (base model)
            "openthoughts", "magpie",  # SFT datasets (instruct model)
        ]
        if self.data.dataset not in valid_datasets:
            errors.append(f"Invalid dataset: {self.data.dataset}. Must be one of {valid_datasets}")

        # Validate that instruct model is used with SFT datasets
        sft_datasets = ["openthoughts", "magpie"]
        if self.data.dataset in sft_datasets and not self.model.use_instruct:
            errors.append(
                f"Dataset '{self.data.dataset}' requires instruct model. "
                f"Set model.use_instruct: true in config."
            )

        return errors
