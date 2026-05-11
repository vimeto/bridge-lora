# Architecture Overview

This document provides a high-level overview of the codebase architecture.

## Core Concept

**Skip-Layer Connectors** enable transformer layers to be skipped during inference while maintaining performance. A connector is a small neural network that bridges the gap between non-adjacent layers.

```
Layer N → Skip Connector → Layer N+k (skip distance = k)
```

## Directory Structure

```
bridge-lora/
├── src/                    # Core implementation
│   ├── models/             # Transformer models
│   ├── connectors/         # Skip connector implementations
│   ├── config/             # Configuration system
│   ├── data/               # Dataset loaders
│   ├── training/           # Training infrastructure
│   ├── evaluation/         # Evaluation metrics
│   ├── collaborative/      # Distributed inference
│   └── utils/              # Utilities
├── tests/                  # Test suite
├── scripts/                # Training/evaluation scripts
├── configs/                # YAML configurations
├── analysis/               # Data analysis and figures
└── docs/                   # Documentation
```

## Key Components

### 1. Models (`src/models/`)

**Base Components** ([base.py](../src/models/base.py))
- `RMSNorm`: Root Mean Square normalization
- `RotaryEmbedding`: RoPE positional encoding
- `GroupedQueryAttention`: GQA with KV head sharing
- `SwiGLU`: Gated feed-forward network
- `TransformerBlock`: Single transformer layer

**Model Implementations**
- [qwen3.py](../src/models/qwen3.py) - Qwen3-4B (36 layers, 4B params)
- [llama.py](../src/models/llama.py) - Llama-3.2-3B (28 layers, 3.2B params)
- [skip_qwen3.py](../src/models/skip_qwen3.py) - Qwen3 with skip connectors
- [skip_llama.py](../src/models/skip_llama.py) - Llama with skip connectors

**Model Configurations** ([config.py](../src/models/config.py))
- `Qwen3Config`: head_dim=128, use_qk_norm=True, rope_theta=1M
- `LlamaConfig`: head_dim=128, rope_theta=500K

### 2. Connectors (`src/connectors/`)

Three connector types with different parameter/performance tradeoffs:

**LoRA Connector** ([lora.py](../src/connectors/lora.py))
- Low-rank adaptation matrices: `h = x + BA(x)` where B, A are low-rank
- Parameters: ~10K-40K per connector (rank ∈ {2, 4, 8, 16})
- Best for: Lightweight, fast training

**FFN Connector** ([ffn.py](../src/connectors/ffn.py))
- Gated Linear Unit (GLU) feed-forward network
- Standard: `h = W_down(SiLU(W_gate(x)) ⊙ W_up(x))`
- Parameters: ~390K-650K per connector
- Best for: Balanced expressiveness

**Transformer Connector** ([transformer.py](../src/connectors/transformer.py))
- Mini transformer block with attention + FFN
- Full self-attention over skip connection
- Parameters: ~1-2M per connector
- Best for: Maximum expressiveness, long skip distances

**Factory** ([factory.py](../src/connectors/factory.py))
- Dynamic connector creation from config
- Supports mixed strategies (different connectors per layer)

### 3. Configuration System (`src/config/`)

**YAML-based configuration** with validation and merging:

[schema.py](../src/config/schema.py) - Dataclass definitions:
- `TrainingConfig`: learning rate, batch size, epochs, scheduler
- `ConnectorConfig`: type, skip_distance, strategy
- `LoRAConfig`, `FFNConfig`, `TransformerConfig`: connector-specific
- `ExperimentConfig`: full experiment specification

[parser.py](../src/config/parser.py) - YAML parsing and validation

**Skip Strategies:**
1. **Uniform**: Same skip distance throughout (e.g., every 2 layers)
2. **Mixed**: Different connectors per layer range
3. **Custom**: Explicit source→target mappings

### 4. Data Loaders (`src/data/`)

[sft_loaders.py](../src/data/sft_loaders.py):
- `AyaSFTDataset`: Multilingual instruction-following (~9.8K samples)
- Languages: Finnish, Swedish, English, Spanish
- Format: instruction + response pairs

[lm_loaders.py](../src/data/lm_loaders.py):
- `WikiTextDataset`: Language modeling benchmark
- `C4Dataset`: Large-scale web text (streaming)

### 5. Training (`src/training/`)

Training loop implementation with:
- Parameter freezing (only train connectors)
- Learning rate scheduling (cosine, linear warmup)
- Gradient clipping and accumulation
- Checkpoint saving/loading
- WandB logging integration

### 6. Evaluation (`src/evaluation/`)

Evaluation metrics:
- Perplexity on held-out sets
- Per-token loss
- Cross-entropy loss
- Inference speed (tokens/sec)

### 7. Collaborative Inference (`src/collaborative/`)

Distributed edge-backbone setup:
- Edge device: Runs early layers + skip connector
- Backbone server: Runs remaining layers
- Communication: Hidden state transfer over network
- Latency tolerance analysis

## Data Flow

### Training Pipeline

```
1. Load Config (YAML)
   ↓
2. Initialize Model + Connectors
   ↓
3. Load Dataset (Aya-SFT/WikiText/C4)
   ↓
4. Training Loop:
   - Forward pass through model with skips
   - Compute loss (next token prediction)
   - Backward pass (only update connectors)
   - Log metrics
   ↓
5. Save Checkpoint
   ↓
6. Evaluate on validation set
```

### Inference Pipeline

```
1. Load Model + Trained Connectors
   ↓
2. Input Text → Tokenization
   ↓
3. Forward Pass:
   - Layer 0, 1, ..., N-1
   - At layer N: Use skip connector → Layer N+k
   - Continue: Layer N+k+1, ..., final
   ↓
4. Output Logits → Sample Next Token
   ↓
5. Repeat for generation
```

## Model Details

### Qwen3-4B Specifics

**Critical Implementation Details:**
1. **Q/K Normalization**: Must apply RMSNorm to Q and K after projection, before transpose
2. **Non-standard head_dim**: Uses 128 instead of hidden_size/num_heads (80)
3. **High RoPE theta**: 1M instead of standard 10K (for long context)

### Parameter Freezing

During training, we freeze:
- Embedding layers
- All transformer blocks
- Output projection (LM head)

We train only:
- Skip connector parameters
- Optional: LoRA adapters in embeddings

This reduces trainable parameters to ~0.01% of total model size.

## Testing

Test organization ([tests/](../tests/)):
- `test_components.py`: Base transformer components (14 tests)
- `test_models.py`: Full model tests (7 tests)
- `test_config.py`: Configuration system (17 tests)
- `test_new_connectors.py`: Connector tests (21 tests)
- `test_lora_connector.py`: LoRA-specific tests (7 tests)

**Total: 66 tests, 100% passing**

Run tests:
```bash
pytest tests/ -v
```

## Scripts

Main scripts in [scripts/](../scripts/):

**Training:**
- `train_lora.py`: Main training script (supports all connector types)
- `distributed_train.py`: Multi-node distributed training
- `edge_mode_train.py`: Edge device training mode

**Evaluation:**
- `evaluate_benchmarks.py`: Evaluate on standard benchmarks
- `evaluate_parallel.py`: Parallel evaluation across configs

**Testing:**
- `test_configs.py`: Validate YAML configurations
- `test_aya_dataset.py`: Test dataset loading

**Utilities:**
- `download_models.py`: Download HuggingFace models
- `download_and_infer.py`: Download and run inference demo

## Configuration Examples

See [configs/experiments/](../configs/experiments/):

**`aya_lora_rank4.yaml`** - LoRA rank-4 connector
```yaml
model:
  name: qwen3
connectors:
  type: lora
  skip_distance: 2
  config:
    rank: 4
    alpha: 8.0
```

**`aya_mixed_strategy.yaml`** - Mixed connectors per layer
```yaml
connectors:
  strategy: mixed
  layers:
    - {start: 0, end: 11, type: lora, config: {rank: 2}}
    - {start: 12, end: 23, type: ffn, config: {hidden_dim: 512}}
    - {start: 24, end: 35, type: transformer, config: {num_heads: 4}}
```

## Design Principles

1. **Modularity**: Connectors are independent, swappable components
2. **Configuration-driven**: All experiments specified in YAML
3. **Type Safety**: Pydantic dataclasses for configs
4. **Testability**: Comprehensive test coverage
5. **Reproducibility**: Versioned configs, deterministic training

## Extension Points

To add a new connector type:

1. Create `src/connectors/my_connector.py`
2. Add config to `src/config/schema.py`
3. Register in `src/connectors/factory.py`
4. Add tests in `tests/test_new_connectors.py`
5. Create example config in `configs/experiments/`

## Performance Considerations

**Memory:**
- Skip connectors add minimal memory overhead (<1% of model size)
- Main bottleneck: Base model activation storage

**Speed:**
- LoRA: ~5% overhead per skip
- FFN: ~10% overhead per skip
- Transformer: ~20% overhead per skip

**Training:**
- Only connectors trained → fast convergence (~1K steps)
- Smaller learning rates needed (1e-4 to 1e-5)
- Works well with small batch sizes (4-8)

## Related Documentation

- [DATA_FILES.md](DATA_FILES.md) - Data file descriptions
- [README.md](../README.md) - Quick start guide
- [pyproject.toml](../pyproject.toml) - Dependencies
