# BridgeLoRA

**Privacy-preserving collaborative skip-layer connectors for efficient transformer fine-tuning at the edge.**

BridgeLoRA fine-tunes large language models across an edge-cloud split by training small *skip connectors* that bridge multiple frozen transformer layers at once. The edge device holds the connector parameters, optimizer state, and (in Edge Fine-tuning Mode) the data and labels; the server hosts the frozen backbone. Bridging $d > 1$ layers reduces synchronization points from $O(L)$ to $O(L/d)$ for an $L$-layer model and creates opportunities for computation–communication overlap.

This repository contains the reference implementation, training/inference protocols, experiment configurations, and analysis code accompanying the paper:

> **BridgeLoRA: Privacy-preserving Collaborative Skip-Layer Connectors for Efficient Transformer Fine-tuning at the Edge.**
> Vilhelm Toivonen, Xiang Su, Xiaoli Liu, Sasu Tarkoma, Pan Hui.

## Key results

On the Aya multilingual SFT dataset with Llama-3.2-3B (28 layers) and Qwen3-4B (36 layers):

- **Quality.** Skip *Transformer* and *GLU-FFN* connectors at gap-2 reach **1.47 validation loss on Llama-3.2-3B**, outperforming standard LoRA on all layers (1.66) while training **2.7 %** of parameters. Skip LoRA matches or exceeds standard LoRA at every rank evaluated, despite using roughly half as many adapters.
- **Latency tolerance.** On a distributed testbed (LUMI, AMD MI250X, TCP), validation loss stays flat at ≈1.85 from 0–500 ms added latency; only wall-clock time scales (+44.5 % at 500 ms). Skip distance directly controls the round-trip count: gap-15 reduces sync points by 85 % at a 0.10–0.12 loss cost.
- **Bandwidth.** Top-K sparsification at 5 % gives 75 % bandwidth reduction with 0.3 % quality loss; INT8 + Top-K 1 % gives **40× compression with 0.9 % quality loss**.
- **Placement.** Fan-in placement (all connectors target the final layer) enables computation–communication overlap and reduces measured end-to-end bandwidth by 7× versus uniform placement at a moderate (0.35–0.53 loss) quality cost.
- **Architecture sensitivity.** Llama-3.2-3B beats Qwen3-4B by Δ0.12–0.13 across all connector types, consistent with shallower-and-wider backbones being easier to bridge (though we cannot fully disentangle depth from pretraining-data and tokenizer differences).

See the paper for the full set of tables, ablations, and the formal threat model.

## How it works

A skip connector $C_{i\to j}$ maps hidden states across $d = j - i$ frozen layers:

$$h_j \leftarrow h_j + C_{i\to j}(h_i)$$

The frozen layers between $i$ and $j$ continue to run and produce $h_j$; the connector learns an additive, task-specific correction that is added on top of the frozen output. Three connector families are implemented, spanning an expressiveness gradient:

| Connector | Form | Params (Llama gap-2, 13 conn.) |
|---|---|---|
| **LoRA** | $h \cdot A \cdot B \cdot (\alpha/r)$, $B$ zero-init | 0.32–1.3 M total |
| **GLU-FFN** | $\text{SiLU}(hW_g) \odot (hW_u)\,W_d$, $W_d$ zero-init | 24–192 M (1/8× → full) |
| **Transformer** | self-attention block (RMSNorm, GQA-style), optional FFN, output projection zero-init | 82 M (8 heads) |

Two operational modes are supported:

- **Edge Fine-tuning Mode** (maximum privacy): the edge holds the embedding, LM head, connectors, optimizer, and labels; the server only sees frozen-backbone activations and their gradients.
- **Cloud Offloading Mode** (maximum efficiency): embeddings and the loss move to the server; connectors and their gradients still stay on the edge. The server streams activations to the edge while the edge computes connector deltas, pipelining communication and compute.

Two placement strategies are supported:

- **Uniform** — connectors at regular intervals (e.g. every $d$ layers). Higher quality, more sync points.
- **Fan-in** — all connectors target a single layer (typically the last). Batches transfers into one synchronization event; $\mathcal{O}(1)$ sync points.

Bandwidth optimizations available across both modes:

- INT8 quantization of transmitted activations (50 % reduction, no measurable quality loss).
- Top-K gradient sparsification (transmit only the top $k$% magnitudes plus indices).

## Installation

```bash
# Recommended: uv (fast resolver, locked install)
uv sync

# Or pip
pip install -e ".[test,dev]"
```

Python 3.9 – 3.13 supported. CUDA, Apple Silicon (Metal/MPS), and CPU are all detected automatically. For 4-bit / 8-bit quantization on CUDA, install the optional `cuda` extra (`bitsandbytes`).

Hugging Face Hub credentials are required to download Llama-3.2-3B (gated) and Qwen3-4B. Export `HF_TOKEN` before training, or run `huggingface-cli login`. Weights & Biases is optional; set `WANDB_API_KEY` to enable logging or set `training.wandb_project: null` in your config to disable.

## Quick start

Single-process training with a YAML config:

```bash
python -m scripts.train_lora --config configs/experiments/aya_lora_rank4.yaml
```

CLI overrides:

```bash
python -m scripts.train_lora \
    --config configs/experiments/aya_lora_rank4.yaml \
    --override training.learning_rate=0.0002 \
    --override training.batch_size=8 \
    --override training.wandb_project=null
```

Validate every config under `configs/experiments/`:

```bash
python -m scripts.test_configs
```

Run the test suite:

```bash
pytest tests/ -v
```

## Distributed (edge ↔ server) training

The distributed trainer exchanges activations and connector gradients over TCP. Two processes run concurrently and share the same YAML config:

- **Edge process** — `scripts/edge_training_server.py` — listens on a TCP port, holds the trainable connectors, runs the optimizer, and (in Edge Fine-tuning Mode) keeps data, embeddings, and the LM head.
- **Server process** — `scripts/distributed_train.py` — drives training, runs the frozen backbone, and connects to the edge over TCP. With DDP, this side can be replicated across multiple GPUs.

```bash
# Terminal 1: edge node (binds to <host>:<base-port>)
python scripts/edge_training_server.py \
    --config configs/experiments/distributed/transformer_gap15_distributed.yaml \
    --host 0.0.0.0 --base-port 50000

# Terminal 2: server node (connects to the edge)
python scripts/distributed_train.py \
    --config configs/experiments/distributed/transformer_gap15_distributed.yaml \
    --host <edge-host> --base-port 50000
```

Useful knobs in the distributed configs (see `src/config/schema.py` for the full list):

- `collaborative.distributed.edge_mode`: `edge` (Edge Fine-tuning Mode — embeddings/LM head/loss on edge) or `server` (Cloud Offloading Mode).
- `collaborative.distributed.added_latency_ms`: simulated added one-way latency on top of real network latency.
- `collaborative.distributed.quantization.enabled` + `quantize_activations` / `quantize_gradients`: symmetric per-tensor INT8.
- `collaborative.distributed.topk.enabled` + `topk.k`: keep only the top-$k$ gradients by magnitude (fraction in `(0, 1]` or absolute count). `topk.combine_with_int8` stacks INT8 on top.
- `connectors.strategy`: `uniform`, `mixed`, or `custom` (the last is how fan-in placement is expressed).

A standalone smoke test exercising both halves on one machine:

```bash
python scripts/test_distributed_local.py \
    --config configs/experiments/distributed/smoke_test_gap15.yaml
```

## Configuration system

All training runs are driven by a single YAML schema (see `src/config/schema.py`). Examples:

Uniform LoRA, skip-distance 2:

```yaml
model:
  name: qwen3                  # qwen3 | llama
training:
  learning_rate: 1.0e-4
  epochs: 3
  batch_size: 4
  grad_accum_steps: 8
  scheduler: { type: cosine, warmup_pct: 0.1 }
connectors:
  type: lora
  skip_distance: 2
  strategy: uniform            # uniform | mixed | custom
  config: { rank: 4, alpha: 8.0 }
data:
  dataset: aya-sft
  languages: [Finnish, Swedish, English, Spanish]
  max_length: 512
```

Mixed strategy (different connector per layer band):

```yaml
connectors:
  strategy: mixed
  layers:
    - { start: 0,  end: 11, type: lora,        config: { rank: 2 } }
    - { start: 12, end: 23, type: ffn,         config: { hidden_dim: 512 } }
    - { start: 24, end: 35, type: transformer, config: { num_heads: 8 } }
```

Fan-in placement (sources `{1,3,5}` → last block):

```yaml
connectors:
  strategy: custom
  layers:
    - { source: 1, target: -1, type: transformer, config: { num_heads: 8 } }
    - { source: 3, target: -1, type: transformer, config: { num_heads: 8 } }
    - { source: 5, target: -1, type: transformer, config: { num_heads: 8 } }
```

The full set of configs from the paper lives under `configs/experiments/`:

- `final/`: best configurations per connector/gap/placement combination.
- `ablations/`: hyperparameter sweeps (LoRA rank, FFN width, transformer heads, connector count).
- `baselines/`: full fine-tuning, standard LoRA, sparse LoRA (no skip).
- `distributed/`: edge/cloud-mode configs, latency sweep, INT8 / Top-K compression.
- `embedding/`: ablations testing whether embeddings can be approximated.
- `datasets/`: cross-domain runs on FineMath, FineWeb2-HQ, OpenThoughts, Magpie.

## Default recipe

From the configuration-guidance ablation (Section 5.4 of the paper):

1. **Default.** Transformer connector at gap-2 with 8 attention heads.
2. **If bandwidth- or latency-constrained.** Increase to gap-15 (–85 % round-trips, +0.10–0.12 loss), or switch to fan-in placement for $\mathcal{O}(1)$ sync points at +0.35 loss.
3. **If parameter- or memory-constrained.** Drop to GLU-FFN at 1/4× hidden dim. Use LoRA only when GLU-FFN is unaffordable.
4. **Combine** INT8 quantization with Top-K 1 % gradient sparsification for ~40× bandwidth reduction at <1 % quality loss.

## Hyperparameter defaults

| Setting | LoRA | GLU-FFN | Transformer |
|---|---|---|---|
| Learning rate | 1 × 10⁻⁴ | 1 × 10⁻⁴ | 5 × 10⁻⁵ |
| Default config | rank 4, α=8 | 1/4× hidden | 8 heads |
| Sweet spot for quality | rank 16 | 1/2× hidden | 8 heads |

Sequence length 512, AdamW (β₁=0.9, β₂=0.999, wd=0.01), bf16, batch size 4 with 8-step gradient accumulation (effective 256 across 8 GPUs with DDP), 3 epochs with cosine schedule and 10 % warmup.

## Repository layout

```
bridge-lora/
├── src/
│   ├── models/             # Custom Qwen3-4B and Llama-3.2-3B implementations
│   │                       #   (verified to match HuggingFace output bit-for-bit)
│   ├── connectors/         # LoRA, GLU-FFN, Transformer skip connectors
│   ├── collaborative/      # Edge/cloud trainers, TCP communication, quantization
│   ├── config/             # YAML parser + Pydantic schema
│   ├── data/               # Aya-SFT, WikiText, FineMath, etc.
│   ├── training/           # Training loop, checkpoint I/O
│   └── utils/              # Device, skip mappings, wandb setup, HF cache
├── scripts/                # Training, distributed inference, SLURM launchers
├── configs/experiments/    # All experiment configs (mirrors the paper)
├── analysis/               # Figure and table generation from W&B exports
├── tests/                  # 100+ tests covering connectors, models, distributed
├── docs/ARCHITECTURE.md    # Implementation deep-dive
└── docs/DATA_FILES.md      # Description of analysis/data/*
```

## HPC / SLURM

LUMI-style launch scripts are in `scripts/lumi_*.sh` and `scripts/slurm_*.sh`. They are templates: edit `#SBATCH --account=YOUR_SLURM_ACCOUNT` and any environment-specific paths before submitting.

```bash
sbatch scripts/slurm_train.sh configs/experiments/final/transformer_full_gap2.yaml
```

`scripts/setup_hpc_env.sh` configures `HF_HOME`, `HF_DATASETS_CACHE`, and `WANDB_DIR` onto a scratch filesystem; source it before submitting jobs.

## Reproducing the paper figures

Raw W&B exports used to render the paper figures are committed under `analysis/data/` and `analysis/paper_figures/all_export_runs.csv`. To re-render:

```bash
python analysis/create_paper_figures.py
# outputs to analysis/paper_figures/
```

To re-fetch the data from W&B (needs `WANDB_API_KEY` and access to the project):

```bash
python analysis/fetch_wandb_data.py
python analysis/fetch_export_runs.py
python analysis/fetch_compression_data.py
```

## Citation

```bibtex
@inproceedings{toivonen2026bridgelora,
  title     = {BridgeLoRA: Privacy-preserving Collaborative Skip-Layer Connectors
               for Efficient Transformer Fine-tuning at the Edge},
  author    = {Toivonen, Vilhelm and Su, Xiang and Liu, Xiaoli and
               Tarkoma, Sasu and Hui, Pan},
  year      = {2026},
}
```

## License

MIT — see [LICENSE](./LICENSE).
