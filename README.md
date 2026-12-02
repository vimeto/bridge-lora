# BridgeLoRA

**Collaborative skip-layer connectors for transformer fine-tuning across an edge-cloud split, with every trainable parameter kept on the edge device.**

[**Project page**](https://vimeto.github.io/bridge-lora/) · [Paper](https://vimeto.github.io/bridge-lora/#abstract) · [Cite](https://vimeto.github.io/bridge-lora/#bibtex)

BridgeLoRA fine-tunes an LLM across an edge↔cloud split by training small *skip connectors* that bridge multiple frozen transformer layers at once. Bridging $d > 1$ layers cuts synchronization points from $O(L)$ to $O(L/d)$ with strided placement. The trainable connectors and their gradients stay on the edge device (and, in Edge Fine-tuning Mode, the labels and the loss) while the server hosts the frozen backbone. The server still receives activations. Later analysis shows the transmitted activations reveal the inputs, so the property is device-local state (the trainable parameters, their gradients and the optimizer state never leave the device), not input privacy.

> **BridgeLoRA: Privacy-preserving Collaborative Skip-Layer Connectors for Efficient Transformer Fine-tuning at the Edge.**
> Vilhelm Toivonen, Xiang Su, Xiaoli Liu, Sasu Tarkoma, Pan Hui.

The title is the published ICDCS 2026 title. Later analysis shows the transmitted activations reveal the inputs, so the property is device-local state (the trainable parameters, their gradients and the optimizer state never leave the device), not input privacy.

## Key results

On Aya multilingual SFT with Llama-3.2-3B and Qwen3-4B:

- **Quality.** Transformer / GLU-FFN connectors at gap-2 reach **1.47 val loss on Llama-3.2-3B** vs. 1.66 for standard LoRA on every layer. The Transformer checkpoint trains about 12.7 % of parameters: 409M in 26 dense-overlap Transformer connectors at gap 2 (FFN width 1024), over the 3.21B backbone. Skip LoRA matches or beats standard LoRA at every rank tested.
- **Latency tolerance.** Validation loss is flat at ≈1.85 from 0–500 ms added latency; only wall-clock scales (+44.5 % at 500 ms). In the strided protocol, gap 15 cuts round-trips 85 % (13 to 2 connectors on Llama). The dense-overlap quality checkpoints lose 0.10–0.12 from gap 2 to gap 15.
- **Bandwidth.** Top-K 5 % → 75 % reduction at +0.3 % loss. INT8 + Top-K 1 % → **22× gradient compression at +0.9 % loss** (95.5 % fewer gradient bytes).
- **Placement.** Fan-in (all connectors target the last layer) gives 7× bandwidth reduction at +0.35–0.53 loss.

**Corrections to the published paper.** The paper reports 2.7 % of parameters and 40× compression. Both are wrong. Its parameter table undercounted Transformer and GLU-FFN connectors, and its quality checkpoints use a dense-overlap layout (26 connectors on Llama-3.2-3B at gap 2, not 13). Its compression ratio counted half of the 8-byte index of each kept element. The corrected figures are about 12.7 % and 22×. The [project page](https://vimeto.github.io/bridge-lora/#corrections) lists the corrections.

## How it works

$$h_j \leftarrow h_j + C_{i\to j}(h_i)$$

A skip connector $C_{i\to j}$ learns an additive, task-specific correction across $d = j - i$ frozen layers, which continue to run. Three families span an expressiveness gradient:

| Connector | Form | Params per connector (Llama-3.2-3B) |
|---|---|---|
| **LoRA** | $h \cdot A B \cdot (\alpha/r)$, $B$ zero-init | 25–98 K (r = 4–16) |
| **GLU-FFN** | $\text{SiLU}(hW_g) \odot (hW_u)\,W_d$, $W_d$ zero-init | 3.55–28.32 M (1/8× to full width, with LayerNorm) |
| **Transformer** | self-attention block + optional FFN, output projection zero-init | 15.7 M (8 heads, FFN width 1024) to 50.3 M (16 heads, FFN width 4096) |

**Modes.** *Edge Fine-tuning* keeps the embeddings, LM head, connectors, optimizer state, labels and loss on the edge. The server receives the embedding output, the frozen-backbone activations, the connector outputs and their gradients. *Cloud Offloading* moves the embeddings and the loss to the server, so the server also receives the token ids and labels. It is faster. In both modes the trainable connectors and their gradients stay on the edge. Later analysis shows the transmitted activations reveal the inputs, so the property is device-local state (the trainable parameters, their gradients and the optimizer state never leave the device), not input privacy.

**Placement.** *Uniform* (every $d$ layers — higher quality) or *Fan-in* (all targets at one layer — $\mathcal{O}(1)$ sync points).

## Install

```bash
uv sync                          # or: pip install -e ".[test,dev]"
```

Python 3.9–3.13. CUDA / Apple Silicon / CPU auto-detected. Hugging Face Hub access required for Llama-3.2-3B (gated) and Qwen3-4B — export `HF_TOKEN` or run `huggingface-cli login`. Weights & Biases is optional (`training.wandb_project: null` to disable).

## Quick start

```bash
python -m scripts.train_lora --config configs/experiments/aya_lora_rank4.yaml
python -m scripts.train_lora --config <cfg> --override training.learning_rate=2e-4
python -m scripts.test_configs           # validate every config
pytest tests/ -v
```

## Distributed (edge ↔ server)

Two TCP processes share one YAML config:

```bash
# Terminal 1: edge — connectors, optimizer, (optionally) embeddings/LM head/loss
python scripts/edge_training_server.py \
    --config configs/experiments/distributed/transformer_gap15_distributed.yaml \
    --host 0.0.0.0 --base-port 50000

# Terminal 2: server — frozen backbone (DDP-replicated across local GPUs)
python scripts/distributed_train.py \
    --config configs/experiments/distributed/transformer_gap15_distributed.yaml \
    --host <edge-host> --base-port 50000
```

Single-machine smoke test: `python scripts/test_distributed_local.py --config configs/experiments/distributed/smoke_test_gap15.yaml`.

Distributed knobs (`src/config/schema.py`): `collaborative.distributed.edge_mode` (`edge` | `server`), `added_latency_ms`, `quantization.enabled`, `topk.enabled` + `topk.k` (+ `combine_with_int8`), and `connectors.strategy` (`uniform` | `mixed` | `custom`, the last for fan-in).

## Configs

```yaml
# Uniform LoRA, skip-2
model: { name: qwen3 }                       # qwen3 | llama
training:
  learning_rate: 1.0e-4
  epochs: 3
  batch_size: 4
  grad_accum_steps: 8
  scheduler: { type: cosine, warmup_pct: 0.1 }
connectors:
  type: lora
  skip_distance: 2
  strategy: uniform                          # uniform | mixed | custom
  config: { rank: 4, alpha: 8.0 }
data: { dataset: aya-sft, max_length: 512 }
```

Fan-in (sources $\{1,3,5\}$ → last block):

```yaml
connectors:
  strategy: custom
  layers:
    - { source: 1, target: -1, type: transformer, config: { num_heads: 8 } }
    - { source: 3, target: -1, type: transformer, config: { num_heads: 8 } }
    - { source: 5, target: -1, type: transformer, config: { num_heads: 8 } }
```

All paper configurations live under `configs/experiments/{final,ablations,baselines,distributed,embedding,datasets}/`.

## Default recipe

1. **Default.** Transformer at gap-2, 8 heads.
2. **Bandwidth / latency constrained.** Move to gap-15 (–85 % round-trips in the strided protocol, +0.10–0.12 loss in the dense-overlap checkpoints) or fan-in placement.
3. **Memory constrained.** GLU-FFN at 1/4× hidden. Fall back to LoRA only if GLU-FFN is unaffordable.
4. **Stack** INT8 + Top-K 1 % for ~22× gradient compression at <1 % quality loss.

Hyperparameters: AdamW (β₁=0.9, β₂=0.999, wd=0.01), bf16, seq-len 512, batch 4 × 8 grad-accum × 8 GPUs (effective 256), 3 epochs cosine + 10 % warmup. LR: 1e-4 (LoRA / GLU-FFN), 5e-5 (Transformer).

## Reproducing paper figures

```bash
python analysis/create_paper_figures.py    # uses committed CSVs in analysis/data/
```

To re-fetch from W&B: `python analysis/fetch_wandb_data.py` (then `fetch_export_runs.py`, `fetch_compression_data.py`). HPC launch templates live in `scripts/lumi_*.sh` / `scripts/slurm_*.sh` — edit `#SBATCH --account=YOUR_SLURM_ACCOUNT` before submitting; source `scripts/setup_hpc_env.sh` to redirect HF/W&B caches to scratch.

## Citation

```bibtex
@inproceedings{toivonen2026bridgelora,
  title  = {BridgeLoRA: Privacy-preserving Collaborative Skip-Layer Connectors
            for Efficient Transformer Fine-tuning at the Edge},
  author = {Toivonen, Vilhelm and Su, Xiang and Liu, Xiaoli and
            Tarkoma, Sasu and Hui, Pan},
  year   = {2026},
}
```

MIT licensed — see [LICENSE](./LICENSE).
