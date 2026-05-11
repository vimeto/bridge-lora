# Dataset Generalization Experiments

This directory contains configs for Phase 6: Dataset Generalization experiments.

## Datasets

### Text Datasets (Base Models)
These datasets are plain text for continued pretraining / perplexity evaluation.
Use with **base models** (Qwen3-4B, Llama-3.2-3B).

| Dataset | Config | Samples | Description |
|---------|--------|---------|-------------|
| **FineMath** | `finemath_*.yaml` | 50K | Mathematical reasoning text (Dec 2024) |
| **FineWeb2-HQ** | `fineweb2hq_*.yaml` | 50K | High-quality multilingual text (Dec 2024) |

**NOTE**: FineWeb2-HQ does **NOT** have English! Available languages:
`spa_Latn` (Spanish), `deu_Latn` (German), `fra_Latn` (French), `swe_Latn` (Swedish),
`rus_Cyrl` (Russian), `cmn_Hani` (Chinese), `jpn_Jpan` (Japanese), and more.

### SFT Datasets (Instruct Models)
These datasets are instruction-response pairs with chain-of-thought reasoning.
Use with **instruct models** (Qwen3-4B-Instruct, Llama-3.2-3B-Instruct).

| Dataset | Config | Samples | Description |
|---------|--------|---------|-------------|
| **OpenThoughts** | `openthoughts_*.yaml` | 5K | CoT reasoning - math, code, science (Jan 2025) |
| **Magpie** | `magpie_*.yaml` | 5K | Instruction-following from Qwen2.5-72B (ICLR 2025) |

## Key Configuration Differences

### Base Model (Text datasets)
```yaml
model:
  name: qwen3
  use_instruct: false  # Uses Qwen/Qwen3-4B
```

### Instruct Model (SFT datasets)
```yaml
model:
  name: qwen3
  use_instruct: true  # Uses Qwen/Qwen3-4B-Instruct-2507
```

## Prompt Formatting

SFT datasets automatically use the correct chat template:

**Qwen3-Instruct:**
```
<|im_start|>user
{instruction}<|im_end|>
<|im_start|>assistant
{response}<|im_end|>
```

**Llama-3.2-Instruct:**
```
<|begin_of_text|><|start_header_id|>user<|end_header_id|>

{instruction}<|eot_id|><|start_header_id|>assistant<|end_header_id|>

{response}<|eot_id|>
```

## Running Experiments

```bash
# Download models and datasets first
python scripts/download_models.py

# Run text dataset experiment (base model)
python scripts/train_lora.py --config configs/experiments/datasets/finemath_transformer_gap2.yaml

# Run SFT dataset experiment (instruct model)
python scripts/train_lora.py --config configs/experiments/datasets/openthoughts_transformer_gap2.yaml
```

## Research Questions

These experiments address **RQ6**: Do results generalize across datasets?

| Contrast | Research Question |
|----------|-------------------|
| Aya vs FineMath | General instruction → specialized math |
| Aya vs FineWeb2-HQ | 4 languages → 1000+ languages |
| Aya vs OpenThoughts | Short answers → long CoT reasoning |
| Aya vs Magpie | Human-curated → synthetic from Qwen2.5 |
