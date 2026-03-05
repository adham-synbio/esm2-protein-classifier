# ESM2-Protein-Classifier

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![ESM-2](https://img.shields.io/badge/ESM--2-Meta%20AI-purple.svg)](https://github.com/facebookresearch/esm)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Fine-tune Meta's **ESM-2** protein language model for multi-class protein function classification.  
Fetches sequences directly from Swiss-Prot via Biopython, trains a classification head (or partially fine-tunes the backbone), and exports embeddings for downstream analysis.

---

## What's New vs the Original Script

| Feature | Before | Now |
|---|---|---|
| Structure | Single flat script | Modular `src/` package |
| Config | Hardcoded `Config` class | `configs/default.yaml` + CLI overrides |
| Fine-tuning | Frozen backbone only | **frozen / partial / full** |
| Pooling | CLS token only | **CLS or mean pooling** |
| Embedding extraction | ✗ | ✓ Save `.npz`, UMAP, t-SNE, linear probe |
| FASTA batch inference | ✗ | ✓ `scripts/predict_cli.py --fasta` |
| Tests | ✗ | ✓ 15 unit tests (no GPU needed) |
| Separate LR groups | ✗ | ✓ backbone vs head learning rates |
| Dockerfile | ✗ | ✓ |

---

## Quickstart

### 1 — Install
```bash
git clone https://github.com/YOUR_USERNAME/esm2-protein-classifier.git
cd esm2-protein-classifier
pip install -r requirements.txt
```

### 2 — Configure
Edit `configs/default.yaml`:
```yaml
data:
  email: "your.email@example.com"    # required by NCBI
  function_classes: ["kinase", "transcription factor", "protease"]
  max_proteins: 250                  # per class
```

### 3 — Run full pipeline
```bash
python scripts/run_pipeline.py --config configs/default.yaml
```

### 4 — Quick test (small model, few sequences)
```bash
python scripts/run_pipeline.py --config configs/default.yaml \
    --model.esm_model=facebook/esm2_t6_8M_UR50D \
    --data.max_proteins=50 \
    --training.epochs=5
```

---

## Fine-Tuning Modes

| Mode | What's trained | When to use |
|---|---|---|
| `frozen` | Head only | < 200 seqs/class (default) |
| `partial` | Head + last N transformer layers | 200–1000 seqs/class |
| `full` | All weights | > 1000 seqs/class, high VRAM |

```bash
# Partial fine-tuning — unfreeze last 2 layers with a small LR
python scripts/run_pipeline.py --config configs/default.yaml \
    --model.finetune_mode=partial \
    --model.unfreeze_last_n_layers=2 \
    --training.backbone_lr=1e-5
```

---

## ESM-2 Model Options

| Model | Params | Speed | Quality |
|---|---|---|---|
| `esm2_t6_8M_UR50D` | 8M | ⚡⚡⚡ | Good |
| `esm2_t12_35M_UR50D` | 35M | ⚡⚡ | **Recommended** |
| `esm2_t30_150M_UR50D` | 150M | ⚡ | Best (needs ~12 GB VRAM) |
| `esm2_t33_650M_UR50D` | 650M | 🐢 | Research grade |

---

## Pooling Strategies

```bash
# CLS token (default, fast)
python scripts/run_pipeline.py --config configs/default.yaml --model.pooling=cls

# Mean over all non-padding tokens (often better for long sequences)
python scripts/run_pipeline.py --config configs/default.yaml --model.pooling=mean
```

---

## Inference

### Single sequence
```bash
python scripts/predict_cli.py \
    --config     configs/default.yaml \
    --checkpoint results/best_model.pt \
    --sequence   "MENFQKVEKIGEGTYGVVYK..."
```

### FASTA file
```bash
python scripts/predict_cli.py \
    --config     configs/default.yaml \
    --checkpoint results/best_model.pt \
    --fasta      proteins.fasta \
    --output     predictions.csv
```

---

## Embedding Extraction

Embeddings are automatically extracted and saved after training:

```
results/
├── embeddings.npz       # (N, hidden_dim) array — load with np.load()
├── tsne.png             # t-SNE visualization
└── ...
```

To generate a UMAP plot (requires `pip install umap-learn`):
```python
from src.embed import load_embeddings, plot_umap
embs, labels = load_embeddings("results/embeddings.npz")
plot_umap(embs, labels, class_names=["kinase", "protease", "tf"],
          out_path="results/umap.png")
```

To train a linear probe on the embeddings (measures raw ESM-2 separability):
```python
from src.embed import train_linear_probe
train_linear_probe(embs, labels, class_names=["kinase", "protease", "tf"])
```

---

## Project Structure

```
esm2-protein-classifier/
├── src/
│   ├── data.py         # Fetch from Swiss-Prot, preprocess, Dataset, DataLoaders
│   ├── model.py        # ESM2Classifier (frozen/partial/full, cls/mean pooling)
│   ├── train.py        # Training loop, early stopping, class-weighted loss
│   ├── evaluate.py     # Metrics + 5 diagnostic plots
│   ├── predict.py      # Single sequence + FASTA batch inference
│   └── embed.py        # Embedding extraction, UMAP, t-SNE, linear probe
├── scripts/
│   ├── run_pipeline.py    # Full end-to-end pipeline
│   └── predict_cli.py     # CLI inference
├── configs/
│   └── default.yaml
├── tests/
│   └── test_esm2.py       # 15 unit tests (no GPU required)
├── Dockerfile
└── requirements.txt
```

---

## Outputs

After a full run, `results/` contains:

| File | Description |
|---|---|
| `best_model.pt` | Best checkpoint (by val loss) |
| `label_encoder.pkl` | Fitted sklearn LabelEncoder |
| `embeddings.npz` | Pooled ESM-2 embeddings (test set) |
| `training_curves.png` | Loss, accuracy, LR schedule |
| `class_distribution.png` | Train/val/test class balance |
| `confusion_matrix.png` | Counts + normalized |
| `roc_curves.png` | Per-class ROC (one-vs-rest) |
| `confidence_distribution.png` | Correct vs incorrect prediction confidence |
| `tsne.png` | t-SNE of test embeddings |

---

## Running Tests

```bash
pytest tests/ -v
```

---

## License

MIT
