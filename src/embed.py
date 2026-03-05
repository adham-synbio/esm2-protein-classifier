"""
embed.py
────────
Extract and save ESM-2 sequence embeddings.

Use cases:
  - Visualize protein sequence space (UMAP / t-SNE)
  - Train lightweight downstream classifiers on cached embeddings
  - Cluster proteins by function without fine-tuning

The embeddings are the pooled hidden states BEFORE the classification head.
"""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader
from transformers import EsmTokenizer

from .model import ESM2Classifier


# ── Embedding extraction ──────────────────────────────────────────────────────

@torch.no_grad()
def extract_embeddings(
    model:   ESM2Classifier,
    loader:  DataLoader,
    device:  torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Extract pooled embeddings for all sequences in `loader`.

    Returns:
        embeddings : (N, hidden_dim)  float32 array
        labels     : (N,)             integer array
    """
    model.eval()
    all_embs, all_labels = [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"]

        emb = model.get_embeddings(input_ids, attention_mask)   # (B, H)
        all_embs.append(emb.cpu().numpy())
        all_labels.append(labels.numpy())

    return np.vstack(all_embs), np.concatenate(all_labels)


def save_embeddings(
    embeddings: np.ndarray,
    labels:     np.ndarray,
    out_path:   str,
) -> None:
    """Save embeddings as a .npz archive."""
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    np.savez_compressed(out_path, embeddings=embeddings, labels=labels)
    print(f"Embeddings saved → {out_path}  shape={embeddings.shape}")


def load_embeddings(path: str) -> tuple[np.ndarray, np.ndarray]:
    data = np.load(path)
    return data["embeddings"], data["labels"]


# ── UMAP visualization ────────────────────────────────────────────────────────

def plot_umap(
    embeddings:  np.ndarray,
    labels:      np.ndarray,
    class_names: list[str],
    out_path:    str,
    n_neighbors: int = 15,
    min_dist:    float = 0.1,
    title:       str = "ESM-2 Sequence Embeddings (UMAP)",
) -> None:
    """
    Reduce embeddings to 2-D with UMAP and save a scatter plot.

    Requires:  pip install umap-learn
    """
    try:
        import umap
    except ImportError:
        print("[SKIP] umap-learn not installed. Run: pip install umap-learn")
        return

    print("Running UMAP …")
    reducer  = umap.UMAP(n_neighbors=n_neighbors, min_dist=min_dist, random_state=42)
    coords   = reducer.fit_transform(embeddings)

    COLORS   = ["#4C9BE8", "#52C97F", "#F4845F", "#A78BFA", "#FBBF24"]
    fig, ax  = plt.subplots(figsize=(8, 6))

    for i, (name, color) in enumerate(zip(class_names, COLORS)):
        mask = labels == i
        ax.scatter(
            coords[mask, 0], coords[mask, 1],
            c=color, label=name, alpha=0.65, s=20, linewidths=0,
        )

    ax.set(title=title, xlabel="UMAP-1", ylabel="UMAP-2")
    ax.legend(fontsize=10, markerscale=1.5)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"UMAP plot saved → {out_path}")


# ── t-SNE visualization ───────────────────────────────────────────────────────

def plot_tsne(
    embeddings:  np.ndarray,
    labels:      np.ndarray,
    class_names: list[str],
    out_path:    str,
    perplexity:  int = 30,
    title:       str = "ESM-2 Sequence Embeddings (t-SNE)",
) -> None:
    """Reduce embeddings to 2-D with t-SNE and save a scatter plot."""
    from sklearn.manifold import TSNE

    print("Running t-SNE …")
    coords   = TSNE(n_components=2, perplexity=perplexity,
                    random_state=42, n_iter=1000).fit_transform(embeddings)

    COLORS   = ["#4C9BE8", "#52C97F", "#F4845F", "#A78BFA", "#FBBF24"]
    fig, ax  = plt.subplots(figsize=(8, 6))

    for i, (name, color) in enumerate(zip(class_names, COLORS)):
        mask = labels == i
        ax.scatter(coords[mask, 0], coords[mask, 1],
                   c=color, label=name, alpha=0.65, s=20, linewidths=0)

    ax.set(title=title, xlabel="t-SNE-1", ylabel="t-SNE-2")
    ax.legend(fontsize=10, markerscale=1.5)
    ax.grid(alpha=0.25)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"t-SNE plot saved → {out_path}")


# ── Downstream sklearn probe ──────────────────────────────────────────────────

def train_linear_probe(
    embeddings: np.ndarray,
    labels:     np.ndarray,
    class_names: list[str],
) -> dict:
    """
    Train a logistic regression probe on the embeddings.
    Useful for measuring how well ESM-2 representations separate classes
    without any fine-tuning.

    Returns:
        dict with train_acc, test_acc, classification_report
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score, classification_report
    from sklearn.preprocessing import StandardScaler

    X_train, X_test, y_train, y_test = train_test_split(
        embeddings, labels, test_size=0.2, stratify=labels, random_state=42
    )
    scaler  = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test  = scaler.transform(X_test)

    clf = LogisticRegression(max_iter=1000, random_state=42, C=1.0)
    clf.fit(X_train, y_train)

    train_acc = accuracy_score(y_train, clf.predict(X_train))
    test_acc  = accuracy_score(y_test,  clf.predict(X_test))
    report    = classification_report(
        y_test, clf.predict(X_test), target_names=class_names, digits=3
    )

    print(f"\nLinear Probe on ESM-2 embeddings:")
    print(f"  Train acc : {train_acc:.4f}")
    print(f"  Test acc  : {test_acc:.4f}")
    print(f"\n{report}")

    return {"train_acc": train_acc, "test_acc": test_acc, "report": report}
