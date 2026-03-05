"""
evaluate.py
───────────
Model evaluation on held-out test set.

Produces:
  - Console: accuracy, macro AUC, per-class classification report
  - training_curves.png
  - class_distribution.png
  - confusion_matrix.png
  - roc_curves.png
  - confidence_distribution.png
"""

from __future__ import annotations

import os
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report, confusion_matrix,
    roc_auc_score, roc_curve, average_precision_score,
)
from sklearn.preprocessing import label_binarize
from torch.utils.data import DataLoader

from .model import ESM2Classifier, load_checkpoint


# ── Prediction collection ─────────────────────────────────────────────────────

@torch.no_grad()
def collect_predictions(
    model:  ESM2Classifier,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Returns:
        y_true  : (N,)  integer labels
        y_pred  : (N,)  predicted class indices
        y_probs : (N, C) softmax probabilities
    """
    model.eval()
    all_labels, all_preds, all_probs = [], [], []

    for batch in loader:
        input_ids      = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels         = batch["labels"].to(device)

        logits = model(input_ids, attention_mask)
        probs  = torch.softmax(logits, dim=1)

        all_labels.extend(labels.cpu().numpy())
        all_preds.extend(logits.argmax(dim=1).cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    return np.array(all_labels), np.array(all_preds), np.array(all_probs)


# ── Full evaluation ───────────────────────────────────────────────────────────

def evaluate(
    model:       ESM2Classifier,
    test_loader: DataLoader,
    history:     dict,
    class_names: list[str],
    cfg:         dict,
    device:      torch.device,
    train_df:    pd.DataFrame | None = None,
    val_df:      pd.DataFrame | None = None,
    test_df:     pd.DataFrame | None = None,
) -> dict:
    """
    Load best checkpoint, run evaluation, save all plots.

    Returns:
        dict with accuracy, macro_auc, and per-class metrics.
    """
    oc         = cfg["output"]
    results_dir = oc["results_dir"]
    os.makedirs(results_dir, exist_ok=True)

    # Load best weights
    model = load_checkpoint(model, oc["checkpoint"], device)

    y_true, y_pred, y_probs = collect_predictions(model, test_loader, device)
    n_classes = len(class_names)

    # ── Console summary ────────────────────────────────────────────
    acc = float((y_true == y_pred).mean())
    print(f"\nTest Accuracy : {acc:.4f}  ({acc*100:.1f}%)")

    try:
        y_bin     = label_binarize(y_true, classes=list(range(n_classes)))
        macro_auc = roc_auc_score(y_bin, y_probs, average="macro", multi_class="ovr")
        print(f"Macro AUC     : {macro_auc:.4f}")
    except Exception:
        macro_auc = float("nan")

    print("\nPer-class report:")
    print(classification_report(y_true, y_pred, target_names=class_names, digits=3))

    # ── Plots ──────────────────────────────────────────────────────
    plot_training_curves(history, results_dir)
    plot_confusion_matrix(y_true, y_pred, class_names, results_dir)
    plot_roc_curves(y_true, y_probs, class_names, results_dir)
    plot_confidence_distribution(y_true, y_pred, y_probs, results_dir)

    if train_df is not None:
        plot_class_distribution(train_df, val_df, test_df, results_dir)

    return {
        "accuracy":  acc,
        "macro_auc": macro_auc,
        "y_true":    y_true,
        "y_pred":    y_pred,
        "y_probs":   y_probs,
    }


# ── Plots ─────────────────────────────────────────────────────────────────────

COLORS = ["#4C9BE8", "#52C97F", "#F4845F", "#A78BFA", "#FBBF24"]


def plot_training_curves(history: dict, out_dir: str) -> None:
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 3, figsize=(16, 4))

    # Loss
    axes[0].plot(epochs, history["train_loss"], "o-", color=COLORS[0], label="Train", lw=2, ms=4)
    axes[0].plot(epochs, history["val_loss"],   "o-", color=COLORS[2], label="Val",   lw=2, ms=4)
    axes[0].set(xlabel="Epoch", ylabel="Loss",         title="Loss")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    # Accuracy
    axes[1].plot(epochs, [a*100 for a in history["train_acc"]], "o-", color=COLORS[0], label="Train", lw=2, ms=4)
    axes[1].plot(epochs, [a*100 for a in history["val_acc"]],   "o-", color=COLORS[2], label="Val",   lw=2, ms=4)
    axes[1].set(xlabel="Epoch", ylabel="Accuracy (%)", title="Accuracy", ylim=(0, 105))
    axes[1].legend(); axes[1].grid(alpha=0.3)

    # LR
    axes[2].plot(epochs, history["lr"], "-", color=COLORS[3], lw=2)
    axes[2].set(xlabel="Epoch", ylabel="Learning Rate", title="LR Schedule")
    axes[2].grid(alpha=0.3)

    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)

    plt.suptitle("Training History", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, out_dir, "training_curves.png")


def plot_class_distribution(
    train_df: pd.DataFrame,
    val_df:   pd.DataFrame,
    test_df:  pd.DataFrame,
    out_dir:  str,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (title, df), color in zip(
        axes,
        [("Train", train_df), ("Validation", val_df), ("Test", test_df)],
        COLORS[:3],
    ):
        counts = df["label"].value_counts()
        ax.bar(counts.index, counts.values, color=color, edgecolor="white", linewidth=1.5)
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_ylabel("Count")
        ax.set_xticklabels(counts.index, rotation=15, ha="right")
        for i, v in enumerate(counts.values):
            ax.text(i, v + 0.5, str(v), ha="center", fontsize=11)
        ax.spines[["top", "right"]].set_visible(False)

    plt.suptitle("Class Distribution", fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()
    _save(fig, out_dir, "class_distribution.png")


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: list[str],
    out_dir: str,
) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, (normalize, title) in zip(
        axes,
        [(False, "Confusion Matrix (Counts)"),
         (True,  "Confusion Matrix (Normalized)")],
    ):
        cm  = confusion_matrix(y_true, y_pred, normalize="true" if normalize else None)
        fmt = ".2f" if normalize else "d"
        sns.heatmap(cm, annot=True, fmt=fmt, cmap="Blues",
                    xticklabels=class_names, yticklabels=class_names,
                    ax=ax, linewidths=0.5, cbar_kws={"shrink": 0.8})
        ax.set_xlabel("Predicted"); ax.set_ylabel("True")
        ax.set_title(title, fontsize=13, fontweight="bold")
        ax.set_xticklabels(ax.get_xticklabels(), rotation=20, ha="right")

    plt.tight_layout()
    _save(fig, out_dir, "confusion_matrix.png")


def plot_roc_curves(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    class_names: list[str],
    out_dir: str,
) -> None:
    y_bin = label_binarize(y_true, classes=list(range(len(class_names))))
    fig, ax = plt.subplots(figsize=(8, 6))

    for i, (name, color) in enumerate(zip(class_names, COLORS)):
        fpr, tpr, _ = roc_curve(y_bin[:, i], y_probs[:, i])
        auc = roc_auc_score(y_bin[:, i], y_probs[:, i])
        ax.plot(fpr, tpr, lw=2, color=color, label=f"{name}  (AUC={auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1.5, label="Random")
    ax.set(xlabel="FPR", ylabel="TPR", title="ROC Curves — One vs Rest")
    ax.legend(fontsize=10, loc="lower right"); ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save(fig, out_dir, "roc_curves.png")


def plot_confidence_distribution(
    y_true:  np.ndarray,
    y_pred:  np.ndarray,
    y_probs: np.ndarray,
    out_dir: str,
) -> None:
    max_probs  = y_probs.max(axis=1)
    is_correct = (y_true == y_pred)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.hist(max_probs[is_correct],  bins=25, alpha=0.7, color=COLORS[1], label="Correct")
    ax.hist(max_probs[~is_correct], bins=25, alpha=0.7, color=COLORS[2], label="Incorrect")
    ax.set(xlabel="Max Softmax Probability", ylabel="Count",
           title="Confidence: Correct vs Incorrect Predictions")
    ax.legend(fontsize=11); ax.grid(alpha=0.3)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    _save(fig, out_dir, "confidence_distribution.png")


def _save(fig, out_dir: str, fname: str) -> None:
    path = os.path.join(out_dir, fname)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved → {path}")
