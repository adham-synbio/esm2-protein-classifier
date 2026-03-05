"""
train.py
────────
Training loop for ESM-2 protein function classifier.

Features:
  - Class-weighted cross-entropy (handles imbalanced classes)
  - Gradient clipping
  - Cosine annealing LR schedule
  - Early stopping on val loss (saves best checkpoint)
  - Returns full training history for plotting
"""

from __future__ import annotations

import time
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from .model import ESM2Classifier, build_optimizer, save_checkpoint


# ── Early stopping ────────────────────────────────────────────────────────────

class EarlyStopping:
    def __init__(self, patience: int, checkpoint_path: str):
        self.patience   = patience
        self.path       = checkpoint_path
        self.best_loss  = float("inf")
        self.best_epoch = 0
        self.counter    = 0

    def step(self, val_loss: float, model: nn.Module, epoch: int) -> bool:
        """Return True when training should stop."""
        if val_loss < self.best_loss:
            self.best_loss  = val_loss
            self.best_epoch = epoch
            self.counter    = 0
            save_checkpoint(model, self.path)
            return False
        self.counter += 1
        return self.counter >= self.patience


# ── Single epoch ──────────────────────────────────────────────────────────────

def _run_epoch(
    model:     ESM2Classifier,
    loader:    DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device:    torch.device,
    max_norm:  float = 1.0,
    train:     bool  = True,
) -> tuple[float, float]:
    """
    Run one pass over `loader`.

    Returns:
        (mean_loss, accuracy)
    """
    model.train() if train else model.eval()
    context = torch.enable_grad() if train else torch.no_grad()

    total_loss, correct, total = 0.0, 0, 0

    with context:
        for batch in loader:
            input_ids      = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels         = batch["labels"].to(device)

            logits = model(input_ids, attention_mask)
            loss   = criterion(logits, labels)

            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm)
                optimizer.step()

            total_loss += loss.item()
            correct    += (logits.argmax(dim=1) == labels).sum().item()
            total      += labels.size(0)

    return total_loss / len(loader), correct / total


# ── Main training loop ────────────────────────────────────────────────────────

def train(
    model:        ESM2Classifier,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    cfg:          dict,
    device:       torch.device,
    num_classes:  int,
) -> dict:
    """
    Full training loop with early stopping and cosine LR schedule.

    Returns:
        history dict with keys: train_loss, val_loss, train_acc, val_acc, lr
    """
    tc = cfg["training"]
    oc = cfg["output"]

    optimizer = build_optimizer(model, cfg)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=tc["epochs"]
    )
    stopper   = EarlyStopping(tc["patience"], oc["checkpoint"])

    # ── Class-weighted loss to handle imbalance ────────────────────────────
    all_labels  = [lbl.item() for batch in train_loader for lbl in batch["labels"]]
    counts      = Counter(all_labels)
    total_n     = sum(counts.values())
    weights     = torch.tensor(
        [total_n / (num_classes * counts[i]) for i in range(num_classes)],
        dtype=torch.float,
    ).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    history = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc", "lr"]}

    header = (
        f"{'Epoch':>6} │ {'Train Loss':>10} │ {'Train Acc':>9} │ "
        f"{'Val Loss':>8} │ {'Val Acc':>7} │ {'LR':>9}"
    )
    print(f"\n{'─'*len(header)}")
    print(header)
    print(f"{'─'*len(header)}")

    for epoch in range(1, tc["epochs"] + 1):
        t0 = time.time()

        train_loss, train_acc = _run_epoch(
            model, train_loader, criterion, optimizer, device,
            max_norm=tc["max_norm"], train=True,
        )
        val_loss, val_acc = _run_epoch(
            model, val_loader, criterion, None, device, train=False
        )

        lr = optimizer.param_groups[0]["lr"]
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["lr"].append(lr)

        stopped = stopper.step(val_loss, model, epoch)
        marker  = " ✓" if stopper.counter == 0 else f"  ({stopper.counter}/{tc['patience']})"
        elapsed = time.time() - t0

        print(
            f"{epoch:>6} │ {train_loss:>10.4f} │ {train_acc:>8.3f}  │ "
            f"{val_loss:>8.4f} │ {val_acc:>6.3f}  │ {lr:>9.2e}{marker}  [{elapsed:.1f}s]"
        )

        if stopped:
            print(f"\nEarly stopping at epoch {epoch}. "
                  f"Best: epoch {stopper.best_epoch} (val_loss={stopper.best_loss:.4f})")
            break

    print(f"\nBest model saved → {oc['checkpoint']}")
    return history
