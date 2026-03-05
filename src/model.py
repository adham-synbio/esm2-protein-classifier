"""
model.py
────────
ESM-2 based protein function classifier.

New vs original script:
  - Three fine-tuning modes: frozen / partial (last N layers) / full
  - Two pooling strategies: cls token / mean over all tokens
  - Separate LR groups for backbone vs head (used in partial/full mode)
  - load / save helpers
"""

from __future__ import annotations

import torch
import torch.nn as nn
from transformers import EsmModel


# ── Model ──────────────────────────────────────────────────────────────────────

class ESM2Classifier(nn.Module):
    """
    ESM-2 encoder + lightweight MLP classification head.

    Fine-tuning modes
    -----------------
    frozen  : All ESM-2 weights frozen. Only the head is trained.
              Best for small datasets (< 200 seqs/class).

    partial : The last `unfreeze_last_n_layers` transformer blocks are
              unfrozen and trained with a small backbone_lr.
              Good balance of performance vs data requirements.

    full    : All ESM-2 weights are trainable.
              Use only with large datasets and adequate GPU memory.

    Pooling strategies
    ------------------
    cls   : Use the [CLS] token (position 0) as the sequence embedding.
    mean  : Average of all non-padding token embeddings.
            Often better for long or structurally complex sequences.
    """

    def __init__(
        self,
        num_classes:          int,
        esm_model_name:       str  = "facebook/esm2_t12_35M_UR50D",
        classifier_hidden:    int  = 128,
        dropout:              float = 0.3,
        pooling:              str  = "cls",      # "cls" | "mean"
        finetune_mode:        str  = "frozen",   # "frozen" | "partial" | "full"
        unfreeze_last_n_layers: int = 2,
    ):
        super().__init__()
        self.pooling       = pooling
        self.finetune_mode = finetune_mode

        # ── ESM-2 backbone ──────────────────────────────────────────
        self.esm2 = EsmModel.from_pretrained(esm_model_name)

        if finetune_mode == "frozen":
            self._freeze_all()
        elif finetune_mode == "partial":
            self._freeze_all()
            self._unfreeze_last_n(unfreeze_last_n_layers)
        elif finetune_mode == "full":
            pass   # all parameters remain trainable
        else:
            raise ValueError(f"Unknown finetune_mode '{finetune_mode}'. "
                             "Choose: frozen | partial | full")

        hidden_size = self.esm2.config.hidden_size

        # ── Classification head ─────────────────────────────────────
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_size),
            nn.Dropout(dropout),
            nn.Linear(hidden_size, classifier_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(classifier_hidden, num_classes),
        )

    # ── Freeze helpers ────────────────────────────────────────────────────────

    def _freeze_all(self) -> None:
        for param in self.esm2.parameters():
            param.requires_grad = False

    def _unfreeze_last_n(self, n: int) -> None:
        """Unfreeze the last n transformer encoder layers."""
        layers = self.esm2.encoder.layer
        for layer in layers[-n:]:
            for param in layer.parameters():
                param.requires_grad = True
        # Also unfreeze the final layer norm
        for param in self.esm2.encoder.emb_layer_norm_after.parameters():
            param.requires_grad = True

    # ── Pooling ───────────────────────────────────────────────────────────────

    def _pool(
        self,
        last_hidden_state: torch.Tensor,   # (B, L, H)
        attention_mask:    torch.Tensor,   # (B, L)
    ) -> torch.Tensor:                     # (B, H)
        if self.pooling == "cls":
            return last_hidden_state[:, 0, :]

        # Mean pooling: average over non-padding positions
        mask_expanded = attention_mask.unsqueeze(-1).float()   # (B, L, 1)
        sum_hidden    = (last_hidden_state * mask_expanded).sum(dim=1)
        count         = mask_expanded.sum(dim=1).clamp(min=1e-9)
        return sum_hidden / count

    # ── Forward ───────────────────────────────────────────────────────────────

    def forward(
        self,
        input_ids:      torch.Tensor,   # (B, L)
        attention_mask: torch.Tensor,   # (B, L)
    ) -> torch.Tensor:                  # (B, num_classes)
        # Use no_grad for frozen backbone to save memory
        ctx = torch.no_grad() if self.finetune_mode == "frozen" else torch.enable_grad()
        with ctx:
            outputs = self.esm2(input_ids=input_ids, attention_mask=attention_mask)

        embedding = self._pool(outputs.last_hidden_state, attention_mask)
        return self.classifier(embedding)

    # ── Embedding extraction ──────────────────────────────────────────────────

    @torch.no_grad()
    def get_embeddings(
        self,
        input_ids:      torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Return pooled sequence embeddings (before the classification head).
        Useful for downstream tasks, UMAP visualization, clustering, etc.
        """
        self.eval()
        outputs = self.esm2(input_ids=input_ids, attention_mask=attention_mask)
        return self._pool(outputs.last_hidden_state, attention_mask)

    # ── Parameter info ────────────────────────────────────────────────────────

    def parameter_summary(self) -> dict:
        total     = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {
            "total":     total,
            "trainable": trainable,
            "frozen":    total - trainable,
            "pct_trainable": round(trainable / total * 100, 2),
        }

    def print_summary(self) -> None:
        s = self.parameter_summary()
        print(f"  Pooling        : {self.pooling}")
        print(f"  Finetune mode  : {self.finetune_mode}")
        print(f"  Total params   : {s['total']:>12,}")
        print(f"  Trainable      : {s['trainable']:>12,}  ({s['pct_trainable']:.2f}%)")
        print(f"  Frozen         : {s['frozen']:>12,}")


# ── Factory ───────────────────────────────────────────────────────────────────

def build_model(num_classes: int, cfg: dict, device: torch.device) -> ESM2Classifier:
    mc = cfg["model"]
    print(f"\nBuilding model: {mc['esm_model']}")

    model = ESM2Classifier(
        num_classes           = num_classes,
        esm_model_name        = mc["esm_model"],
        classifier_hidden     = mc["classifier_hidden"],
        dropout               = mc["dropout"],
        pooling               = mc.get("pooling", "cls"),
        finetune_mode         = mc.get("finetune_mode", "frozen"),
        unfreeze_last_n_layers = mc.get("unfreeze_last_n_layers", 2),
    )
    model = model.to(device)
    model.print_summary()
    return model


# ── Optimizer builder ─────────────────────────────────────────────────────────

def build_optimizer(model: ESM2Classifier, cfg: dict) -> torch.optim.Optimizer:
    """
    Build optimizer with separate LR groups:
      - Unfrozen backbone layers → backbone_lr  (small)
      - Classifier head          → learning_rate (larger)

    For fully frozen mode, only the head has trainable params anyway.
    """
    tc = cfg["training"]

    head_params     = list(model.classifier.parameters())
    head_param_ids  = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters()
                       if p.requires_grad and id(p) not in head_param_ids]

    param_groups = [
        {"params": head_params,     "lr": tc["learning_rate"]},
    ]
    if backbone_params:
        param_groups.append(
            {"params": backbone_params, "lr": tc.get("backbone_lr", 1e-5)}
        )

    return torch.optim.AdamW(param_groups, weight_decay=tc["weight_decay"])


# ── Checkpoint I/O ────────────────────────────────────────────────────────────

def save_checkpoint(model: ESM2Classifier, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)


def load_checkpoint(
    model: ESM2Classifier,
    path: str,
    device: torch.device,
) -> ESM2Classifier:
    state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.eval()
    return model


import os
