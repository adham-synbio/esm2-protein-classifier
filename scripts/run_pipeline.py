"""
run_pipeline.py
───────────────
End-to-end pipeline: fetch → preprocess → train → evaluate → embed.

Usage:
    # Full run with default config
    python scripts/run_pipeline.py --config configs/default.yaml

    # Quick test: fewer proteins, smaller model, fewer epochs
    python scripts/run_pipeline.py --config configs/default.yaml \
        --data.max_proteins 50 \
        --model.esm_model facebook/esm2_t6_8M_UR50D \
        --training.epochs 5

    # Partial fine-tuning (unfreeze last 2 layers)
    python scripts/run_pipeline.py --config configs/default.yaml \
        --model.finetune_mode partial \
        --model.unfreeze_last_n_layers 2 \
        --training.backbone_lr 1e-5

    # Mean pooling instead of CLS
    python scripts/run_pipeline.py --config configs/default.yaml \
        --model.pooling mean

    # Skip data fetch (use cached CSV)
    python scripts/run_pipeline.py --config configs/default.yaml --skip_fetch

    # Skip training (only evaluate existing checkpoint)
    python scripts/run_pipeline.py --config configs/default.yaml --eval_only
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data     import collect_dataset, preprocess, build_dataloaders
from src.model    import build_model, load_checkpoint
from src.train    import train
from src.evaluate import evaluate
from src.embed    import extract_embeddings, save_embeddings, plot_tsne, train_linear_probe
from src.predict  import predict_one
from transformers import EsmTokenizer


# ── Config helpers ────────────────────────────────────────────────────────────

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def apply_overrides(cfg: dict, overrides: list[str]) -> dict:
    """
    Apply dot-notation CLI overrides to config.
    E.g. "--model.esm_model facebook/esm2_t6_8M_UR50D"
    becomes cfg["model"]["esm_model"] = "facebook/esm2_t6_8M_UR50D"
    """
    for override in overrides:
        key, val = override.lstrip("-").split("=", 1) if "=" in override else (None, None)
        if key is None:
            continue
        parts = key.split(".")
        d = cfg
        for part in parts[:-1]:
            d = d.setdefault(part, {})
        # Type inference
        try:
            val = int(val)
        except (ValueError, TypeError):
            try:
                val = float(val)
            except (ValueError, TypeError):
                if val in ("true", "True"):
                    val = True
                elif val in ("false", "False"):
                    val = False
        d[parts[-1]] = val
    return cfg


def set_seed(seed: int) -> None:
    import numpy as np
    import random
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ── Demo proteins ─────────────────────────────────────────────────────────────

DEMO_PROTEINS = [
    {
        "name": "Human CDK2 (kinase)",
        "sequence": (
            "MENFQKVEKIGEGTYGVVYKARNKLTGEVVALKKIRLDTETEGVPSTAIREISLLKELNH"
            "PNIVKLLDVIHTENKLYLVFEFLHQDLKKFMDASALTGIPLPLIKSYLFQLLQGLAFCHY"
        ),
    },
    {
        "name": "Human p53 (transcription factor)",
        "sequence": (
            "MEEPQSDPSVEPPLSQETFSDLWKLLPENNVLSPLPSQAMDDLMLSPDDIEQWFTEDP"
            "GPDEAPRMPEAAPPVAPAPAAPTPAAPAPAPSWPLSSSVPSQKTYPQGLNGTVNLFGRN"
        ),
    },
    {
        "name": "Trypsin (protease)",
        "sequence": (
            "IVGGYTCGANTVPYQVSLNSGYHFCGGSLINSQWVVSAAHCYKSGIQVRLGEDNINVVE"
            "GNEQFISASKSIVHPSYNSNTLNNDIMLIKLKSAASLNSRVASISLPTSCASAGTQCLI"
        ),
    },
]


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="ESM2 Protein Function Classifier")
    parser.add_argument("--config",      type=str, default="configs/default.yaml")
    parser.add_argument("--skip_fetch",  action="store_true", help="Use cached data only")
    parser.add_argument("--eval_only",   action="store_true", help="Skip training")
    parser.add_argument("--no_embed",    action="store_true", help="Skip embedding extraction")
    # Catch dot-notation overrides: --model.pooling mean
    args, unknown = parser.parse_known_args()

    cfg    = load_config(args.config)
    cfg    = apply_overrides(cfg, [u for u in unknown if "=" in u])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    set_seed(cfg["data"]["seed"])
    os.makedirs(cfg["output"]["results_dir"], exist_ok=True)

    print("=" * 62)
    print("  ESM-2 Protein Function Classifier")
    print(f"  Model   : {cfg['model']['esm_model']}")
    print(f"  Classes : {cfg['data']['function_classes']}")
    print(f"  Device  : {device}")
    print(f"  Pooling : {cfg['model']['pooling']}")
    print(f"  Finetune: {cfg['model']['finetune_mode']}")
    print("=" * 62)

    # ── 1. Data ───────────────────────────────────────────────────
    df = collect_dataset(cfg)

    train_df, val_df, test_df, le = preprocess(
        df, cfg, label_encoder_path=cfg["output"]["label_encoder"]
    )

    # ── 2. Tokenizer & DataLoaders ────────────────────────────────
    print(f"\nLoading tokenizer: {cfg['model']['esm_model']}")
    tokenizer = EsmTokenizer.from_pretrained(cfg["model"]["esm_model"])

    train_loader, val_loader, test_loader = build_dataloaders(
        train_df, val_df, test_df, tokenizer, cfg
    )

    # ── 3. Model ──────────────────────────────────────────────────
    num_classes = len(le.classes_)
    model       = build_model(num_classes, cfg, device)

    # ── 4. Train ──────────────────────────────────────────────────
    if not args.eval_only:
        history = train(model, train_loader, val_loader, cfg, device, num_classes)
    else:
        print("\nSkipping training — loading checkpoint …")
        history = {k: [] for k in ["train_loss", "val_loss", "train_acc", "val_acc", "lr"]}

    # ── 5. Evaluate ───────────────────────────────────────────────
    results = evaluate(
        model, test_loader, history,
        class_names=list(le.classes_),
        cfg=cfg, device=device,
        train_df=train_df, val_df=val_df, test_df=test_df,
    )

    # ── 6. Embeddings + visualization ─────────────────────────────
    if not args.no_embed:
        print("\nExtracting embeddings …")
        model = load_checkpoint(model, cfg["output"]["checkpoint"], device)
        embs, emb_labels = extract_embeddings(model, test_loader, device)
        emb_path = os.path.join(cfg["output"]["results_dir"], "embeddings.npz")
        save_embeddings(embs, emb_labels, emb_path)

        plot_tsne(
            embs, emb_labels,
            class_names=list(le.classes_),
            out_path=os.path.join(cfg["output"]["results_dir"], "tsne.png"),
        )
        train_linear_probe(embs, emb_labels, class_names=list(le.classes_))

    # ── 7. Demo inference ─────────────────────────────────────────
    print("\n=== Demo: Known Protein Predictions ===")
    for prot in DEMO_PROTEINS:
        print(f"\n  ▶ {prot['name']}")
        predict_one(
            prot["sequence"], model, tokenizer, le, device,
            max_len=cfg["model"]["max_token_len"],
        )

    print(f"\n✓ Done.  Results in: {cfg['output']['results_dir']}/")


if __name__ == "__main__":
    main()
