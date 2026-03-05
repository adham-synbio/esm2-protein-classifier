"""
predict_cli.py
──────────────
Command-line inference tool.

Usage:
    # Single sequence
    python scripts/predict_cli.py \
        --config     configs/default.yaml \
        --checkpoint results/best_model.pt \
        --sequence   "MENFQKVEKIGEGTYGVVYK..."

    # FASTA file → CSV output
    python scripts/predict_cli.py \
        --config     configs/default.yaml \
        --checkpoint results/best_model.pt \
        --fasta      my_proteins.fasta \
        --output     predictions.csv
"""

from __future__ import annotations

import argparse
import os
import sys

import torch
import yaml

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.data    import load_label_encoder
from src.model   import build_model, load_checkpoint
from src.predict import predict_one, predict_from_fasta
from transformers import EsmTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="ESM2 Protein Inference")
    parser.add_argument("--config",     type=str, required=True)
    parser.add_argument("--checkpoint", type=str, default=None)
    parser.add_argument("--sequence",   type=str, default=None, help="Single SMILES string")
    parser.add_argument("--fasta",      type=str, default=None, help="FASTA input file")
    parser.add_argument("--output",     type=str, default="predictions.csv")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint = args.checkpoint or cfg["output"]["checkpoint"]

    le        = load_label_encoder(cfg["output"]["label_encoder"])
    tokenizer = EsmTokenizer.from_pretrained(cfg["model"]["esm_model"])
    model     = build_model(len(le.classes_), cfg, device)
    model     = load_checkpoint(model, checkpoint, device)

    if args.sequence:
        predict_one(args.sequence, model, tokenizer, le, device,
                    max_len=cfg["model"]["max_token_len"])

    elif args.fasta:
        df = predict_from_fasta(
            args.fasta, model, tokenizer, le, device,
            output_csv=args.output,
            max_len=cfg["model"]["max_token_len"],
        )
        print(df.to_string(index=False))

    else:
        print("Provide --sequence or --fasta")
        sys.exit(1)


if __name__ == "__main__":
    main()
