"""
predict.py
──────────
Inference for single sequences and CSV batches.

Also includes pretty-printed output matching the original script's style.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import LabelEncoder
from transformers import EsmTokenizer

from .model import ESM2Classifier


def predict_one(
    sequence:  str,
    model:     ESM2Classifier,
    tokenizer: EsmTokenizer,
    le:        LabelEncoder,
    device:    torch.device,
    max_len:   int = 512,
    verbose:   bool = True,
) -> dict:
    """
    Predict the functional class of a single protein sequence.

    Returns:
        {
          "predicted_class": str,
          "confidence":      float,
          "all_scores":      {class_name: probability}
        }
    """
    model.eval()
    encoding = tokenizer(
        sequence,
        max_length=max_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    with torch.no_grad():
        logits = model(
            encoding["input_ids"].to(device),
            encoding["attention_mask"].to(device),
        )
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    idx             = int(probs.argmax())
    predicted_class = str(le.classes_[idx])
    confidence      = float(probs[idx])
    all_scores      = {str(le.classes_[i]): float(probs[i]) for i in range(len(le.classes_))}

    if verbose:
        _print_prediction(sequence, predicted_class, confidence, all_scores)

    return {
        "predicted_class": predicted_class,
        "confidence":      confidence,
        "all_scores":      all_scores,
    }


def predict_batch(
    sequences: list[str],
    model:     ESM2Classifier,
    tokenizer: EsmTokenizer,
    le:        LabelEncoder,
    device:    torch.device,
    batch_size: int = 16,
    max_len:   int = 512,
) -> pd.DataFrame:
    """
    Predict a list of sequences and return a DataFrame.

    Columns: sequence, predicted_class, confidence, <class_1>, <class_2>, ...
    """
    model.eval()
    all_probs = []

    for i in range(0, len(sequences), batch_size):
        batch_seqs = sequences[i : i + batch_size]
        enc = tokenizer(
            batch_seqs,
            max_length=max_len,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(
                enc["input_ids"].to(device),
                enc["attention_mask"].to(device),
            )
            probs = torch.softmax(logits, dim=1).cpu().numpy()
        all_probs.append(probs)

    all_probs = np.vstack(all_probs)
    pred_idx  = all_probs.argmax(axis=1)

    rows = []
    for i, (seq, idx) in enumerate(zip(sequences, pred_idx)):
        row = {
            "sequence":        seq[:60] + ("…" if len(seq) > 60 else ""),
            "predicted_class": str(le.classes_[idx]),
            "confidence":      round(float(all_probs[i, idx]), 4),
        }
        for j, cls in enumerate(le.classes_):
            row[str(cls)] = round(float(all_probs[i, j]), 4)
        rows.append(row)

    return pd.DataFrame(rows)


def predict_from_fasta(
    fasta_path: str,
    model:      ESM2Classifier,
    tokenizer:  EsmTokenizer,
    le:         LabelEncoder,
    device:     torch.device,
    output_csv: str | None = None,
    **kwargs,
) -> pd.DataFrame:
    """
    Read a FASTA file and predict every sequence.
    Optionally save results to CSV.
    """
    from Bio import SeqIO

    records  = list(SeqIO.parse(fasta_path, "fasta"))
    ids      = [r.id  for r in records]
    seqs     = [str(r.seq) for r in records]
    print(f"Loaded {len(seqs)} sequences from {fasta_path}")

    df = predict_batch(seqs, model, tokenizer, le, device, **kwargs)
    df.insert(0, "sequence_id", ids)

    if output_csv:
        df.to_csv(output_csv, index=False)
        print(f"Predictions saved → {output_csv}")

    return df


# ── Pretty printer ────────────────────────────────────────────────────────────

def _print_prediction(
    sequence: str,
    predicted_class: str,
    confidence: float,
    all_scores: dict,
) -> None:
    BAR = 35
    print(f"\n{'─'*58}")
    print(f"  Sequence  : {sequence[:48]}{'…' if len(sequence) > 48 else ''}")
    print(f"  Length    : {len(sequence)} amino acids")
    print(f"\n  Prediction: {predicted_class.upper()}  ({confidence*100:.1f}% confidence)")
    print(f"\n  Score breakdown:")
    for name, score in sorted(all_scores.items(), key=lambda x: -x[1]):
        filled = int(score * BAR)
        bar    = "█" * filled + "░" * (BAR - filled)
        marker = " ◄" if name == predicted_class else ""
        print(f"    {name:<24} {score:.3f}  {bar}{marker}")
    print(f"{'─'*58}")
