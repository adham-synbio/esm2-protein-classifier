"""
data.py
───────
Data pipeline: NCBI fetch → preprocessing → PyTorch Dataset → DataLoaders.

Sections:
  1. Fetch protein sequences from Swiss-Prot via Biopython / Entrez
  2. Clean, deduplicate, and stratified-split the dataset
  3. ProteinDataset (tokenizes once at construction)
  4. DataLoader factory
"""

from __future__ import annotations

import os
import time
import pickle
import warnings

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from transformers import EsmTokenizer

warnings.filterwarnings("ignore")


# ── 1. NCBI / Biopython fetching ──────────────────────────────────────────────

def fetch_proteins_for_class(
    function_term: str,
    email: str,
    max_proteins: int = 250,
    min_len: int = 50,
    max_len: int = 500,
) -> list[tuple[str, str]]:
    """
    Query Swiss-Prot via NCBI Entrez for proteins annotated with `function_term`.

    Returns:
        List of (amino_acid_sequence, label) tuples.
    """
    from Bio import Entrez, SeqIO
    Entrez.email = email

    print(f"  Fetching: '{function_term}' …")
    handle = Entrez.esearch(
        db="protein",
        term=(
            f"{function_term}[Function] "
            f"AND srcdb_swiss-prot[Properties] "
            f"AND {min_len}:{max_len}[Sequence Length]"
        ),
        retmax=max_proteins,
        usehistory="y",
    )
    result  = Entrez.read(handle)
    handle.close()
    id_list = result["IdList"]
    print(f"    Found {len(id_list)} IDs in Swiss-Prot")

    if not id_list:
        return []

    time.sleep(0.4)   # be polite to NCBI
    fetch_handle = Entrez.efetch(
        db="protein",
        id=",".join(id_list),
        rettype="fasta",
        retmode="text",
    )

    AMBIGUOUS = set("XBZUO")
    proteins  = []
    for record in SeqIO.parse(fetch_handle, "fasta"):
        seq = str(record.seq)
        if min_len <= len(seq) <= max_len and not any(c in seq for c in AMBIGUOUS):
            proteins.append((seq, function_term))

    fetch_handle.close()
    print(f"    Kept {len(proteins)} sequences after quality filtering")
    return proteins


def collect_dataset(cfg: dict) -> pd.DataFrame:
    """
    Fetch all configured classes or load from cache.

    Returns:
        DataFrame with columns [sequence, label].
    """
    dc = cfg["data"]
    os.makedirs(os.path.dirname(dc["cache_path"]), exist_ok=True)

    if os.path.exists(dc["cache_path"]):
        print(f"Loading cached data from '{dc['cache_path']}'")
        df = pd.read_csv(dc["cache_path"])
        print(f"  {len(df)} sequences  |  {df['label'].value_counts().to_dict()}")
        return df

    print("Fetching from Swiss-Prot …")
    all_proteins = []
    for func_class in dc["function_classes"]:
        proteins = fetch_proteins_for_class(
            function_term=func_class,
            email=dc["email"],
            max_proteins=dc["max_proteins"],
            min_len=dc["min_seq_len"],
            max_len=dc["max_seq_len"],
        )
        all_proteins.extend(proteins)

    df = pd.DataFrame(all_proteins, columns=["sequence", "label"])
    print(f"\nTotal: {len(df)}")
    print(df["label"].value_counts().to_string())

    os.makedirs(os.path.dirname(dc["cache_path"]), exist_ok=True)
    df.to_csv(dc["cache_path"], index=False)
    print(f"Cached to '{dc['cache_path']}'")
    return df


# ── 2. Preprocessing ──────────────────────────────────────────────────────────

def preprocess(
    df: pd.DataFrame,
    cfg: dict,
    label_encoder_path: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, LabelEncoder]:
    """
    Deduplicate, encode labels, and split into train / val / test.

    Returns:
        (train_df, val_df, test_df, fitted LabelEncoder)
    """
    dc   = cfg["data"]
    seed = dc["seed"]

    print(f"\nPreprocessing: {len(df)} sequences …")
    df = df.drop_duplicates(subset=["sequence"]).reset_index(drop=True)
    print(f"  After dedup: {len(df)}")

    le = LabelEncoder()
    df["label_id"] = le.fit_transform(df["label"])

    print("  Label mapping:")
    for i, name in enumerate(le.classes_):
        n = (df["label_id"] == i).sum()
        print(f"    {i}: {name:<25}  ({n} seqs)")

    # Stratified 70/15/15 split
    val_test_frac = dc["val_frac"] + dc["test_frac"]
    train_df, temp_df = train_test_split(
        df, test_size=val_test_frac,
        random_state=seed, stratify=df["label_id"],
    )
    test_share = dc["test_frac"] / val_test_frac
    val_df, test_df = train_test_split(
        temp_df, test_size=test_share,
        random_state=seed, stratify=temp_df["label_id"],
    )

    print(f"\n  Train={len(train_df)}  Val={len(val_df)}  Test={len(test_df)}")

    # Persist label encoder
    if label_encoder_path:
        os.makedirs(os.path.dirname(label_encoder_path), exist_ok=True)
        with open(label_encoder_path, "wb") as f:
            pickle.dump(le, f)
        print(f"  Label encoder saved → {label_encoder_path}")

    return (
        train_df.reset_index(drop=True),
        val_df.reset_index(drop=True),
        test_df.reset_index(drop=True),
        le,
    )


def load_label_encoder(path: str) -> LabelEncoder:
    with open(path, "rb") as f:
        return pickle.load(f)


# ── 3. PyTorch Dataset ────────────────────────────────────────────────────────

class ProteinDataset(Dataset):
    """
    Tokenizes all sequences once at construction.
    Each __getitem__ returns (input_ids, attention_mask, label) tensors.
    """

    def __init__(
        self,
        sequences: list[str] | pd.Series,
        labels: list[int] | pd.Series,
        tokenizer: EsmTokenizer,
        max_length: int = 512,
    ):
        sequences = list(sequences)
        self.encodings = tokenizer(
            sequences,
            max_length=max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        self.labels = torch.tensor(list(labels), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        return {
            "input_ids":      self.encodings["input_ids"][idx],
            "attention_mask": self.encodings["attention_mask"][idx],
            "labels":         self.labels[idx],
        }


# ── 4. DataLoader factory ─────────────────────────────────────────────────────

def build_dataloaders(
    train_df: pd.DataFrame,
    val_df:   pd.DataFrame,
    test_df:  pd.DataFrame,
    tokenizer: EsmTokenizer,
    cfg: dict,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train / val / test DataLoaders.

    Returns:
        (train_loader, val_loader, test_loader)
    """
    mc = cfg["model"]
    tc = cfg["training"]

    train_ds = ProteinDataset(train_df["sequence"], train_df["label_id"], tokenizer, mc["max_token_len"])
    val_ds   = ProteinDataset(val_df["sequence"],   val_df["label_id"],   tokenizer, mc["max_token_len"])
    test_ds  = ProteinDataset(test_df["sequence"],  test_df["label_id"],  tokenizer, mc["max_token_len"])

    train_loader = DataLoader(train_ds, batch_size=tc["batch_size"], shuffle=True,  num_workers=tc["num_workers"], pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=tc["batch_size"], shuffle=False, num_workers=tc["num_workers"])
    test_loader  = DataLoader(test_ds,  batch_size=tc["batch_size"], shuffle=False, num_workers=tc["num_workers"])

    print(f"DataLoaders → train={len(train_loader)} batches  val={len(val_loader)}  test={len(test_loader)}")
    return train_loader, val_loader, test_loader
