"""
tests/test_esm2.py
──────────────────
Unit tests — no GPU, no internet, no real ESM-2 weights required.

Uses a tiny mock backbone so tests run in seconds on CPU.
Run with:  pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import pytest


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def cfg():
    return {
        "data": {
            "email":            "test@test.com",
            "max_proteins":     10,
            "min_seq_len":      10,
            "max_seq_len":      100,
            "cache_path":       "/tmp/test_prot_cache.csv",
            "function_classes": ["kinase", "protease"],
            "train_frac":       0.70,
            "val_frac":         0.15,
            "test_frac":        0.15,
            "seed":             42,
        },
        "model": {
            "esm_model":               "facebook/esm2_t6_8M_UR50D",
            "max_token_len":           64,
            "classifier_hidden":       16,
            "dropout":                 0.0,
            "pooling":                 "cls",
            "finetune_mode":           "frozen",
            "unfreeze_last_n_layers":  1,
        },
        "training": {
            "epochs":           2,
            "batch_size":       2,
            "learning_rate":    1e-3,
            "weight_decay":     1e-4,
            "patience":         3,
            "max_norm":         1.0,
            "num_workers":      0,
            "backbone_lr":      1e-5,
        },
        "output": {
            "results_dir":   "/tmp/test_results",
            "checkpoint":    "/tmp/test_results/best_model.pt",
            "label_encoder": "/tmp/test_results/le.pkl",
        },
    }


SEQS = [
    "MENFQKVEKIGEGTYGVVYK",    # short kinase fragment
    "IVGGYTCGANTVPYQVSLNS",    # short protease fragment
    "MEEPQSDPSVEPPLSQETFS",    # short TF fragment
    "ACDEFGHIKLMNPQRSTVWY",    # all 20 AAs
]


# ── Data tests ─────────────────────────────────────────────────────────────────

class TestData:

    def test_preprocess_splits(self, cfg, tmp_path):
        from src.data import preprocess

        df = pd.DataFrame({
            "sequence": SEQS * 5,
            "label":    (["kinase"] * 10 + ["protease"] * 10),
        })

        cfg["output"]["label_encoder"] = str(tmp_path / "le.pkl")
        train_df, val_df, test_df, le  = preprocess(df, cfg, label_encoder_path=cfg["output"]["label_encoder"])

        total = len(train_df) + len(val_df) + len(test_df)
        assert total == len(df.drop_duplicates(subset=["sequence"]))
        assert set(le.classes_) == {"kinase", "protease"}
        assert os.path.exists(cfg["output"]["label_encoder"])

    def test_label_encoder_roundtrip(self, cfg, tmp_path):
        from src.data import preprocess, load_label_encoder

        df = pd.DataFrame({
            "sequence": SEQS,
            "label":    ["kinase", "protease", "kinase", "protease"],
        })
        le_path = str(tmp_path / "le.pkl")
        _, _, _, le_orig = preprocess(df, cfg, label_encoder_path=le_path)
        le_loaded = load_label_encoder(le_path)
        assert list(le_orig.classes_) == list(le_loaded.classes_)

    def test_protein_dataset(self, cfg):
        pytest.importorskip("transformers")
        from transformers import EsmTokenizer
        from src.data import ProteinDataset

        tokenizer = EsmTokenizer.from_pretrained(cfg["model"]["esm_model"])
        ds = ProteinDataset(SEQS, [0, 1, 0, 1], tokenizer, max_length=64)

        assert len(ds) == 4
        item = ds[0]
        assert "input_ids"      in item
        assert "attention_mask" in item
        assert "labels"         in item
        assert item["input_ids"].shape == (64,)


# ── Model tests ────────────────────────────────────────────────────────────────

class MockESM2:
    """Tiny stand-in for EsmModel to avoid downloading weights in tests."""
    class Config:
        hidden_size = 32
    config = Config()

    class Encoder:
        class Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.linear = nn.Linear(32, 32)
        class LayerNorm(nn.Module):
            def forward(self, x): return x
        def __init__(self):
            self.layer = nn.ModuleList([MockESM2.Encoder.Layer() for _ in range(2)])
            self.emb_layer_norm_after = MockESM2.Encoder.LayerNorm()

    class Output:
        def __init__(self, h): self.last_hidden_state = h

    def __init__(self):
        self.encoder = MockESM2.Encoder()
        self._proj   = nn.Linear(4, 32)  # dummy

    def parameters(self): return iter([p for m in self.encoder.layer for p in m.parameters()])

    def __call__(self, input_ids, attention_mask):
        B, L = input_ids.shape
        h = torch.randn(B, L, 32)
        return MockESM2.Output(h)

    def from_pretrained(self, *a, **kw): return self


def make_mock_classifier(num_classes=3, pooling="cls", finetune="frozen"):
    """Build ESM2Classifier with a patched backbone (no download)."""
    from src.model import ESM2Classifier
    import unittest.mock as mock

    with mock.patch("src.model.EsmModel.from_pretrained", return_value=MockESM2()):
        model = ESM2Classifier.__new__(ESM2Classifier)
        nn.Module.__init__(model)
        model.pooling       = pooling
        model.finetune_mode = finetune
        model.esm2          = MockESM2()

        model.classifier = nn.Sequential(
            nn.LayerNorm(32),
            nn.Linear(32, 16),
            nn.GELU(),
            nn.Linear(16, num_classes),
        )
    return model


class TestModel:

    def test_cls_pooling_shape(self):
        model  = make_mock_classifier(num_classes=3, pooling="cls")
        B, L   = 4, 32
        ids    = torch.zeros(B, L, dtype=torch.long)
        mask   = torch.ones(B, L, dtype=torch.long)
        out    = model(ids, mask)
        assert out.shape == (B, 3)

    def test_mean_pooling_shape(self):
        model  = make_mock_classifier(num_classes=3, pooling="mean")
        B, L   = 4, 32
        ids    = torch.zeros(B, L, dtype=torch.long)
        mask   = torch.ones(B, L, dtype=torch.long)
        out    = model(ids, mask)
        assert out.shape == (B, 3)

    def test_get_embeddings_shape(self):
        model = make_mock_classifier(num_classes=3, pooling="cls")
        B, L  = 4, 32
        ids   = torch.zeros(B, L, dtype=torch.long)
        mask  = torch.ones(B, L, dtype=torch.long)
        embs  = model.get_embeddings(ids, mask)
        assert embs.shape == (B, 32)

    def test_parameter_summary(self):
        model = make_mock_classifier(num_classes=3)
        s     = model.parameter_summary()
        for key in ["total", "trainable", "frozen", "pct_trainable"]:
            assert key in s
        assert s["total"] >= s["trainable"]


# ── Metrics / predict tests ───────────────────────────────────────────────────

class TestPredict:

    def test_predict_one_output_keys(self, cfg):
        pytest.importorskip("transformers")
        from transformers import EsmTokenizer
        from sklearn.preprocessing import LabelEncoder
        from src.predict import predict_one

        tokenizer = EsmTokenizer.from_pretrained(cfg["model"]["esm_model"])
        le = LabelEncoder().fit(["kinase", "protease", "tf"])

        model = make_mock_classifier(num_classes=3, pooling="cls")
        result = predict_one(
            SEQS[0], model, tokenizer, le,
            device=torch.device("cpu"),
            max_len=64, verbose=False,
        )

        assert "predicted_class" in result
        assert "confidence"      in result
        assert "all_scores"      in result
        assert 0.0 <= result["confidence"] <= 1.0

    def test_batch_predict_shape(self, cfg):
        pytest.importorskip("transformers")
        from transformers import EsmTokenizer
        from sklearn.preprocessing import LabelEncoder
        from src.predict import predict_batch

        tokenizer = EsmTokenizer.from_pretrained(cfg["model"]["esm_model"])
        le = LabelEncoder().fit(["kinase", "protease", "tf"])
        model = make_mock_classifier(num_classes=3)

        df = predict_batch(SEQS, model, tokenizer, le, device=torch.device("cpu"),
                           batch_size=2, max_len=64)
        assert len(df) == len(SEQS)
        assert "predicted_class" in df.columns
        assert "confidence" in df.columns


# ── Embed tests ────────────────────────────────────────────────────────────────

class TestEmbed:

    def test_linear_probe(self):
        from src.embed import train_linear_probe

        rng  = np.random.default_rng(42)
        embs = rng.normal(size=(60, 32)).astype(np.float32)
        lbls = np.array([0] * 30 + [1] * 30)

        result = train_linear_probe(embs, lbls, class_names=["A", "B"])
        assert "train_acc" in result
        assert "test_acc"  in result
        assert 0.0 <= result["test_acc"] <= 1.0

    def test_save_load_embeddings(self, tmp_path):
        from src.embed import save_embeddings, load_embeddings

        embs = np.random.randn(10, 32).astype(np.float32)
        lbls = np.arange(10)
        path = str(tmp_path / "embs.npz")

        save_embeddings(embs, lbls, path)
        e2, l2 = load_embeddings(path)

        np.testing.assert_allclose(embs, e2)
        np.testing.assert_array_equal(lbls, l2)
