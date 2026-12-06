"""Fast tests that run without downloading a model or dataset."""
import argparse

import numpy as np
from transformers import BertConfig, BertForSequenceClassification

from src.baseline import build_baseline
from src.data import ID2LABEL, LABEL2ID, LABELS
from src.metrics import compute_metrics, confusion_markdown, full_report
from src.train import build_model, count_params


def test_label_maps_are_consistent():
    assert len(LABELS) == 6
    assert all(LABEL2ID[ID2LABEL[i]] == i for i in range(6))


def test_compute_metrics():
    logits = np.eye(6)[[0, 1, 2, 3, 4, 5, 0]]
    labels = np.array([0, 1, 2, 3, 4, 5, 1])
    m = compute_metrics((logits, labels))
    assert abs(m["accuracy"] - 6 / 7) < 1e-9 and 0 < m["macro_f1"] < 1


def test_full_report_and_confusion_matrix():
    r = full_report([0, 1, 2, 2], [0, 1, 2, 1])
    assert r["confusion_matrix"][2][1] == 1
    assert "| **sadness** |" in confusion_markdown(r["confusion_matrix"])


def test_baseline_learns_simple_pattern():
    texts = ["i feel so happy today", "this is joyful", "i am terrified", "so scared right now"] * 5
    y = [1, 1, 4, 4] * 5
    model = build_baseline().fit(texts, y)
    assert model.predict(["happy and joyful"])[0] == 1


def test_lora_trains_only_a_small_fraction(monkeypatch, tmp_path):
    cfg = BertConfig(vocab_size=100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64, num_labels=6)
    BertForSequenceClassification(cfg).save_pretrained(tmp_path)
    args = argparse.Namespace(full_finetune=False, lora_r=4, lora_alpha=8, lora_dropout=0.0)
    model = build_model(str(tmp_path), args)
    trainable, total = count_params(model)
    assert 0 < trainable < 0.2 * total
