"""Evaluation metrics and report helpers."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from .data import LABELS


def compute_metrics(eval_pred) -> dict[str, float]:
    """Metric function in the format expected by `transformers.Trainer`."""
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "macro_f1": f1_score(labels, preds, average="macro"),
    }


def full_report(labels, preds) -> dict:
    ids = list(range(len(LABELS)))
    return {
        "accuracy": round(float(accuracy_score(labels, preds)), 4),
        "macro_f1": round(float(f1_score(labels, preds, average="macro")), 4),
        "per_class": classification_report(labels, preds, labels=ids, target_names=LABELS,
                                           output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(labels, preds, labels=ids).tolist(),
    }


def confusion_markdown(cm: list[list[int]]) -> str:
    header = "| true \\ pred | " + " | ".join(LABELS) + " |"
    sep = "|" + "---|" * (len(LABELS) + 1)
    rows = [f"| **{LABELS[i]}** | " + " | ".join(map(str, row)) + " |" for i, row in enumerate(cm)]
    return "\n".join([header, sep, *rows])
