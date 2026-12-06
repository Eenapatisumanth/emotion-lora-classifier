"""Classical baseline: TF-IDF + Logistic Regression.

A strong, cheap baseline is essential: the transformer has to beat it by a
meaningful margin to justify its extra cost.

    python -m src.baseline
"""
from __future__ import annotations

import json
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from .data import load_emotion
from .metrics import full_report


def build_baseline() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, C=5.0, class_weight="balanced")),
    ])


def main() -> None:
    ds = load_emotion()
    model = build_baseline().fit(ds["train"]["text"], ds["train"]["label"])
    report = full_report(ds["test"]["label"], model.predict(ds["test"]["text"]))
    out = Path("reports/baseline_metrics.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(report, indent=2))
    print(f"TF-IDF + LogReg | accuracy={report['accuracy']} macro_f1={report['macro_f1']}")


if __name__ == "__main__":
    main()
