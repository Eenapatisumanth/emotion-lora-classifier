"""Dataset loading and tokenisation for the emotion classification task."""
from __future__ import annotations

from datasets import DatasetDict, load_dataset

DATASET = "dair-ai/emotion"
LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"]
ID2LABEL = dict(enumerate(LABELS))
LABEL2ID = {label: i for i, label in ID2LABEL.items()}


def load_emotion(train_limit: int | None = None, seed: int = 42) -> DatasetDict:
    """Load train/validation/test splits, optionally subsampling the train split."""
    ds = load_dataset(DATASET)
    if train_limit and train_limit < len(ds["train"]):
        ds["train"] = ds["train"].shuffle(seed=seed).select(range(train_limit))
    return ds


def tokenize_dataset(ds: DatasetDict, tokenizer, max_length: int = 64) -> DatasetDict:
    def _tok(batch):
        return tokenizer(batch["text"], truncation=True, max_length=max_length)

    return ds.map(_tok, batched=True, remove_columns=["text"])


def label_distribution(ds) -> dict[str, int]:
    counts = {label: 0 for label in LABELS}
    for y in ds["label"]:
        counts[ID2LABEL[y]] += 1
    return counts
