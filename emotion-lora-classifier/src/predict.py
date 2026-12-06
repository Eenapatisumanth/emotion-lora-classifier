"""Run the fine-tuned model on new text.

    python -m src.predict "i finally got the job, i can't stop smiling"
"""
from __future__ import annotations

import argparse

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer


class EmotionClassifier:
    def __init__(self, model_dir: str = "outputs/emotion-lora/model"):
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        try:  # LoRA adapter directory
            from peft import AutoPeftModelForSequenceClassification

            self.model = AutoPeftModelForSequenceClassification.from_pretrained(model_dir)
        except (ValueError, OSError):  # fully fine-tuned model directory
            self.model = AutoModelForSequenceClassification.from_pretrained(model_dir)
        self.model.eval()

    @torch.no_grad()
    def predict(self, texts: list[str]) -> list[dict]:
        enc = self.tokenizer(texts, padding=True, truncation=True, max_length=64, return_tensors="pt")
        probs = torch.softmax(self.model(**enc).logits, dim=-1)
        id2label = self.model.config.id2label
        results = []
        for row in probs:
            top = int(row.argmax())
            results.append({
                "label": id2label[top],
                "score": round(float(row[top]), 4),
                "all": {id2label[i]: round(float(p), 4) for i, p in enumerate(row)},
            })
        return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("texts", nargs="+")
    parser.add_argument("--model-dir", default="outputs/emotion-lora/model")
    args = parser.parse_args()
    clf = EmotionClassifier(args.model_dir)
    for text, res in zip(args.texts, clf.predict(args.texts), strict=True):
        print(f"{res['label']:>9} ({res['score']:.2f})  {text}")


if __name__ == "__main__":
    main()
