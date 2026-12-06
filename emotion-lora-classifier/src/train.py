"""Fine-tune a transformer for emotion classification with LoRA.

    python -m src.train --model distilbert-base-uncased --epochs 3
    python -m src.train --train-limit 4000 --epochs 2   # quick CPU run
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from peft import LoraConfig, TaskType, get_peft_model
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    EarlyStoppingCallback,
    Trainer,
    TrainingArguments,
    set_seed,
)

from .data import ID2LABEL, LABEL2ID, LABELS, load_emotion, tokenize_dataset
from .metrics import compute_metrics, confusion_markdown, full_report

# attention projection names differ between architectures
TARGET_MODULES = {
    "distilbert": ["q_lin", "v_lin"],
    "bert": ["query", "value"],
    "roberta": ["query", "value"],
}


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="distilbert-base-uncased")
    p.add_argument("--output-dir", default="outputs/emotion-lora")
    p.add_argument("--epochs", type=float, default=3)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--max-length", type=int, default=64)
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--lora-dropout", type=float, default=0.1)
    p.add_argument("--train-limit", type=int, default=None, help="subsample training set for fast runs")
    p.add_argument("--full-finetune", action="store_true", help="disable LoRA and train all weights")
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args(argv)


def build_model(model_name: str, args: argparse.Namespace):
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )
    if args.full_finetune:
        return model
    family = next((k for k in TARGET_MODULES if k in model.config.model_type), None)
    if family is None:
        raise ValueError(f"Set LoRA target modules for model type {model.config.model_type}")
    config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=TARGET_MODULES[family],
    )
    return get_peft_model(model, config)


def count_params(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    return trainable, total


def main(argv=None) -> dict:
    args = parse_args(argv)
    set_seed(args.seed)
    out = Path(args.output_dir)

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    ds = tokenize_dataset(load_emotion(args.train_limit, args.seed), tokenizer, args.max_length)
    model = build_model(args.model, args)
    trainable, total = count_params(model)
    print(f"Trainable params: {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    steps_per_epoch = math.ceil(len(ds["train"]) / args.batch_size)
    warmup_steps = int(0.06 * steps_per_epoch * args.epochs)  # 6% linear warmup

    training_args = TrainingArguments(
        output_dir=str(out / "checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=64,
        weight_decay=0.01,
        warmup_steps=warmup_steps,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        save_total_limit=1,
        logging_steps=50,
        report_to="none",
        seed=args.seed,
    )
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        data_collator=DataCollatorWithPadding(tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )

    start = time.time()
    trainer.train()
    train_minutes = (time.time() - start) / 60

    preds = trainer.predict(ds["test"])
    report = full_report(preds.label_ids, np.argmax(preds.predictions, axis=-1))
    report.update({
        "model": args.model,
        "method": "full fine-tune" if args.full_finetune else f"LoRA r={args.lora_r}",
        "train_examples": len(ds["train"]),
        "trainable_params": trainable,
        "total_params": total,
        "train_minutes": round(train_minutes, 1),
    })

    model.save_pretrained(out / "model")
    tokenizer.save_pretrained(out / "model")
    reports = Path("reports")
    reports.mkdir(exist_ok=True)
    (reports / "lora_metrics.json").write_text(json.dumps(report, indent=2))
    (reports / "confusion_matrix.md").write_text(confusion_markdown(report["confusion_matrix"]) + "\n")
    print(f"Test accuracy={report['accuracy']} macro_f1={report['macro_f1']} ({train_minutes:.1f} min)")
    return report


if __name__ == "__main__":
    main()
