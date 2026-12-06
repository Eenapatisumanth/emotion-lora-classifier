# Emotion Classification with LoRA Fine-Tuning

This project fine-tunes **DistilBERT** to classify the emotion of a short text into one of six classes: sadness, joy, love, anger, fear or surprise. It uses **LoRA (Low-Rank Adaptation)**, which trains **1.3% of the model's parameters** and still beats a strong classical baseline on every class.

**Dataset:** [dair-ai/emotion](https://huggingface.co/datasets/dair-ai/emotion), English Twitter messages with 16k train, 2k validation and 2k test examples. The classes are imbalanced: *joy* makes up 35% of the data and *surprise* only 4%.

## Results (held-out test set, 2,000 examples)

| Model | Trainable params | Accuracy | Macro F1 |
|---|---|---|---|
| TF-IDF (1–2 grams) + Logistic Regression | n/a | 0.882 | 0.837 |
| **DistilBERT + LoRA (r=16)** | **890K of 67.8M (1.31%)** | **0.912** | **0.868** |

The LoRA model was trained on an **8,000-example subset for 3 epochs on a 2-core CPU, in 28 minutes**. Training on the full 16k examples, or on a GPU for more epochs, should raise these numbers further.

Per-class F1 scores:

| | sadness | joy | love | anger | fear | surprise |
|---|---|---|---|---|---|---|
| Baseline | 0.918 | 0.909 | 0.762 | 0.882 | 0.855 | 0.696 |
| LoRA | **0.947** | **0.937** | **0.795** | **0.901** | **0.887** | **0.740** |

Confusion matrix for the LoRA model (rows are true labels, columns are predictions):

| true \ pred | sadness | joy | love | anger | fear | surprise |
|---|---|---|---|---|---|---|
| **sadness** | 554 | 8 | 0 | 11 | 8 | 0 |
| **joy** | 6 | 651 | 28 | 2 | 1 | 7 |
| **love** | 3 | 30 | 124 | 2 | 0 | 0 |
| **anger** | 17 | 4 | 1 | 240 | 13 | 0 |
| **fear** | 7 | 0 | 0 | 2 | 208 | 7 |
| **surprise** | 2 | 1 | 0 | 1 | 15 | 47 |

### Error analysis

- **Love and joy** account for most errors (58 of 176). Both are positive emotions with overlapping vocabulary, for example "i feel so lucky to have you".
- **Surprise and fear** are confused because both describe a sudden reaction. Surprise is also the smallest class, which is why its F1 is lowest.
- **Anger is often predicted as sadness** (17 cases), mostly for complaint-style tweets.
- Because the classes are imbalanced, I report **macro F1** alongside accuracy. Accuracy alone would hide weak performance on *love* and *surprise*.

## How LoRA works here

Instead of updating a weight matrix `W` directly, LoRA freezes it and learns a low-rank update `ΔW = B·A`, where `A` has shape `r × d` and `B` has shape `d × r`, with `r = 16`. I apply it to the attention query and value projections (`q_lin`, `v_lin`) and also train the classification head. The benefits:

- The saved adapter is about 3.5 MB, compared with 255 MB for a full copy of DistilBERT
- It needs less optimizer memory, so it fits on small GPUs and even CPUs
- One frozen base model can serve several task-specific adapters

## Usage

```bash
git clone https://github.com/Eenapatisumanth/emotion-lora-classifier.git
cd emotion-lora-classifier/emotion-lora-classifier

pip install -r requirements.txt

python -m src.baseline                                       # TF-IDF baseline
python -m src.train --train-limit 8000 --epochs 3 --lr 5e-4 --lora-r 16 --lora-alpha 32   # what I ran on CPU
python -m src.train --epochs 3                               # full dataset (GPU recommended)
python -m src.train --full-finetune --lr 2e-5                # compare with full fine-tuning

python -m src.predict "i finally got the job and i can't stop smiling" "why does nobody ever listen to me"
```

The training script uses early stopping on validation macro F1 and keeps the best checkpoint. It writes `reports/lora_metrics.json` and `reports/confusion_matrix.md`.

## Project structure

```
src/data.py       dataset loading, label maps, tokenisation
src/baseline.py   TF-IDF + logistic regression baseline
src/train.py      LoRA / full fine-tuning with Hugging Face Trainer + PEFT
src/metrics.py    accuracy, macro F1, per-class report, confusion matrix
src/predict.py    inference CLI (loads LoRA adapters or full models)
tests/            fast unit tests using a tiny randomly initialised BERT
reports/          saved metrics from the runs above
```

## Next steps

- Train on the full dataset on a GPU and compare LoRA ranks (4, 8, 16, 32) against full fine-tuning
- Use a class-weighted loss or oversampling to improve the *surprise* class
- Export to ONNX for faster CPU inference and serve it behind a FastAPI endpoint
