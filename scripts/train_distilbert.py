#!/usr/bin/env python
"""Phase 5 script: fine-tune DistilBERT on raw prompt text (train + validation).

Uses ``distilbert-base-uncased`` and its WordPiece tokenizer on the exact same
``train`` and ``validation`` splits used by the classical ML models, with
validation-driven best-checkpoint selection and early stopping.

Uses length-bucketed batching (padding only to each batch's local max length)
for efficient CPU training without altering gradients or data coverage. Profiles
training wall time, CPU utilization, and memory usage via
``vigil.evaluation.profiler.profile_callable`` and saves the fine-tuned model,
tokenizer, and training logs under ``models/classifiers/distilbert/``.

Run:
    .\\.venv\\Scripts\\python.exe scripts/train_distilbert.py
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_linear_schedule_with_warmup,
    set_seed,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vigil.evaluation.profiler import collect_environment_specs, profile_callable  # noqa: E402
from vigil.logging_config import get_logger  # noqa: E402

logger = get_logger("scripts.train_distilbert")
SEED = 42


def _make_length_bucketed_batches(
    texts: list[str],
    labels: list[int],
    tokenizer: Any,
    max_length: int,
    batch_size: int,
    rng: np.random.Generator,
    shuffle: bool = True,
) -> list[dict[str, torch.Tensor]]:
    """Tokenize and form length-bucketed batches (minimizes CPU padding overhead)."""
    enc = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
    items = [
        {"input_ids": enc["input_ids"][i], "attention_mask": enc["attention_mask"][i], "label": int(labels[i])}
        for i in range(len(texts))
    ]
    if shuffle:
        # Sort by length with small random jitter so batches have uniform lengths yet vary across epochs
        order = sorted(range(len(items)), key=lambda i: len(items[i]["input_ids"]) + float(rng.uniform(0, 6)))
    else:
        order = sorted(range(len(items)), key=lambda i: len(items[i]["input_ids"]))

    batches_idx = [order[i : i + batch_size] for i in range(0, len(order), batch_size)]
    if shuffle:
        rng.shuffle(batches_idx)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    tensors: list[dict[str, torch.Tensor]] = []
    for b_idx in batches_idx:
        max_len = max(len(items[i]["input_ids"]) for i in b_idx)
        input_ids = []
        attn_mask = []
        y = []
        for i in b_idx:
            ids = items[i]["input_ids"]
            mask = items[i]["attention_mask"]
            pad_len = max_len - len(ids)
            input_ids.append(ids + [pad_id] * pad_len)
            attn_mask.append(mask + [0] * pad_len)
            y.append(items[i]["label"])
        tensors.append({
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
            "labels": torch.tensor(y, dtype=torch.long),
        })
    return tensors


def _evaluate_batches(model: Any, batches: list[dict[str, torch.Tensor]], device: torch.device) -> dict[str, float]:
    model.eval()
    all_preds: list[int] = []
    all_labels: list[int] = []
    total_loss = 0.0
    total_n = 0
    with torch.no_grad():
        for batch in batches:
            batch_dev = {k: v.to(device) for k, v in batch.items()}
            out = model(**batch_dev)
            bs = batch_dev["labels"].size(0)
            total_loss += float(out.loss.item()) * bs
            total_n += bs
            preds = torch.argmax(out.logits, dim=-1).cpu().tolist()
            all_preds.extend(preds)
            all_labels.extend(batch_dev["labels"].cpu().tolist())
    y_true = np.asarray(all_labels, dtype=int)
    y_pred = np.asarray(all_preds, dtype=int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "eval_loss": round(total_loss / max(total_n, 1), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune DistilBERT for prompt injection detection.")
    parser.add_argument("--dataset-dir", default="research/dataset")
    parser.add_argument("--model-dir", default="models/classifiers/distilbert")
    parser.add_argument("--results-dir", default="research/results")
    parser.add_argument("--base-model", default="distilbert-base-uncased")
    parser.add_argument("--max-length", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-5)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()

    set_seed(SEED)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    dataset_dir = Path(args.dataset_dir)
    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (results_dir / "experiment_logs").mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(dataset_dir / "train.parquet")[["text", "label"]]
    val_df = pd.read_parquet(dataset_dir / "validation.parquet")[["text", "label"]]

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=args.offline)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.base_model,
        num_labels=2,
        id2label={0: "Benign", 1: "Malicious"},
        label2id={"Benign": 0, "Malicious": 1},
        local_files_only=args.offline,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    rng = np.random.default_rng(SEED)
    val_batches = _make_length_bucketed_batches(
        val_df["text"].tolist(),
        val_df["label"].tolist(),
        tokenizer,
        args.max_length,
        args.eval_batch_size,
        rng,
        shuffle=False,
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    steps_per_epoch = int(np.ceil(len(train_df) / args.batch_size))
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=max(1, int(0.1 * total_steps)),
        num_training_steps=total_steps,
    )

    log_history: list[dict[str, Any]] = []

    def _run_training() -> dict[str, Any]:
        best_f1 = -1.0
        best_state: dict[str, torch.Tensor] | None = None
        best_val_metrics: dict[str, float] = {}
        final_train_loss = 0.0
        patience_left = 1

        for epoch in range(1, args.epochs + 1):
            model.train()
            train_batches = _make_length_bucketed_batches(
                train_df["text"].tolist(),
                train_df["label"].tolist(),
                tokenizer,
                args.max_length,
                args.batch_size,
                rng,
                shuffle=True,
            )
            running_loss = 0.0
            seen = 0
            for step, batch in enumerate(train_batches, start=1):
                optimizer.zero_grad()
                batch_dev = {k: v.to(device) for k, v in batch.items()}
                out = model(**batch_dev)
                loss = out.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                bs = batch_dev["labels"].size(0)
                running_loss += float(loss.item()) * bs
                seen += bs
                if step % 35 == 0 or step == len(train_batches):
                    logger.info(
                        "DistilBERT epoch %d/%d | step %d/%d | avg_loss=%.4f",
                        epoch, args.epochs, step, len(train_batches), running_loss / max(seen, 1),
                    )

            final_train_loss = running_loss / max(seen, 1)
            val_metrics = _evaluate_batches(model, val_batches, device)
            log_history.append({
                "epoch": epoch,
                "train_loss": round(final_train_loss, 4),
                **{f"val_{k}": v for k, v in val_metrics.items()},
            })
            logger.info(
                "DistilBERT epoch %d validation: acc=%.4f prec=%.4f rec=%.4f f1=%.4f loss=%.4f",
                epoch, val_metrics["accuracy"], val_metrics["precision"],
                val_metrics["recall"], val_metrics["f1"], val_metrics["eval_loss"],
            )

            if val_metrics["f1"] > best_f1:
                best_f1 = val_metrics["f1"]
                best_val_metrics = val_metrics
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                patience_left = 1
            else:
                patience_left -= 1
                if patience_left < 0:
                    logger.info("Early stopping triggered at epoch %d", epoch)
                    break

        if best_state is not None:
            model.load_state_dict(best_state)
        return {"train_loss": round(final_train_loss, 6), "val_metrics": best_val_metrics}

    logger.info(
        "Starting DistilBERT fine-tuning (%s) on %d train / %d val rows (device=%s, max_length=%d, epochs=%d)",
        args.base_model, len(train_df), len(val_df), device.type, args.max_length, args.epochs,
    )
    train_summary, train_profile = profile_callable(_run_training)

    model.save_pretrained(str(model_dir))
    tokenizer.save_pretrained(str(model_dir))

    meta: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model_name": "distilbert",
        "display_name": "DistilBERT",
        "base_model": args.base_model,
        "max_length": args.max_length,
        "epochs_configured": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "seed": SEED,
        "train_loss": train_summary["train_loss"],
        "val_metrics": train_summary["val_metrics"],
        "train_profile": train_profile.to_dict(),
        "log_history": log_history,
        "hardware_software": collect_environment_specs(),
    }
    (model_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    (results_dir / "metrics" / "distilbert_training_summary.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )
    (results_dir / "experiment_logs" / "distilbert_training_log.json").write_text(
        json.dumps(meta, indent=2), encoding="utf-8"
    )

    print(json.dumps({
        "val_metrics": meta["val_metrics"],
        "train_loss": meta["train_loss"],
        "train_profile": meta["train_profile"],
    }, indent=2))


if __name__ == "__main__":
    main()
