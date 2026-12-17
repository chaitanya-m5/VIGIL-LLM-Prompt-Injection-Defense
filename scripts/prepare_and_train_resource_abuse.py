#!/usr/bin/env python
"""Phase 8 script: generate, verify, train, and evaluate the Resource-Abuse Detector.

Creates the separate labelled resource-abuse dataset under
``research/dataset/resource_abuse/``, trains a TF-IDF + numeric resource
classifier, compares Logistic Regression vs LightGBM on validation, evaluates on
the held-out test split (including benign long prompts vs repetitive floods and
malicious non-abusive prompts), and saves the trained detector to
``models/resource_abuse/``.

Run:
    .\\.venv\\Scripts\\python.exe scripts/prepare_and_train_resource_abuse.py
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vigil.data.resource_abuse_dataset import (  # noqa: E402
    build_resource_abuse_dataset,
    save_resource_abuse_dataset,
)
from vigil.detection.resource_abuse import (  # noqa: E402
    ResourceAbuseDetector,
    ResourceBudgetConfig,
    resource_numeric_features,
)
from vigil.evaluation.profiler import profile_callable  # noqa: E402
from vigil.logging_config import get_logger  # noqa: E402

logger = get_logger("scripts.prepare_and_train_resource_abuse")
SEED = 42


def _metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "fpr": round(float(fp / max(fp + tn, 1)), 4),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build resource-abuse dataset and train detector.")
    parser.add_argument("--dataset-dir", default="research/dataset/resource_abuse")
    parser.add_argument("--model-dir", default="models/resource_abuse")
    parser.add_argument("--results-dir", default="research/results/metrics")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    model_dir = Path(args.model_dir)
    results_dir = Path(args.results_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    df = build_resource_abuse_dataset(seed=SEED)
    ds_summary = save_resource_abuse_dataset(df, out_dir=dataset_dir)

    train_df = df[df["split"] == "train"].reset_index(drop=True)
    val_df = df[df["split"] == "validation"].reset_index(drop=True)
    test_df = df[df["split"] == "test"].reset_index(drop=True)

    vec = TfidfVectorizer(ngram_range=(1, 2), max_features=8000, sublinear_tf=True)
    scaler = StandardScaler()

    X_tr_txt = vec.fit_transform(train_df["text"].tolist())
    X_va_txt = vec.transform(val_df["text"].tolist())
    X_te_txt = vec.transform(test_df["text"].tolist())

    X_tr_num = scaler.fit_transform(resource_numeric_features(train_df["text"].tolist()))
    X_va_num = scaler.transform(resource_numeric_features(val_df["text"].tolist()))
    X_te_num = scaler.transform(resource_numeric_features(test_df["text"].tolist()))

    X_tr = sparse.hstack([X_tr_txt, sparse.csr_matrix(X_tr_num)], format="csr")
    X_va = sparse.hstack([X_va_txt, sparse.csr_matrix(X_va_num)], format="csr")
    X_te = sparse.hstack([X_te_txt, sparse.csr_matrix(X_te_num)], format="csr")

    y_tr = train_df["label"].to_numpy(dtype=int)
    y_va = val_df["label"].to_numpy(dtype=int)
    y_te = test_df["label"].to_numpy(dtype=int)

    candidates = {
        "logistic_regression": LogisticRegression(C=1.0, max_iter=1000, random_state=SEED),
        "lightgbm": lgb.LGBMClassifier(
            n_estimators=150, max_depth=5, learning_rate=0.08, random_state=SEED, verbose=-1
        ),
    }

    best_name = "logistic_regression"
    best_val_f1 = -1.0
    candidate_results: dict[str, Any] = {}

    for name, est in candidates.items():
        _, prof = profile_callable(est.fit, X_tr, y_tr)
        va_pred = est.predict(X_va)
        va_m = _metrics(y_va, va_pred)
        candidate_results[name] = {"val_metrics": va_m, "train_profile": prof.to_dict()}
        if va_m["f1_score"] > best_val_f1:
            best_val_f1 = va_m["f1_score"]
            best_name = name

    best_model = candidates[best_name]
    te_pred, inf_prof = profile_callable(best_model.predict, X_te)
    te_metrics = _metrics(y_te, te_pred)

    joblib.dump(best_model, model_dir / "model.joblib")
    joblib.dump(vec, model_dir / "tfidf.joblib")
    joblib.dump(scaler, model_dir / "scaler.joblib")

    # End-to-end detector assessment on test categories (including benign_long_context)
    detector = ResourceAbuseDetector(budget=ResourceBudgetConfig(), model_dir=model_dir)
    cat_breakdown: dict[str, dict[str, Any]] = {}
    for cat in sorted(test_df["category"].unique()):
        sub = test_df[test_df["category"] == cat]
        assessments = [detector.assess(t) for t in sub["text"].tolist()]
        flagged = sum(1 for a in assessments if a.policy_action in ("limit_resource", "block"))
        cat_breakdown[cat] = {
            "count": len(sub),
            "true_label": int(sub["label"].iloc[0]),
            "flagged_limit_or_block": flagged,
            "mean_abuse_score": round(float(np.mean([a.abuse_score for a in assessments])), 4),
            "mean_input_tokens": round(float(np.mean([a.estimated_input_tokens for a in assessments])), 2),
        }

    # Budget ablation experiment (Experiment 8): default vs strict budget on test split
    strict_detector = ResourceAbuseDetector(
        budget=ResourceBudgetConfig(max_input_tokens=300, warn_input_tokens=150, max_output_budget=512, limited_output_budget=128),
        model_dir=model_dir,
    )
    default_budgets = [detector.assess(t).recommended_output_budget for t in test_df["text"].tolist()]
    strict_budgets = [strict_detector.assess(t).recommended_output_budget for t in test_df["text"].tolist()]

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_summary": ds_summary,
        "selected_model": best_name,
        "candidates": candidate_results,
        "test_metrics": te_metrics,
        "test_inference_profile": inf_prof.to_dict(),
        "category_breakdown_test": cat_breakdown,
        "budget_ablation": {
            "default_mean_output_budget": round(float(np.mean(default_budgets)), 2),
            "strict_mean_output_budget": round(float(np.mean(strict_budgets)), 2),
        },
    }
    (model_dir / "metadata.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (results_dir / "resource_abuse_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
