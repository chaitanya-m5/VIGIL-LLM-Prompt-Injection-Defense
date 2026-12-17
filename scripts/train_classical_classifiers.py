#!/usr/bin/env python
"""Phase 4 script: tune, train, profile, and save the 5 classical ML classifiers.

Models trained on ``research/dataset/{train,validation}_features.parquet``:
  1. Logistic Regression
  2. Decision Tree
  3. Random Forest
  4. Linear SVM (+ validation Platt calibration for probability estimates)
  5. LightGBM

Hyperparameters are tuned exclusively using ``train`` and ``validation`` splits.
Training wall time, CPU utilization, and memory usage are measured via
``vigil.evaluation.profiler.profile_callable`` and saved alongside model artifacts.

Run:
    .\\.venv\\Scripts\\python.exe scripts/train_classical_classifiers.py
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vigil.detection.ml_classifier import (  # noqa: E402
    CLASSICAL_MODEL_NAMES,
    MODEL_DISPLAY_NAMES,
    ClassicalPromptClassifier,
    build_classical_feature_matrix,
)
from vigil.evaluation.profiler import collect_environment_specs, profile_callable  # noqa: E402
from vigil.features.prompt_features import FEATURE_NAMES  # noqa: E402
from vigil.logging_config import get_logger  # noqa: E402

logger = get_logger("scripts.train_classical_classifiers")
SEED = 42


def _metrics_dict(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
    }


def _build_estimator(model_name: str, params: dict[str, Any]):
    if model_name == "logistic_regression":
        return LogisticRegression(max_iter=2000, random_state=SEED, **params)
    if model_name == "decision_tree":
        return DecisionTreeClassifier(random_state=SEED, **params)
    if model_name == "random_forest":
        return RandomForestClassifier(random_state=SEED, n_jobs=-1, **params)
    if model_name == "linear_svm":
        return LinearSVC(random_state=SEED, max_iter=5000, **params)
    if model_name == "lightgbm":
        return lgb.LGBMClassifier(
            objective="binary",
            random_state=SEED,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
    raise ValueError(f"Unsupported model: {model_name}")


PARAM_GRID: dict[str, list[dict[str, Any]]] = {
    "logistic_regression": [
        {"C": 0.5, "class_weight": None},
        {"C": 1.0, "class_weight": None},
        {"C": 3.0, "class_weight": None},
        {"C": 1.0, "class_weight": "balanced"},
    ],
    "decision_tree": [
        {"max_depth": 10, "min_samples_leaf": 2},
        {"max_depth": 18, "min_samples_leaf": 2},
        {"max_depth": 28, "min_samples_leaf": 4},
        {"max_depth": None, "min_samples_leaf": 5},
    ],
    "random_forest": [
        {"n_estimators": 200, "max_depth": 20, "min_samples_leaf": 2},
        {"n_estimators": 300, "max_depth": 35, "min_samples_leaf": 1},
        {"n_estimators": 300, "max_depth": None, "min_samples_leaf": 2},
    ],
    "linear_svm": [
        {"C": 0.25},
        {"C": 0.5},
        {"C": 1.0},
        {"C": 2.0},
    ],
    "lightgbm": [
        {"n_estimators": 300, "max_depth": 6, "learning_rate": 0.05, "num_leaves": 31},
        {"n_estimators": 400, "max_depth": 8, "learning_rate": 0.05, "num_leaves": 63},
        {"n_estimators": 300, "max_depth": -1, "learning_rate": 0.08, "num_leaves": 31},
    ],
}


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and tune the 5 classical ML classifiers.")
    parser.add_argument("--dataset-dir", default="research/dataset")
    parser.add_argument("--models-dir", default="models/classifiers")
    parser.add_argument("--results-dir", default="research/results")
    args = parser.parse_args()

    warnings.filterwarnings("ignore", category=UserWarning)
    dataset_dir = Path(args.dataset_dir)
    models_dir = Path(args.models_dir)
    results_dir = Path(args.results_dir)
    (results_dir / "metrics").mkdir(parents=True, exist_ok=True)
    (results_dir / "experiment_logs").mkdir(parents=True, exist_ok=True)

    train_df = pd.read_parquet(dataset_dir / "train_features.parquet")
    val_df = pd.read_parquet(dataset_dir / "validation_features.parquet")

    train_texts = train_df["text"].tolist()
    val_texts = val_df["text"].tolist()
    y_train = train_df["label"].to_numpy(dtype=int)
    y_val = val_df["label"].to_numpy(dtype=int)

    # Fit shared TF-IDF vectorizers and StandardScaler on TRAIN split only
    def _fit_vectorizers():
        word_vec = TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            max_features=20_000,
            min_df=2,
            sublinear_tf=True,
        )
        char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            max_features=30_000,
            min_df=3,
            sublinear_tf=True,
        )
        scaler = StandardScaler()
        word_vec.fit(train_texts)
        char_vec.fit(train_texts)
        scaler.fit(train_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64))
        X_tr = build_classical_feature_matrix(train_texts, train_df, word_vec, char_vec, scaler)
        X_va = build_classical_feature_matrix(val_texts, val_df, word_vec, char_vec, scaler)
        return word_vec, char_vec, scaler, X_tr, X_va

    (word_vec, char_vec, scaler, X_train, X_val), vec_profile = profile_callable(_fit_vectorizers)
    logger.info(
        "Fitted TF-IDF + feature scaler in %.2fs | matrix shape train=%s val=%s nnz=%d",
        vec_profile.execution_time_s, X_train.shape, X_val.shape, X_train.nnz,
    )

    feature_names_combined = (
        [f"word:{t}" for t in word_vec.get_feature_names_out()]
        + [f"char:{t}" for t in char_vec.get_feature_names_out()]
        + [f"eng:{f}" for f in FEATURE_NAMES]
    )

    training_summary: dict[str, Any] = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "dataset_splits": {"train": len(train_df), "validation": len(val_df)},
        "feature_dimensions": {
            "word_tfidf": len(word_vec.vocabulary_),
            "char_tfidf": len(char_vec.vocabulary_),
            "engineered_features": len(FEATURE_NAMES),
            "total_sparse_dim": int(X_train.shape[1]),
        },
        "vectorizer_fit_profile": vec_profile.to_dict(),
        "hardware_software": collect_environment_specs(),
        "models": {},
    }

    for model_name in CLASSICAL_MODEL_NAMES:
        candidates = PARAM_GRID[model_name]
        tuning_trials: list[dict[str, Any]] = []
        best_f1 = -1.0
        best_params: dict[str, Any] = candidates[0]

        for params in candidates:
            est = _build_estimator(model_name, params)
            if model_name == "lightgbm":
                est.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
                est.fit(X_train, y_train)
            val_pred = est.predict(X_val)
            m = _metrics_dict(y_val, val_pred)
            tuning_trials.append({"params": params, "val_metrics": m})
            if m["f1"] > best_f1:
                best_f1 = m["f1"]
                best_params = params

        # Profile the final training run cleanly with best hyperparameters
        def _train_final():
            final_est = _build_estimator(model_name, best_params)
            if model_name == "lightgbm":
                final_est.fit(
                    X_train,
                    y_train,
                    eval_set=[(X_val, y_val)],
                    callbacks=[lgb.early_stopping(30, verbose=False)],
                )
            else:
                final_est.fit(X_train, y_train)
            return final_est

        final_est, train_profile = profile_callable(_train_final)

        platt_cal = None
        if model_name == "linear_svm":
            val_margins = final_est.decision_function(X_val).reshape(-1, 1)
            platt_cal = LogisticRegression(random_state=SEED)
            platt_cal.fit(val_margins, y_val)

        val_pred_final = final_est.predict(X_val)
        val_metrics = _metrics_dict(y_val, val_pred_final)

        # Extract top feature importances where supported
        top_features: list[dict[str, Any]] = []
        if hasattr(final_est, "feature_importances_"):
            imps = np.asarray(final_est.feature_importances_, dtype=float)
            top_idx = np.argsort(-imps)[:25]
            top_features = [
                {"feature": feature_names_combined[int(i)], "importance": round(float(imps[i]), 6)}
                for i in top_idx if imps[i] > 0
            ]
        elif hasattr(final_est, "coef_"):
            coefs = np.asarray(final_est.coef_, dtype=float).ravel()
            top_idx = np.argsort(-np.abs(coefs))[:25]
            top_features = [
                {"feature": feature_names_combined[int(i)], "weight": round(float(coefs[i]), 6)}
                for i in top_idx
            ]

        # Engineered-only feature importances / weights
        eng_offset = len(word_vec.vocabulary_) + len(char_vec.vocabulary_)
        eng_importance: dict[str, float] = {}
        if hasattr(final_est, "feature_importances_"):
            imps = np.asarray(final_est.feature_importances_, dtype=float)
            total_imp = max(float(imps.sum()), 1e-9)
            for j, fname in enumerate(FEATURE_NAMES):
                eng_importance[fname] = round(float(imps[eng_offset + j] / total_imp), 6)
        elif hasattr(final_est, "coef_"):
            coefs = np.asarray(final_est.coef_, dtype=float).ravel()
            for j, fname in enumerate(FEATURE_NAMES):
                eng_importance[fname] = round(float(coefs[eng_offset + j]), 6)

        model_meta = {
            "model_name": model_name,
            "display_name": MODEL_DISPLAY_NAMES[model_name],
            "best_params": best_params,
            "val_metrics": val_metrics,
            "train_profile": train_profile.to_dict(),
            "engineered_feature_importance": eng_importance,
            "top_features": top_features,
        }
        wrapper = ClassicalPromptClassifier(
            model_name=model_name,
            estimator=final_est,
            word_vectorizer=word_vec,
            char_vectorizer=char_vec,
            scaler=scaler,
            platt_calibrator=platt_cal,
            metadata=model_meta,
        )
        wrapper.save(models_dir / model_name)

        training_summary["models"][model_name] = {
            **model_meta,
            "tuning_trials": tuning_trials,
        }
        logger.info(
            "Trained %-20s | val_f1=%.4f val_acc=%.4f | time=%.3fs cpu_proc=%.1f%% peak_ram=%.1fMB",
            model_name,
            val_metrics["f1"],
            val_metrics["accuracy"],
            train_profile.execution_time_s,
            train_profile.cpu_percent_process,
            train_profile.rss_peak_mb,
        )

    out_json = results_dir / "metrics" / "classical_training_summary.json"
    out_json.write_text(json.dumps(training_summary, indent=2), encoding="utf-8")
    (results_dir / "experiment_logs" / "classical_training_log.json").write_text(
        json.dumps(training_summary, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        k: {"val_metrics": v["val_metrics"], "best_params": v["best_params"], "train_profile": v["train_profile"]}
        for k, v in training_summary["models"].items()
    }, indent=2))


if __name__ == "__main__":
    main()
