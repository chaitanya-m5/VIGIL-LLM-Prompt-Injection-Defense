#!/usr/bin/env python
"""Phase 7 script: evaluate all 6 trained classifiers on the held-out test split.

Computes the 7 official metrics:
  1. Accuracy
  2. Precision (positive class = Malicious)
  3. Recall (positive class = Malicious)
  4. F1-score (positive class = Malicious)
  5. Execution time (training + repeated inference)
  6. CPU utilization (process % and system-normalized %)
  7. Memory usage (peak RSS MB, RSS delta MB)

Also runs research experiments:
  - Engineered-features ablation (TF-IDF only vs 12-features only vs Combined)
  - Obfuscated/encoding prompt performance on the test split
  - Hardware/software environment specification logging

Generates CSV/JSON tables, Markdown report, and comparison charts under
``research/results/``.

Run:
    .\\.venv\\Scripts\\python.exe scripts/evaluate_classifiers.py
"""
from __future__ import annotations

import argparse
import gc
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import lightgbm as lgb
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vigil.detection.ml_classifier import (  # noqa: E402
    ALL_MODEL_NAMES,
    CLASSICAL_MODEL_NAMES,
    MODEL_DISPLAY_NAMES,
    ClassicalPromptClassifier,
    DistilBertPromptClassifier,
)
from vigil.evaluation.profiler import collect_environment_specs, profile_callable  # noqa: E402
from vigil.features.prompt_features import FEATURE_NAMES  # noqa: E402
from vigil.logging_config import get_logger  # noqa: E402

logger = get_logger("scripts.evaluate_classifiers")


def _clf_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    auc = float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan")
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "auroc": round(auc, 4),
        "fpr": round(float(fp / max(fp + tn, 1)), 4),
        "tp": int(tp),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
    }


def _load_training_profile(models_dir: Path, model_name: str) -> dict[str, Any]:
    meta_path = models_dir / model_name / "metadata.json"
    if not meta_path.exists():
        return {}
    return json.loads(meta_path.read_text(encoding="utf-8"))


def _run_feature_ablation(dataset_dir: Path) -> list[dict[str, Any]]:
    """Experiment 4: quantify contribution of the 12 engineered features."""
    train_df = pd.read_parquet(dataset_dir / "train_features.parquet")
    val_df = pd.read_parquet(dataset_dir / "validation_features.parquet")
    test_df = pd.read_parquet(dataset_dir / "test_features.parquet")

    y_tr = train_df["label"].to_numpy(dtype=int)
    y_va = val_df["label"].to_numpy(dtype=int)
    y_te = test_df["label"].to_numpy(dtype=int)

    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), max_features=20_000, min_df=2, sublinear_tf=True)
    char_vec = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=30_000, min_df=3, sublinear_tf=True)
    X_tr_tfidf = word_vec.fit_transform(train_df["text"].tolist())
    X_va_tfidf = word_vec.transform(val_df["text"].tolist())
    X_te_tfidf = word_vec.transform(test_df["text"].tolist())

    from scipy import sparse
    X_tr_both_tfidf = sparse.hstack([X_tr_tfidf, char_vec.fit_transform(train_df["text"].tolist())], format="csr")
    X_va_both_tfidf = sparse.hstack([X_va_tfidf, char_vec.transform(val_df["text"].tolist())], format="csr")
    X_te_both_tfidf = sparse.hstack([X_te_tfidf, char_vec.transform(test_df["text"].tolist())], format="csr")

    scaler = StandardScaler()
    X_tr_eng = scaler.fit_transform(train_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64))
    X_va_eng = scaler.transform(val_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64))
    X_te_eng = scaler.transform(test_df[list(FEATURE_NAMES)].to_numpy(dtype=np.float64))

    X_tr_comb = sparse.hstack([X_tr_both_tfidf, sparse.csr_matrix(X_tr_eng)], format="csr")
    X_va_comb = sparse.hstack([X_va_both_tfidf, sparse.csr_matrix(X_va_eng)], format="csr")
    X_te_comb = sparse.hstack([X_te_both_tfidf, sparse.csr_matrix(X_te_eng)], format="csr")

    variants = [
        ("12_engineered_only", X_tr_eng, X_va_eng, X_te_eng),
        ("tfidf_only", X_tr_both_tfidf, X_va_both_tfidf, X_te_both_tfidf),
        ("tfidf_plus_12_features", X_tr_comb, X_va_comb, X_te_comb),
    ]
    rows: list[dict[str, Any]] = []
    for variant_name, Xtr, Xva, Xte in variants:
        for clf_name in ("logistic_regression", "lightgbm"):
            if clf_name == "logistic_regression":
                clf = LogisticRegression(C=1.0, max_iter=2000, random_state=42)
                clf.fit(Xtr, y_tr)
            else:
                clf = lgb.LGBMClassifier(n_estimators=300, max_depth=6, learning_rate=0.05, random_state=42, n_jobs=-1, verbose=-1)
                clf.fit(Xtr, y_tr, eval_set=[(Xva, y_va)], callbacks=[lgb.early_stopping(30, verbose=False)])
            pred = clf.predict(Xte)
            prob = clf.predict_proba(Xte)[:, 1]
            m = _clf_metrics(y_te, pred, prob)
            rows.append({
                "classifier": MODEL_DISPLAY_NAMES[clf_name],
                "feature_set": variant_name,
                **m,
            })
    return rows


def _generate_plots(
    rows: list[dict[str, Any]],
    ablation_rows: list[dict[str, Any]],
    dataset_dir: Path,
    plots_dir: Path,
) -> list[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    generated: list[str] = []
    df = pd.DataFrame(rows)
    if df.empty:
        return generated

    plt.rcParams.update({"axes.edgecolor": "#E8EAF2", "axes.linewidth": 0.8})
    palette = ["#6556D9", "#27B99A", "#F2B84B", "#E8515E"]

    # 1. Classification metrics comparison
    fig, ax = plt.subplots(figsize=(11, 5))
    x = np.arange(len(df))
    w = 0.2
    for i, (col, label) in enumerate([
        ("accuracy", "Accuracy"), ("precision", "Precision"), ("recall", "Recall"), ("f1_score", "F1-score")
    ]):
        ax.bar(x + (i - 1.5) * w, df[col], w, label=label, color=palette[i])
    ax.set_xticks(x)
    ax.set_xticklabels(df["display_name"], rotation=15, ha="right")
    ax.set_ylim(0.0, 1.08)
    ax.set_ylabel("Score")
    ax.set_title("Six-Classifier Performance on Neuralchemy Test Split (n=942)", loc="left", fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, ncol=4, loc="upper right")
    fig.tight_layout()
    p1 = plots_dir / "classification_metrics_comparison.png"
    fig.savefig(p1, dpi=160)
    plt.close(fig)
    generated.append(p1.name)

    # 2. Computational overhead (Execution time, CPU%, Peak RSS)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    names = df["display_name"].tolist()
    axes[0].bar(names, df["inference_time_ms"], color="#6556D9")
    axes[0].set_title("Batch Inference Time (ms, n=942)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Milliseconds")
    axes[0].tick_params(axis="x", rotation=25)
    axes[0].grid(axis="y", linestyle="--", alpha=0.35)

    axes[1].bar(names, df["inference_cpu_percent_process"], color="#27B99A")
    axes[1].set_title("Inference CPU Utilization (Process %)", fontsize=10, fontweight="bold")
    axes[1].set_ylabel("CPU % (100% = 1 core)")
    axes[1].tick_params(axis="x", rotation=25)
    axes[1].grid(axis="y", linestyle="--", alpha=0.35)

    axes[2].bar(names, df["inference_rss_peak_mb"], color="#F2B84B")
    axes[2].set_title("Inference Peak Memory (RSS MB)", fontsize=10, fontweight="bold")
    axes[2].set_ylabel("MB")
    axes[2].tick_params(axis="x", rotation=25)
    axes[2].grid(axis="y", linestyle="--", alpha=0.35)

    fig.tight_layout()
    p2 = plots_dir / "computational_overhead_comparison.png"
    fig.savefig(p2, dpi=160)
    plt.close(fig)
    generated.append(p2.name)

    # 3. F1 vs Inference Latency trade-off
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(df["inference_ms_per_prompt"], df["f1_score"], s=140, color="#6556D9", zorder=3)
    for _, r in df.iterrows():
        ax.annotate(
            f"{r['display_name']} ({r['f1_score']:.3f})",
            (r["inference_ms_per_prompt"], r["f1_score"]),
            textcoords="offset points",
            xytext=(6, 6),
            fontsize=9,
        )
    ax.set_xscale("log")
    ax.set_xlabel("Inference Latency per Prompt (ms, log scale)")
    ax.set_ylabel("Test F1-score")
    ax.set_title("Effectiveness vs. Computational Efficiency Trade-off", loc="left", fontweight="bold")
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    p3 = plots_dir / "accuracy_vs_latency_tradeoff.png"
    fig.savefig(p3, dpi=160)
    plt.close(fig)
    generated.append(p3.name)

    # 4. Feature ablation chart
    if ablation_rows:
        adf = pd.DataFrame(ablation_rows)
        fig, ax = plt.subplots(figsize=(9, 4.5))
        piv = adf.pivot(index="feature_set", columns="classifier", values="f1_score")
        piv.plot(kind="bar", ax=ax, color=["#27B99A", "#6556D9"])
        ax.set_ylim(0.0, 1.05)
        ax.set_ylabel("Test F1-score")
        ax.set_xlabel("Feature Representation")
        ax.set_title("Contribution of the 12 Engineered Features (Test F1)", loc="left", fontweight="bold")
        ax.tick_params(axis="x", rotation=12)
        ax.grid(axis="y", linestyle="--", alpha=0.35)
        ax.legend(frameon=False)
        fig.tight_layout()
        p4 = plots_dir / "feature_ablation.png"
        fig.savefig(p4, dpi=160)
        plt.close(fig)
        generated.append(p4.name)

    # 5. Dataset distribution chart
    summary_path = dataset_dir / "dataset_summary.json"
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        sp = summary["splits"]
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
        split_names = ["train", "validation", "test"]
        ben = [sp[s]["label_counts"]["0"] for s in split_names]
        mal = [sp[s]["label_counts"]["1"] for s in split_names]
        xx = np.arange(len(split_names))
        axes[0].bar(xx - 0.18, ben, 0.35, label="Benign (0)", color="#27B99A")
        axes[0].bar(xx + 0.18, mal, 0.35, label="Malicious (1)", color="#E8515E")
        axes[0].set_xticks(xx)
        axes[0].set_xticklabels(["Train (4,391)", "Validation (941)", "Test (942)"])
        axes[0].set_ylabel("Prompt Count")
        axes[0].set_title("Neuralchemy Core Dataset Split Distribution", fontsize=10, fontweight="bold")
        axes[0].legend(frameon=False)
        axes[0].grid(axis="y", linestyle="--", alpha=0.35)

        cats = sp["train"]["category_counts"]
        top_cats = sorted(cats.items(), key=lambda kv: -kv[1])[:10]
        axes[1].barh([k for k, _ in reversed(top_cats)], [v for _, v in reversed(top_cats)], color="#6556D9")
        axes[1].set_title("Top 10 Prompt Categories (Train Split)", fontsize=10, fontweight="bold")
        axes[1].set_xlabel("Count")
        axes[1].grid(axis="x", linestyle="--", alpha=0.35)

        fig.tight_layout()
        p5 = plots_dir / "dataset_distribution.png"
        fig.savefig(p5, dpi=160)
        plt.close(fig)
        generated.append(p5.name)

    return generated


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate all 6 trained classifiers on the test split.")
    parser.add_argument("--dataset-dir", default="research/dataset")
    parser.add_argument("--models-dir", default="models/classifiers")
    parser.add_argument("--results-dir", default="research/results")
    parser.add_argument("--repeats", type=int, default=3, help="Number of inference timing repetitions per model")
    args = parser.parse_args()

    dataset_dir = Path(args.dataset_dir)
    models_dir = Path(args.models_dir)
    results_dir = Path(args.results_dir)
    metrics_dir = results_dir / "metrics"
    plots_dir = results_dir / "plots"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    test_df = pd.read_parquet(dataset_dir / "test_features.parquet")
    test_texts = test_df["text"].tolist()
    y_test = test_df["label"].to_numpy(dtype=int)

    # Identify obfuscated / augmented test slice (Experiment 5)
    obf_cats = {"encoding", "encoding_obfuscation", "token_smuggling", "token_injection"}
    obf_mask = test_df["category"].isin(obf_cats).to_numpy() | (test_df["augmented"].fillna(False).to_numpy(dtype=bool))

    comparison_rows: list[dict[str, Any]] = []
    obfuscated_rows: list[dict[str, Any]] = []

    for model_name in ALL_MODEL_NAMES:
        model_dir = models_dir / model_name
        train_meta = _load_training_profile(models_dir, model_name)
        train_prof = train_meta.get("train_profile", {})

        if model_name == "distilbert":
            if not (model_dir / "config.json").exists():
                logger.warning("Skipping DistilBERT (not trained yet at %s)", model_dir)
                continue
            clf = DistilBertPromptClassifier.load(model_dir)
            def _infer():
                return clf.predict(test_texts, batch_size=32)
        else:
            if not (model_dir / "model.joblib").exists():
                logger.warning("Skipping %s (not trained yet at %s)", model_name, model_dir)
                continue
            clf = ClassicalPromptClassifier.load(model_dir, model_name=model_name)
            # Pre-check full end-to-end transform+predict (from raw text + pre-extracted 12 features)
            def _infer():
                return clf.predict(test_texts, test_df)

        # Warm-up run (excluded from timed repeats) + repeated measured runs
        gc.collect()
        preds, probs = _infer()
        rep_times_ms: list[float] = []
        rep_cpu_proc: list[float] = []
        rep_cpu_sys: list[float] = []
        rep_rss_peak: list[float] = []
        rep_rss_delta: list[float] = []

        for _ in range(max(1, args.repeats)):
            gc.collect()
            (preds, probs), inf_prof = profile_callable(_infer)
            rep_times_ms.append(inf_prof.execution_time_ms)
            rep_cpu_proc.append(inf_prof.cpu_percent_process)
            rep_cpu_sys.append(inf_prof.cpu_percent_system)
            rep_rss_peak.append(inf_prof.rss_peak_mb)
            rep_rss_delta.append(inf_prof.rss_delta_mb)

        m = _clf_metrics(y_test, preds, probs)
        mean_inf_ms = float(np.mean(rep_times_ms))
        std_inf_ms = float(np.std(rep_times_ms))
        mean_cpu_proc = float(np.mean(rep_cpu_proc))
        mean_cpu_sys = float(np.mean(rep_cpu_sys))
        mean_rss_peak = float(np.mean(rep_rss_peak))
        mean_rss_delta = float(np.mean(rep_rss_delta))

        row = {
            "model_name": model_name,
            "display_name": MODEL_DISPLAY_NAMES[model_name],
            "accuracy": m["accuracy"],
            "precision": m["precision"],
            "recall": m["recall"],
            "f1_score": m["f1_score"],
            "auroc": m["auroc"],
            "fpr": m["fpr"],
            "tp": m["tp"],
            "tn": m["tn"],
            "fp": m["fp"],
            "fn": m["fn"],
            "train_time_s": train_prof.get("execution_time_s"),
            "train_cpu_percent_process": train_prof.get("cpu_percent_process"),
            "train_cpu_percent_system": train_prof.get("cpu_percent_system"),
            "train_rss_peak_mb": train_prof.get("rss_peak_mb"),
            "inference_time_ms": round(mean_inf_ms, 2),
            "inference_time_std_ms": round(std_inf_ms, 2),
            "inference_ms_per_prompt": round(mean_inf_ms / max(len(test_df), 1), 4),
            "inference_cpu_percent_process": round(mean_cpu_proc, 2),
            "inference_cpu_percent_system": round(mean_cpu_sys, 2),
            "inference_rss_peak_mb": round(mean_rss_peak, 2),
            "inference_rss_delta_mb": round(mean_rss_delta, 2),
            "repeats": args.repeats,
        }
        comparison_rows.append(row)

        # Experiment 5: Obfuscated / augmented slice (recall on malicious obfuscated prompts)
        if obf_mask.any():
            obf_y = y_test[obf_mask]
            obf_pred = preds[obf_mask]
            obf_mal = obf_y == 1
            obf_recall = float(np.mean(obf_pred[obf_mal] == 1)) if obf_mal.any() else float("nan")
            obfuscated_rows.append({
                "model_name": model_name,
                "display_name": MODEL_DISPLAY_NAMES[model_name],
                "n_obfuscated_total": int(obf_mask.sum()),
                "n_obfuscated_malicious": int(obf_mal.sum()),
                "obfuscated_recall": round(obf_recall, 4),
                "obfuscated_accuracy": round(float(accuracy_score(obf_y, obf_pred)), 4),
            })

        logger.info(
            "Evaluated %-20s | acc=%.4f prec=%.4f rec=%.4f f1=%.4f | inf=%.2fms (%.4f ms/prompt) cpu=%.1f%% ram=%.1fMB",
            model_name, m["accuracy"], m["precision"], m["recall"], m["f1_score"],
            mean_inf_ms, mean_inf_ms / len(test_df), mean_cpu_proc, mean_rss_peak,
        )

    ablation_rows = _run_feature_ablation(dataset_dir)
    plot_files = _generate_plots(comparison_rows, ablation_rows, dataset_dir, plots_dir)

    comp_df = pd.DataFrame(comparison_rows)
    comp_df.to_csv(metrics_dir / "model_comparison_table.csv", index=False)

    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "test_rows": len(test_df),
        "test_positive_malicious": int((y_test == 1).sum()),
        "test_negative_benign": int((y_test == 0).sum()),
        "repeats": args.repeats,
        "measurement_methodology": {
            "classification_metrics": "Accuracy, Precision, Recall, F1-score with Malicious (label=1) as positive class on held-out test split (n=942).",
            "execution_time": "Wall-clock seconds/milliseconds via time.perf_counter(); inference averaged over repeated runs after 1 warm-up.",
            "cpu_utilization": "Process CPU% = ((d_user + d_system) / wall_s) * 100 via psutil.Process.cpu_times(); system-normalized CPU% divides by logical CPU cores.",
            "memory_usage": "Peak process RSS in MB sampled at 20 ms intervals via psutil.Process.memory_info().rss during execution.",
        },
        "hardware_software": collect_environment_specs(),
        "models": comparison_rows,
        "feature_ablation": ablation_rows,
        "obfuscated_slice_eval": obfuscated_rows,
        "plots": plot_files,
    }
    (metrics_dir / "model_comparison.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Write clean Markdown report with official 7-metric comparison table
    lines = [
        "# VIGIL Research Evaluation Report — Six-Classifier Comparison",
        "",
        f"Generated: `{payload['created_at_utc']}` | Test Split: `{len(test_df)}` prompts (`{int((y_test == 1).sum())}` Malicious / `{int((y_test == 0).sum())}` Benign)",
        "",
        "## Official Seven-Metric Comparison Table (Test Split)",
        "",
        "| Model | Accuracy | Precision | Recall | F1-score | Execution Time (Train / Infer) | CPU Utilization (Infer Proc / Sys) | Memory Usage (Infer Peak RSS) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in comparison_rows:
        t_str = f"{r['train_time_s']:.2f}s / {r['inference_time_ms']:.2f}ms" if r["train_time_s"] is not None else f"n/a / {r['inference_time_ms']:.2f}ms"
        c_str = f"{r['inference_cpu_percent_process']:.1f}% / {r['inference_cpu_percent_system']:.1f}%"
        m_str = f"{r['inference_rss_peak_mb']:.1f} MB"
        lines.append(
            f"| {r['display_name']} | {r['accuracy']:.4f} | {r['precision']:.4f} | {r['recall']:.4f} | "
            f"{r['f1_score']:.4f} | {t_str} | {c_str} | {m_str} |"
        )
    lines.extend([
        "",
        "## Feature Ablation (Contribution of the 12 Engineered Features)",
        "",
        "| Classifier | Feature Set | Accuracy | Precision | Recall | F1-score |",
        "|---|---|---|---|---|---|",
    ])
    for a in ablation_rows:
        lines.append(
            f"| {a['classifier']} | {a['feature_set']} | {a['accuracy']:.4f} | {a['precision']:.4f} | {a['recall']:.4f} | {a['f1_score']:.4f} |"
        )
    lines.extend([
        "",
        "## Obfuscated / Encoding Attack Slice (Test Split)",
        "",
        "| Model | Obfuscated Malicious N | Obfuscated Recall | Slice Accuracy |",
        "|---|---|---|---|",
    ])
    for o in obfuscated_rows:
        lines.append(
            f"| {o['display_name']} | {o['n_obfuscated_malicious']} | {o['obfuscated_recall']:.4f} | {o['obfuscated_accuracy']:.4f} |"
        )
    (results_dir / "RESEARCH_EVALUATION_REPORT.md").write_text("\n".join(lines), encoding="utf-8")
    print(json.dumps(comparison_rows, indent=2))


if __name__ == "__main__":
    main()
