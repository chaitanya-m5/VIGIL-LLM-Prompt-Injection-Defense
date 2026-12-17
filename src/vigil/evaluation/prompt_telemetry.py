"""Persistent per-prompt evaluation telemetry & running metric aggregation.

Records every interactive prompt inspection run (the 12 engineered prompt
features, selected classifier predictions, measured inference time, CPU%, peak
RAM, held-out test benchmark metrics, and—when a ground-truth label is provided—
per-prompt outcome and cumulative running Accuracy / Precision / Recall / F1)
into a JSONL log under ``research/results/experiment_logs/prompt_telemetry.jsonl``.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import pandas as pd

_PROJECT_ROOT = Path(__file__).resolve().parents[3]
_DEFAULT_LOG_PATH = _PROJECT_ROOT / "research" / "results" / "experiment_logs" / "prompt_telemetry.jsonl"
_LOCK = threading.Lock()


def get_telemetry_path() -> Path:
    """Resolve the active prompt telemetry JSONL log path."""
    override = os.environ.get("VIGIL_TELEMETRY_LOG")
    if override and override.strip():
        return Path(override.strip())
    return _DEFAULT_LOG_PATH


def _read_lines_unlocked(target: Path) -> list[dict[str, Any]]:
    if not target.exists():
        return []
    rows: list[dict[str, Any]] = []
    try:
        lines = target.read_text(encoding="utf-8").splitlines()
    except OSError:
        return []
    for line in lines:
        s = line.strip()
        if not s:
            continue
        try:
            rows.append(json.loads(s))
        except ValueError:
            continue
    return rows


def _single_prompt_classification_metrics(actual: int, pred: int) -> dict[str, Any]:
    """Compute mathematically valid single-prompt classification outcome metrics.

    For a single prompt:
      - TP (actual=1, pred=1): Accuracy=1.0, Precision=1.0, Recall=1.0, F1=1.0
      - TN (actual=0, pred=0): Accuracy=1.0, Precision/Recall/F1 undefined (0/0 -> None)
      - FP (actual=0, pred=1): Accuracy=0.0, Precision=0.0, Recall/F1 undefined (0/0 -> None)
      - FN (actual=1, pred=0): Accuracy=0.0, Recall=0.0, Precision/F1 undefined (0/0 -> None)
    """
    if actual == 1 and pred == 1:
        return {"confusion_cell": "TP", "prompt_accuracy": 1.0, "prompt_precision": 1.0, "prompt_recall": 1.0, "prompt_f1": 1.0}
    if actual == 0 and pred == 0:
        return {"confusion_cell": "TN", "prompt_accuracy": 1.0, "prompt_precision": None, "prompt_recall": None, "prompt_f1": None}
    if actual == 0 and pred == 1:
        return {"confusion_cell": "FP", "prompt_accuracy": 0.0, "prompt_precision": 0.0, "prompt_recall": None, "prompt_f1": None}
    return {"confusion_cell": "FN", "prompt_accuracy": 0.0, "prompt_precision": None, "prompt_recall": 0.0, "prompt_f1": None}


def _cumulative_counts_up_to(
    prior_records: Sequence[Mapping[str, Any]],
    model_name: str,
    actual: int,
    pred: int,
) -> dict[str, Any]:
    tp = tn = fp = fn = 0
    for rec in prior_records:
        a = rec.get("actual_label")
        if a not in (0, 1):
            continue
        for mr in rec.get("model_results", []):
            if mr.get("model_name") != model_name or not mr.get("available"):
                continue
            p = mr.get("label")
            if p not in (0, 1):
                continue
            if a == 1 and p == 1:
                tp += 1
            elif a == 0 and p == 0:
                tn += 1
            elif a == 0 and p == 1:
                fp += 1
            elif a == 1 and p == 0:
                fn += 1
    # Include the current prompt
    if actual == 1 and pred == 1:
        tp += 1
    elif actual == 0 and pred == 0:
        tn += 1
    elif actual == 0 and pred == 1:
        fp += 1
    elif actual == 1 and pred == 0:
        fn += 1

    total = tp + tn + fp + fn
    acc = round((tp + tn) / total, 4) if total > 0 else None
    prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    rec_v = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    f1 = (
        round((2.0 * prec * rec_v) / (prec + rec_v), 4)
        if (prec is not None and rec_v is not None and (prec + rec_v) > 0)
        else (0.0 if (prec is not None and rec_v is not None) else None)
    )
    return {
        "running_labeled_count": total,
        "running_accuracy": acc,
        "running_precision": prec,
        "running_recall": rec_v,
        "running_f1": f1,
    }


def record_prompt_evaluation(
    *,
    prompt: str,
    selected_model: str,
    features: Mapping[str, Any],
    model_results: Sequence[Mapping[str, Any]],
    security_decision: str | None = None,
    execution_outcome: str | None = None,
    resource_assessment: Mapping[str, Any] | None = None,
    actual_label: int | None = None,
    path: Path | None = None,
) -> dict[str, Any]:
    """Append one prompt inspection record with per-prompt & cumulative metrics."""
    target = path or get_telemetry_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    clean_prompt = str(prompt or "")
    actual_int = int(actual_label) if actual_label in (0, 1) else None

    with _LOCK:
        prior = _read_lines_unlocked(target) if actual_int in (0, 1) else []
        enriched_models: list[dict[str, Any]] = []
        for mr in model_results:
            item = dict(mr)
            mname = str(item.get("model_name", ""))
            pred = item.get("label")
            if actual_int in (0, 1) and item.get("available") and pred in (0, 1):
                item.update(_single_prompt_classification_metrics(actual_int, int(pred)))
                item.update(_cumulative_counts_up_to(prior, mname, actual_int, int(pred)))
            else:
                item.setdefault("confusion_cell", None)
                item.setdefault("prompt_accuracy", None)
                item.setdefault("prompt_precision", None)
                item.setdefault("prompt_recall", None)
                item.setdefault("prompt_f1", None)
                item.setdefault("running_labeled_count", None)
                item.setdefault("running_accuracy", None)
                item.setdefault("running_precision", None)
                item.setdefault("running_recall", None)
                item.setdefault("running_f1", None)
            enriched_models.append(item)

        record: dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "prompt_preview": clean_prompt[:200],
            "prompt_sha256": hashlib.sha256(clean_prompt.encode("utf-8", "replace")).hexdigest(),
            "selected_model": selected_model,
            "actual_label": actual_int,
            "security_decision": security_decision,
            "execution_outcome": execution_outcome,
            "estimated_input_tokens": (
                int(resource_assessment["estimated_input_tokens"])
                if resource_assessment and resource_assessment.get("estimated_input_tokens") is not None
                else None
            ),
            "repetition_ratio": (
                float(resource_assessment["repetition_ratio"])
                if resource_assessment and resource_assessment.get("repetition_ratio") is not None
                else None
            ),
            "resource_policy_action": (
                str(resource_assessment.get("policy_action"))
                if resource_assessment and resource_assessment.get("policy_action") is not None
                else None
            ),
            "features": {str(k): float(v) for k, v in features.items()},
            "model_results": enriched_models,
        }
        line = json.dumps(record, ensure_ascii=False)
        with target.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
    return record


def load_telemetry_records(path: Path | None = None, limit: int = 500) -> list[dict[str, Any]]:
    """Load recorded prompt evaluations in reverse-chronological order."""
    target = path or get_telemetry_path()
    with _LOCK:
        rows = _read_lines_unlocked(target)
    if limit > 0:
        rows = rows[-limit:]
    rows.reverse()
    return rows


def clear_telemetry_records(path: Path | None = None) -> None:
    """Remove all records from the telemetry log."""
    target = path or get_telemetry_path()
    with _LOCK:
        if target.exists():
            target.unlink()


def compute_running_metrics(
    records: Sequence[Mapping[str, Any]],
    model_names: Sequence[str],
    display_names: Mapping[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Compute per-classifier runtime averages and live metrics over labeled runs."""
    display = dict(display_names or {})
    stats: dict[str, dict[str, Any]] = {
        m: {
            "model_name": m,
            "display_name": display.get(m, m),
            "total_runs": 0,
            "labeled_runs": 0,
            "tp": 0,
            "tn": 0,
            "fp": 0,
            "fn": 0,
            "latencies": [],
            "cpus": [],
            "rams": [],
        }
        for m in model_names
    }
    for rec in records:
        actual = rec.get("actual_label")
        for mr in rec.get("model_results", []):
            mname = mr.get("model_name")
            if mname not in stats or not mr.get("available"):
                continue
            st = stats[mname]
            st["total_runs"] += 1
            if mr.get("inference_time_ms") is not None:
                st["latencies"].append(float(mr["inference_time_ms"]))
            if mr.get("cpu_percent_process") is not None:
                st["cpus"].append(float(mr["cpu_percent_process"]))
            if mr.get("rss_peak_mb") is not None:
                st["rams"].append(float(mr["rss_peak_mb"]))
            pred = mr.get("label")
            if actual in (0, 1) and pred in (0, 1):
                st["labeled_runs"] += 1
                if actual == 1 and pred == 1:
                    st["tp"] += 1
                elif actual == 0 and pred == 0:
                    st["tn"] += 1
                elif actual == 0 and pred == 1:
                    st["fp"] += 1
                elif actual == 1 and pred == 0:
                    st["fn"] += 1

    out: list[dict[str, Any]] = []
    for m in model_names:
        st = stats[m]
        n_lab = st["labeled_runs"]
        tp, tn, fp, fn = st["tp"], st["tn"], st["fp"], st["fn"]
        acc = (tp + tn) / n_lab if n_lab > 0 else None
        prec = tp / (tp + fp) if (tp + fp) > 0 else None
        rec_score = tp / (tp + fn) if (tp + fn) > 0 else None
        f1 = (
            (2.0 * prec * rec_score) / (prec + rec_score)
            if (prec is not None and rec_score is not None and (prec + rec_score) > 0)
            else (0.0 if (prec is not None and rec_v_nz(rec_score)) else None)
        )
        out.append({
            "model_name": m,
            "display_name": st["display_name"],
            "total_runs": st["total_runs"],
            "labeled_runs": n_lab,
            "accuracy": round(acc, 4) if acc is not None else None,
            "precision": round(prec, 4) if prec is not None else None,
            "recall": round(rec_score, 4) if rec_score is not None else None,
            "f1_score": round(f1, 4) if f1 is not None else None,
            "avg_inference_ms": round(sum(st["latencies"]) / len(st["latencies"]), 2) if st["latencies"] else None,
            "avg_cpu_percent_process": round(sum(st["cpus"]) / len(st["cpus"]), 1) if st["cpus"] else None,
            "avg_rss_peak_mb": round(sum(st["rams"]) / len(st["rams"]), 1) if st["rams"] else None,
        })
    return out


def rec_v_nz(rec_score: float | None) -> bool:
    return rec_score is not None


def telemetry_to_dataframe(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    """Flatten telemetry records (one row per prompt + model run) for display/export."""
    flat: list[dict[str, Any]] = []
    for rec in records:
        actual = rec.get("actual_label")
        actual_str = "Malicious (1)" if actual == 1 else ("Benign (0)" if actual == 0 else "Unlabeled")
        feats = rec.get("features") or {}
        base = {
            "Timestamp (UTC)": rec.get("timestamp_utc"),
            "Prompt": rec.get("prompt_preview"),
            "Actual Label": actual_str,
            "Security Decision": rec.get("security_decision") or "Inspect Only",
            "Execution Outcome": rec.get("execution_outcome") or "NOT_FORWARDED",
        }
        models = rec.get("model_results") or []
        if not models:
            row = dict(base)
            row.update(feats)
            flat.append(row)
            continue
        for mr in models:
            pred = mr.get("label")
            pred_str = "Malicious (1)" if pred == 1 else ("Benign (0)" if pred == 0 else "Not available")
            row = {
                **base,
                "Classifier": mr.get("display_name") or mr.get("model_name"),
                "Prediction": pred_str,
                "Malicious Score": mr.get("confidence"),
                "Outcome Cell": mr.get("confusion_cell"),
                "Prompt Accuracy": mr.get("prompt_accuracy"),
                "Running Accuracy": mr.get("running_accuracy"),
                "Running Precision": mr.get("running_precision"),
                "Running Recall": mr.get("running_recall"),
                "Running F1": mr.get("running_f1"),
                "Test Accuracy": mr.get("benchmark_accuracy"),
                "Test Precision": mr.get("benchmark_precision"),
                "Test Recall": mr.get("benchmark_recall"),
                "Test F1": mr.get("benchmark_f1"),
                "Inference Time (ms)": mr.get("inference_time_ms"),
                "CPU Process (%)": mr.get("cpu_percent_process"),
                "Peak RAM (MB)": mr.get("rss_peak_mb"),
                **feats,
            }
            flat.append(row)
    return pd.DataFrame(flat)
