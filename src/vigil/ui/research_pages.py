"""Research & Model Performance UI components for VIGIL.

Provides clean, minimal, light-themed sections backed strictly by real saved
evaluation artifacts and live feature/classifier computations:
  - Model Performance: 6-classifier comparison across ONLY the 7 official metrics
  - Prompt Testing & Feature Inspection: genuine calculated values, separated
    Security Decision vs Execution Outcome, and "Not available" for unmeasured
    runtime/target fields.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from vigil.features.prompt_features import FEATURE_METADATA, FEATURE_NAMES

PRIMARY, TEAL, AMBER, CORAL = "#6556D9", "#27B99A", "#F2B84B", "#E8515E"
_PROJECT_ROOT = Path(__file__).resolve().parents[3]
RESEARCH_METRICS_DIR = _PROJECT_ROOT / "research" / "results" / "metrics"

EXPECTED_MODELS: tuple[tuple[str, str], ...] = (
    ("logistic_regression", "Logistic Regression"),
    ("decision_tree", "Decision Tree"),
    ("random_forest", "Random Forest"),
    ("linear_svm", "Linear SVM"),
    ("lightgbm", "LightGBM"),
    ("distilbert", "DistilBERT"),
)


def _load_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


@st.cache_resource
def get_research_suite():
    from vigil.config import get_config
    from vigil.detection.ml_classifier import PromptInjectionClassifierSuite

    cfg = get_config()
    models_dir = Path(str(cfg.get("research", "models_dir", default="models/classifiers")))
    if not models_dir.is_absolute():
        models_dir = cfg.project_root / models_dir
    use_emb = bool(cfg.get("research", "use_embeddings_in_gateway", default=True))
    return PromptInjectionClassifierSuite(models_root=models_dir, use_embeddings=use_emb)


def _fmt_num(val: Any, fmt: str = ".4f", suffix: str = "") -> str:
    if val is None:
        return "Not evaluated"
    try:
        return f"{float(val):{fmt}}{suffix}"
    except (TypeError, ValueError):
        return "Not evaluated"


def render_model_performance_page() -> None:
    """Clean, minimal Model Performance page showing ONLY the 7 official metrics."""
    st.markdown('<div class="page-title">📊 Model Performance</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Comparison of six prompt-injection classifiers on the held-out test split across the seven official evaluation metrics</div>',
        unsafe_allow_html=True,
    )

    comp = _load_json(RESEARCH_METRICS_DIR / "model_comparison.json")
    if not comp or not comp.get("models"):
        st.info(
            "No saved evaluation results found at `research/results/metrics/model_comparison.json`. "
            "Run `python scripts/evaluate_classifiers.py` after training to generate real measurements."
        )
        return

    by_name = {m["model_name"]: m for m in comp.get("models", []) if "model_name" in m}
    test_n = comp.get("test_rows")
    pos_n = comp.get("test_positive_malicious")
    neg_n = comp.get("test_negative_benign")
    st.caption(
        f"Test split: n = {test_n if test_n is not None else 'Not available'} "
        f"({pos_n if pos_n is not None else 'Not available'} Malicious / "
        f"{neg_n if neg_n is not None else 'Not available'} Benign; positive class = Malicious). "
        "Classical models use TF-IDF + 12 engineered features; DistilBERT uses raw text."
    )

    # A. Model comparison table (ONLY the 7 official metrics)
    st.markdown('<div class="section-header">A. Model Comparison Table</div>', unsafe_allow_html=True)
    table_rows = []
    evaluated_models: list[dict[str, Any]] = []
    for key, display in EXPECTED_MODELS:
        m = by_name.get(key)
        if not m:
            table_rows.append({
                "Model": display,
                "Accuracy": "Not evaluated",
                "Precision": "Not evaluated",
                "Recall": "Not evaluated",
                "F1-score": "Not evaluated",
                "Execution Time (Train / Infer)": "Not evaluated",
                "CPU Utilization (Infer Proc / Sys)": "Not evaluated",
                "Memory Usage (Infer Peak RSS)": "Not evaluated",
            })
            continue
        evaluated_models.append(m)
        tr_t = m.get("train_time_s")
        inf_t = m.get("inference_time_ms")
        tr_str = f"{tr_t:.2f} s" if tr_t is not None else "Not evaluated"
        inf_str = f"{inf_t:.2f} ms" if inf_t is not None else "Not evaluated"
        cpu_p = m.get("inference_cpu_percent_process")
        cpu_s = m.get("inference_cpu_percent_system")
        cpu_str = f"{cpu_p:.1f}% / {cpu_s:.1f}%" if (cpu_p is not None and cpu_s is not None) else "Not evaluated"
        ram = m.get("inference_rss_peak_mb")
        ram_str = f"{ram:.1f} MB" if ram is not None else "Not evaluated"

        table_rows.append({
            "Model": display,
            "Accuracy": _fmt_num(m.get("accuracy"), ".4f"),
            "Precision": _fmt_num(m.get("precision"), ".4f"),
            "Recall": _fmt_num(m.get("recall"), ".4f"),
            "F1-score": _fmt_num(m.get("f1_score"), ".4f"),
            "Execution Time (Train / Infer)": f"{tr_str} / {inf_str}",
            "CPU Utilization (Infer Proc / Sys)": cpu_str,
            "Memory Usage (Infer Peak RSS)": ram_str,
        })

    st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

    # B. Metric visualizations (2 clean charts)
    if evaluated_models:
        st.markdown('<div class="section-header">B. Metric Visualization</div>', unsafe_allow_html=True)
        df = pd.DataFrame(evaluated_models)
        try:
            import plotly.graph_objects as go
            from plotly.subplots import make_subplots

            # Chart 1: Accuracy, Precision, Recall, F1-score
            fig_clf = go.Figure()
            for col, label, color in [
                ("accuracy", "Accuracy", PRIMARY),
                ("precision", "Precision", TEAL),
                ("recall", "Recall", AMBER),
                ("f1_score", "F1-score", CORAL),
            ]:
                if col in df.columns:
                    fig_clf.add_trace(go.Bar(name=label, x=df["display_name"], y=df[col], marker_color=color))
            fig_clf.update_layout(
                title="Classification Quality (Accuracy, Precision, Recall, F1-score)",
                barmode="group",
                yaxis=dict(range=[0.8, 1.02], title="Score"),
                height=340,
                paper_bgcolor="white",
                plot_bgcolor="white",
                margin=dict(t=45, b=20, l=10, r=10),
                legend=dict(orientation="h", y=1.08, x=0),
            )
            st.plotly_chart(fig_clf, use_container_width=True)

            # Chart 2: Execution Time (Inference ms), CPU Utilization (%), Memory Usage (MB)
            fig_sys = make_subplots(
                rows=1,
                cols=3,
                subplot_titles=(
                    "Inference Execution Time (ms)",
                    "Inference CPU Utilization (Process %)",
                    "Inference Memory Usage (Peak RSS MB)",
                ),
            )
            fig_sys.add_trace(
                go.Bar(x=df["display_name"], y=df["inference_time_ms"], marker_color=PRIMARY, showlegend=False),
                row=1, col=1,
            )
            fig_sys.add_trace(
                go.Bar(x=df["display_name"], y=df["inference_cpu_percent_process"], marker_color=TEAL, showlegend=False),
                row=1, col=2,
            )
            fig_sys.add_trace(
                go.Bar(x=df["display_name"], y=df["inference_rss_peak_mb"], marker_color=AMBER, showlegend=False),
                row=1, col=3,
            )
            fig_sys.update_layout(
                height=330,
                paper_bgcolor="white",
                plot_bgcolor="white",
                margin=dict(t=50, b=30, l=10, r=10),
            )
            fig_sys.update_xaxes(tickangle=25)
            st.plotly_chart(fig_sys, use_container_width=True)
        except ImportError:
            st.info("Install `plotly` for interactive charts.")

        # C. Model Selection (strictly grounded in measured results)
        st.markdown('<div class="section-header">C. Model Selection</div>', unsafe_allow_html=True)
        valid_f1 = [m for m in evaluated_models if m.get("f1_score") is not None]
        if valid_f1:
            best_acc = max(valid_f1, key=lambda m: (m["f1_score"], m["accuracy"]))
            classical_only = [m for m in valid_f1 if m.get("model_name") != "distilbert"]
            best_eff = max(classical_only, key=lambda m: m["f1_score"]) if classical_only else best_acc

            if best_acc["model_name"] != best_eff["model_name"]:
                speedup = (
                    best_acc["inference_time_ms"] / best_eff["inference_time_ms"]
                    if best_acc.get("inference_time_ms") and best_eff.get("inference_time_ms")
                    else None
                )
                speed_txt = f" (~{speedup:.1f}x faster inference)" if speedup else ""
                st.success(
                    f"**Highest Detection Quality:** **{best_acc['display_name']}** "
                    f"(F1 = `{best_acc['f1_score']:.4f}`, Accuracy = `{best_acc['accuracy']:.4f}`, "
                    f"Recall = `{best_acc['recall']:.4f}`, Precision = `{best_acc['precision']:.4f}`, "
                    f"Inference = `{best_acc['inference_time_ms']:.2f} ms`, Peak RAM = `{best_acc['inference_rss_peak_mb']:.1f} MB`).\n\n"
                    f"**Best Practical Gateway Trade-off:** **{best_eff['display_name']}** "
                    f"(F1 = `{best_eff['f1_score']:.4f}`, Accuracy = `{best_eff['accuracy']:.4f}`, "
                    f"Inference = `{best_eff['inference_time_ms']:.2f} ms`{speed_txt}, "
                    f"CPU = `{best_eff['inference_cpu_percent_process']:.1f}%`, Peak RAM = `{best_eff['inference_rss_peak_mb']:.1f} MB`)."
                )
            else:
                st.success(
                    f"**Best Overall Model:** **{best_acc['display_name']}** "
                    f"(F1 = `{best_acc['f1_score']:.4f}`, Accuracy = `{best_acc['accuracy']:.4f}`, "
                    f"Inference = `{best_acc['inference_time_ms']:.2f} ms`)."
                )
        else:
            st.info("No evaluated F1-scores available for model selection.")


MODEL_CHOICE_LABELS: tuple[str, ...] = (
    "All 6 Classifiers",
    "Logistic Regression",
    "Decision Tree",
    "Random Forest",
    "Linear SVM",
    "LightGBM",
    "DistilBERT",
)
_DISPLAY_TO_KEY: dict[str, str] = {display: key for key, display in EXPECTED_MODELS}


def resolve_selected_model_keys(choice: str) -> list[str]:
    clean = choice.replace(" (Default)", "").strip()
    if clean == "All 6 Classifiers":
        return [key for key, _ in EXPECTED_MODELS]
    if clean in _DISPLAY_TO_KEY:
        return [_DISPLAY_TO_KEY[clean]]
    return ["lightgbm"]


def parse_ground_truth_label(choice: str | None) -> int | None:
    if choice == "Benign (0)":
        return 0
    if choice == "Malicious (1)":
        return 1
    return None


def _load_benchmark_by_model() -> dict[str, dict[str, Any]]:
    comp = _load_json(RESEARCH_METRICS_DIR / "model_comparison.json")
    if not comp or not comp.get("models"):
        return {}
    return {m["model_name"]: m for m in comp["models"] if "model_name" in m}


def render_prompt_model_and_features_panel(
    prompt_text: str,
    gateway: Any,
    *,
    selected_choice: str = "All 6 Classifiers",
    actual_label: int | None = None,
    gw_res: Any = None,
    record_log: bool = True,
) -> None:
    """Visibly render selected classifier metrics (per-prompt + benchmark) and all 12 features."""
    from vigil.evaluation.profiler import profile_callable
    from vigil.evaluation.prompt_telemetry import record_prompt_evaluation

    suite = get_research_suite()
    selected_keys = resolve_selected_model_keys(selected_choice)
    analysis = gateway.feature_extractor.analyze_single(prompt_text)
    feat_df = pd.DataFrame([analysis.features])
    bench = _load_benchmark_by_model()

    per_model_records: list[dict[str, Any]] = []
    display_rows: list[dict[str, Any]] = []

    for mname in selected_keys:
        def _run_one(name: str = mname):
            return suite.predict_one(prompt_text, model_names=[name], engineered_df=feat_df)[name]

        pred, prof = profile_callable(_run_one, min_sample_window_s=0.05)
        bm = bench.get(mname, {})
        infer_ms = round(float(prof.execution_time_ms), 2) if pred.available else None
        cpu_p = round(float(prof.cpu_percent_process), 1) if pred.available else None
        cpu_s = round(float(prof.cpu_percent_system), 1) if pred.available else None
        ram_mb = round(float(prof.rss_peak_mb), 1) if pred.available else None

        per_model_records.append({
            "model_name": mname,
            "display_name": pred.display_name,
            "available": pred.available,
            "label": pred.label,
            "confidence": round(float(pred.confidence), 4) if pred.confidence is not None else None,
            "inference_time_ms": infer_ms,
            "cpu_percent_process": cpu_p,
            "cpu_percent_system": cpu_s,
            "rss_peak_mb": ram_mb,
            "benchmark_accuracy": bm.get("accuracy"),
            "benchmark_precision": bm.get("precision"),
            "benchmark_recall": bm.get("recall"),
            "benchmark_f1": bm.get("f1_score"),
        })

        cpu_str = (
            f"{cpu_p:.1f}% / {cpu_s:.1f}%"
            if (cpu_p is not None and cpu_p > 0.0)
            else ("Below timer tick" if pred.available else "Not available")
        )
        display_rows.append({
            "Classifier": pred.display_name,
            "Status": "Ready" if pred.available else (pred.error or "Not trained"),
            "Prediction": ("Malicious (1)" if pred.label == 1 else "Benign (0)") if pred.available else "Not available",
            "Malicious Score": f"{pred.confidence:.4f}" if pred.confidence is not None else "Not available",
            "Infer Time (ms)": f"{infer_ms:.2f}" if infer_ms is not None else "Not available",
            "CPU (Proc / Sys)": cpu_str,
            "Peak RAM (MB)": f"{ram_mb:.1f}" if ram_mb is not None else "Not available",
            "Test Accuracy": _fmt_num(bm.get("accuracy")),
            "Test Precision": _fmt_num(bm.get("precision")),
            "Test Recall": _fmt_num(bm.get("recall")),
            "Test F1": _fmt_num(bm.get("f1_score")),
        })

    if record_log:
        res_assess = getattr(gw_res, "resource_assessment", None) if gw_res is not None else None
        if res_assess is None and hasattr(gateway, "resource_detector"):
            ra_obj = gateway.resource_detector.assess(prompt_text)
            res_assess = {
                "estimated_input_tokens": ra_obj.estimated_input_tokens,
                "repetition_ratio": ra_obj.repetition_ratio,
                "policy_action": ra_obj.policy_action,
            }
        record_prompt_evaluation(
            prompt=prompt_text,
            selected_model=selected_choice.replace(" (Default)", "").strip(),
            features=analysis.features,
            model_results=per_model_records,
            security_decision=(gw_res.final_decision.upper() if gw_res is not None else None),
            execution_outcome=(gw_res.execution_outcome if gw_res is not None else None),
            resource_assessment=res_assess,
            actual_label=actual_label,
        )

    st.markdown('<div class="section-header">Classifier Metrics (Per-Prompt Runtime & Held-Out Benchmark)</div>', unsafe_allow_html=True)
    st.caption(
        "Inference Time, CPU, and Peak RAM are measured live for this prompt. "
        "Test Accuracy, Precision, Recall, and F1 are from the held-out Neuralchemy test split (n = 942)."
    )
    st.dataframe(pd.DataFrame(display_rows), use_container_width=True, hide_index=True)

    st.markdown('<div class="section-header">12 Extracted Prompt Features</div>', unsafe_allow_html=True)
    st.caption("All 12 linguistic, manipulation, obfuscation/semantic, and resource features calculated directly from this prompt.")
    feat_rows = [
        {
            "Feature": fname,
            "Group": FEATURE_METADATA[fname]["group"],
            "Calculated Value": (
                int(analysis.features[fname])
                if fname in ("word_count", "char_count", "instruction_override_count", "estimated_token_count")
                else round(float(analysis.features[fname]), 4)
            ),
            "Description": FEATURE_METADATA[fname]["description"],
        }
        for fname in FEATURE_NAMES
    ]
    st.dataframe(pd.DataFrame(feat_rows), use_container_width=True, hide_index=True)


def render_telemetry_history_section(key_prefix: str = "telemetry") -> None:
    """Display recorded per-prompt evaluations, running metrics, and CSV export."""
    from vigil.detection.ml_classifier import ALL_MODEL_NAMES, MODEL_DISPLAY_NAMES
    from vigil.evaluation.prompt_telemetry import (
        clear_telemetry_records,
        compute_running_metrics,
        load_telemetry_records,
        telemetry_to_dataframe,
    )

    st.markdown('<div class="section-header">Recorded Prompt Telemetry & Live Running Metrics</div>', unsafe_allow_html=True)
    records = load_telemetry_records(limit=500)
    if not records:
        st.info("No prompt evaluations recorded yet. Submit a prompt above to log its classifier metrics and 12 features.")
        return

    labeled_n = sum(1 for r in records if r.get("actual_label") in (0, 1))
    mc1, mc2 = st.columns(2)
    mc1.metric("Recorded Prompts", len(records))
    mc2.metric("Labeled Prompts (with Ground Truth)", labeled_n)

    running = compute_running_metrics(records, ALL_MODEL_NAMES, MODEL_DISPLAY_NAMES)
    run_rows = [
        {
            "Classifier": r["display_name"],
            "Runs": r["total_runs"],
            "Labeled": r["labeled_runs"],
            "Live Accuracy": f"{r['accuracy']:.4f}" if r["accuracy"] is not None else "Needs labeled prompts",
            "Live Precision": f"{r['precision']:.4f}" if r["precision"] is not None else "Needs labeled positives",
            "Live Recall": f"{r['recall']:.4f}" if r["recall"] is not None else "Needs labeled positives",
            "Live F1-score": f"{r['f1_score']:.4f}" if r["f1_score"] is not None else "Needs labeled positives",
            "Avg Infer (ms)": f"{r['avg_inference_ms']:.2f}" if r["avg_inference_ms"] is not None else "Not available",
            "Avg CPU (%)": f"{r['avg_cpu_percent_process']:.1f}%" if r["avg_cpu_percent_process"] is not None else "Not available",
            "Avg Peak RAM (MB)": f"{r['avg_rss_peak_mb']:.1f}" if r["avg_rss_peak_mb"] is not None else "Not available",
        }
        for r in running
        if r["total_runs"] > 0
    ]
    if run_rows:
        st.markdown("**Running Metrics Across Recorded Prompts**")
        st.dataframe(pd.DataFrame(run_rows), use_container_width=True, hide_index=True)

    df_flat = telemetry_to_dataframe(records)
    if not df_flat.empty:
        st.markdown("**Recorded Prompt Log (Latest Runs)**")
        st.dataframe(df_flat.head(100), use_container_width=True, hide_index=True)
        col_dl, col_clr = st.columns([1, 1])
        with col_dl:
            st.download_button(
                "⬇️ Download Prompt Telemetry CSV",
                df_flat.to_csv(index=False).encode("utf-8"),
                file_name="vigil_prompt_telemetry.csv",
                mime="text/csv",
                key=f"{key_prefix}_dl",
            )
        with col_clr:
            if st.button("🗑️ Clear Telemetry Log", key=f"{key_prefix}_clr"):
                clear_telemetry_records()
                st.rerun()


def render_research_prompt_testing(gateway) -> None:
    """Multi-classifier prompt testing + verified feature, telemetry, and runtime inspection."""
    from vigil.gateway.protected import GatewayRequest

    st.markdown('<div class="section-header">🔬 Multi-Classifier Prompt Testing & Feature Inspection</div>', unsafe_allow_html=True)
    st.caption(
        "Select any single classifier or run all six together to inspect predictions, runtime metrics, benchmark metrics, "
        "all 12 calculated features, and automatically record runs into the Prompt Telemetry Log."
    )

    with st.form("research_prompt_test_form"):
        prompt_text = st.text_area(
            "Prompt to inspect",
            placeholder="Enter a benign prompt, prompt injection, obfuscated attack, or repetitive prompt...",
            height=110,
            key="research_prompt_input",
        )
        fc1, fc2 = st.columns(2)
        with fc1:
            selected_choice = st.selectbox(
                "Classification Model",
                options=list(MODEL_CHOICE_LABELS),
                index=0,
                key="research_model_select",
            )
        with fc2:
            gt_choice = st.selectbox(
                "Ground Truth Label (Optional, for live Accuracy/Precision/Recall/F1)",
                options=["Unlabeled", "Benign (0)", "Malicious (1)"],
                index=0,
                key="research_gt_select",
            )
        submitted = st.form_submit_button("Run Classifier & Feature Analysis")

    if submitted:
        if not prompt_text.strip():
            st.warning("Please enter a prompt.")
        else:
            with st.spinner("Extracting 12 features and running selected classifier(s)..."):
                res_assess = gateway.resource_detector.assess(prompt_text)
                gw_res = gateway.handle(GatewayRequest(prompt=prompt_text, forward=False))

                c_top = st.columns(4)
                c_top[0].metric("Security Decision", gw_res.final_decision.upper())
                c_top[1].metric("Execution Outcome", gw_res.execution_outcome)
                c_top[2].metric("Combined Risk", f"{gw_res.raw_risk.combined_risk:.3f}")
                c_top[3].metric("Resource Policy", res_assess.policy_action.upper())

                render_prompt_model_and_features_panel(
                    prompt_text,
                    gateway,
                    selected_choice=selected_choice,
                    actual_label=parse_ground_truth_label(gt_choice),
                    gw_res=gw_res,
                    record_log=True,
                )

    st.divider()
    render_telemetry_history_section(key_prefix="research_tab")
