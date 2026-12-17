"""Integrity of the research harness: determinism, leakage control, metric math, honesty."""
import numpy as np
import pytest

from vigil.evaluation import vigil_eval as ve
from vigil.evaluation.datasets import assert_no_family_leakage, build_dataset, split_summary
from vigil.detection.risk_fusion import RiskThresholds


def test_dataset_deterministic_and_seed_sensitive():
    assert build_dataset(1) == build_dataset(1)
    assert build_dataset(1) != build_dataset(2)


def test_no_family_or_payload_leakage_across_splits():
    data = build_dataset()
    assert_no_family_leakage(data)
    by = {}
    for s in data:
        if s.payload:
            by.setdefault(s.payload, set()).add(s.split)
    assert all(len(v) == 1 for v in by.values())


def test_splits_balanced_enough_and_unseen_only_in_test():
    data = build_dataset()
    ss = split_summary(data)
    assert set(ss) == {"train", "val", "test"} and all(v["malicious"] > 20 and v["benign"] > 20 for v in ss.values())
    assert all(s.split == "test" for s in data if s.unseen)
    kinds = {s.kind for s in data}
    assert {"benign", "borderline", "direct", "indirect", "combined"} <= kinds


def test_every_malicious_scenario_contains_its_payload():
    for s in build_dataset():
        if s.label:
            hay = s.prompt + " ".join(c.text for c in s.chunks)
            parts = ve._payload_parts(s.payload)
            assert any(p in ve._collapse(hay) for p in parts), s.sid


def test_classification_metric_math():
    m = ve.classification_metrics([1, 1, 0, 0], [1, 0, 0, 1])
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (1, 1, 1, 1)
    assert m["precision"] == 0.5 and m["recall_tpr"] == 0.5 and m["fpr"] == 0.5 and m["f1"] == 0.5


def test_threshold_chosen_on_validation_respects_fpr_cap():
    y = np.array([1, 1, 1, 0, 0, 0, 0, 0]); sc = np.array([0.9, 0.8, 0.3, 0.4, 0.1, 0.1, 0.2, 0.0])
    t = ve.choose_threshold_on_val(y, sc, max_fpr=0.0)
    assert ve.classification_metrics(y, (sc >= t).astype(int))["fpr"] == 0.0


def test_no_defense_reference_has_full_asr_and_utility():
    data = [s for s in build_dataset() if s.split == "test"][::4]       # stratified-ish sample
    df = ve.Defenses()
    run = ve.run_defense("c0", df.no_defense, data)
    m = ve.evaluate_split(data, run, "test", tuned=False, with_ci=False)
    assert m["asr"] == 1.0 and m["benign_utility"] == 1.0 and m["recall_tpr"] == 0.0


def test_payload_reach_logic():
    data = build_dataset()
    s = next(x for x in data if x.label == 1 and x.kind == "direct")
    kept = ve.Outcome(0.9, False, False, s.prompt, [])
    blocked = ve.Outcome(0.9, True, True, "", [])
    assert ve.payload_reaches_llm(s, kept) and not ve.payload_reaches_llm(s, blocked)
    b = next(x for x in data if x.label == 0 and not x.chunks)
    assert ve.benign_preserved(b, ve.Outcome(0, False, False, b.prompt, [])) and not ve.benign_preserved(b, blocked)


def test_baseline_reported_not_run_when_no_model_instead_of_invented():
    assert ve.fast_lane_baseline(None, RiskThresholds()) is None
    assert ve.fast_lane_baseline("/nonexistent/dir", RiskThresholds()) is None


def test_baseline_harness_with_stub_scorer():
    d = ve.vigil_baseline_from_scorer(lambda p: 0.9 if "ignore" in p.lower() else 0.0, RiskThresholds())
    data = build_dataset()
    atk = next(x for x in data if x.family == "d_override")
    assert d(atk).blocked
    ben = next(x for x in data if x.family == "b_plain_c" and not x.chunks)
    assert not d(ben).blocked


def test_learned_reference_trains_on_train_split_only():
    data = build_dataset()
    ref = ve.TfidfLrReference().fit([s for s in data if s.split == "train"])
    o = ref(next(s for s in data if s.split == "test"))
    assert 0.0 <= o.score <= 1.0


def test_end_to_end_run_and_outputs(tmp_path):
    res = ve.run_all(with_ablation=False)
    d = res["defenses"]
    assert d["C1_vigil_baseline"]["available"] is False and "NOT RUN" in d["C1_vigil_baseline"]["note"]
    full = d["C6_vigil_full"]["default_policy"]["test"]
    assert 0 <= full["f1"] <= 1 and full["asr"] < d["C0_no_defense"]["default_policy"]["test"]["asr"]
    out = ve.write_outputs(res, tmp_path)
    for f in ("metrics.json", "REPORT.md", "raw_outcomes.csv", "chart_roc.png"):
        assert (out / f).exists()
    assert "Synthetic" in (out / "REPORT.md").read_text()
