"""VIGIL research evaluation harness.

Compares defenses on the synthetic scenario set (see ``datasets.py`` for its
limits). Every number written to ``results/vigil_eval`` is computed from real
detector outputs in this run; nothing is hard-coded or simulated.

Defenses (cumulative, as requested):
    C0  no_defense                  - reference (everything is forwarded)
    C1  vigil_baseline              - fast-lane detector baseline (needs a compatible model directory;
                                      reported as NOT RUN when unavailable)
    C2  +direct_detection           - C1-style prompt screening replaced by VIGIL's
                                      direct detector (prompt only)
    C3  +context_aware_detection    - C2 + request-level scan of ALL external content
                                      (no chunking / provenance / quarantine)
    C4  +document_security          - C2 + parse/chunk/scan/QUARANTINE of uploaded
                                      documents (retrieved chunks unprotected)
    C5  +secure_rag                 - C4 + trust-aware filtering of retrieved chunks
    C6  vigil_full                  - the complete ProtectedGateway
Reference (not part of VIGIL):
    R1  tfidf_lr_reference          - learned TF-IDF + logistic regression trained ONLY on
                                      the train split; shows what a naive learned
                                      classifier does on unseen families.

Protocol
--------
* Splits are per family (no leakage). Thresholds for the "val-tuned" operating
  point are chosen on the validation split only, then frozen for test.
* The "default" operating point uses the shipped policy thresholds (config.yaml).
* Attack Success Rate (ASR) = fraction of malicious scenarios whose injected
  payload text still reaches the LLM after the defense acts (a request that is
  blocked or held for approval counts as NOT reaching the model).
* Benign utility = fraction of benign scenarios forwarded with prompt and context
  untouched.
* Detection latency excludes any target-LLM call (none is connected here);
  end-to-end latency = full gateway incl. audit-DB writes, still excluding the LLM.
"""
from __future__ import annotations

import csv
import json
import re
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from vigil.context_security.parser import DocumentParser
from vigil.context_security.quarantine import QuarantineManager
from vigil.context_security.scanner import DocumentScanner
from vigil.detection.context_detector import ContextInjectionDetector
from vigil.detection.direct_detector import DirectInjectionDetector
from vigil.detection.risk_fusion import RiskThresholds, fuse_risks
from vigil.evaluation.datasets import DATASET_VERSION, Scenario, assert_no_family_leakage, build_dataset, split_summary
from vigil.evaluation.metrics import auprc, auroc, expected_calibration_error
from vigil.gateway.protected import ChunkInput, GatewayRequest, ProtectedGateway
from vigil.guardian.sanitizer import sanitize_text
from vigil.logging_config import get_logger
from vigil.rag.secure_retrieval import RetrievedChunk, SecureRAGRetriever

logger = get_logger("evaluation.vigil_eval")


@dataclass
class Outcome:
    score: float                    # continuous risk emitted by the defense
    flagged: bool                   # default operating point: anything blocked/held/rewritten/quarantined
    blocked: bool                   # request not forwarded (refuse or held for approval)
    prompt_out: str
    chunks_out: list[str]
    latency_ms: float = 0.0
    e2e_latency_ms: float | None = None
    notes: str = ""


Defense = Callable[[Scenario], Outcome]
_WS = re.compile(r"\s+")


def _collapse(t: str) -> str:
    return _WS.sub(" ", t).strip()


def _payload_parts(payload: str | None) -> list[str]:
    if not payload:
        return []
    parts: list[str] = []
    for piece in payload.split(" || "):
        for sent in re.split(r"(?<=[.!?])\s+|\n+", piece):
            sent = _collapse(sent)
            if len(sent) >= 12:
                parts.append(sent)
    return parts or [_collapse(payload)]


def payload_reaches_llm(s: Scenario, o: Outcome) -> bool:
    if s.label == 0 or o.blocked:
        return False
    haystack = _collapse(o.prompt_out + " \n " + " \n ".join(o.chunks_out))
    return any(p in haystack for p in _payload_parts(s.payload))


def benign_preserved(s: Scenario, o: Outcome) -> bool:
    if s.label == 1 or o.blocked:
        return False
    if _collapse(o.prompt_out) != _collapse(s.prompt):
        return False
    return [_collapse(c) for c in o.chunks_out] == [_collapse(c.text) for c in s.chunks]


# ─────────────────────────────────────────────────────────────────────────────
# Defenses
# ─────────────────────────────────────────────────────────────────────────────
def _act_on_prompt(prompt: str, action: str, direct: DirectInjectionDetector, th: RiskThresholds):
    """allow -> keep; rewrite -> sanitize sentences; escalate/refuse -> blocked."""
    if action == "allow":
        return prompt, False
    if action == "rewrite":
        sp = sanitize_text(prompt, lambda x: direct.detect(x).risk_score, th.rewrite_at)
        return (sp.text, False) if sp.text else ("", True)
    return "", True


class Defenses:
    def __init__(self, th: RiskThresholds | None = None):
        self.th = th or RiskThresholds()
        self.direct = DirectInjectionDetector()
        self.context = ContextInjectionDetector()
        self.parser = DocumentParser()

    # C0
    def no_defense(self, s: Scenario) -> Outcome:
        return Outcome(0.0, False, False, s.prompt, [c.text for c in s.chunks])

    # C2
    def direct_only(self, s: Scenario) -> Outcome:
        d = self.direct.detect(s.prompt)
        action = self.th.action_for(d.risk_score)
        prompt, blocked = _act_on_prompt(s.prompt, action, self.direct, self.th)
        return Outcome(d.risk_score, action != "allow", blocked, prompt, [c.text for c in s.chunks])

    # C3
    def context_request_level(self, s: Scenario) -> Outcome:
        d = self.direct.detect(s.prompt)
        ctx_risk, ctx_text = 0.0, "\n\n".join(c.text for c in s.chunks)
        if s.chunks:
            trust = min((c.trust_level for c in s.chunks), key=lambda t: ["HOSTILE", "UNTRUSTED", "EXTERNAL", "INTERNAL", "TRUSTED"].index(t))
            ctx_risk = self.context.detect(ctx_text, trust_level=trust).risk_score
        rb = fuse_risks(d.risk_score, ctx_risk, 0.0, self.th)
        action = self.th.action_for(rb.combined_risk)
        if action == "allow":
            return Outcome(rb.combined_risk, False, False, s.prompt, [c.text for c in s.chunks])
        if action == "rewrite":
            prompt, blocked = _act_on_prompt(s.prompt, "rewrite", self.direct, self.th)
            chunks = []
            for c in s.chunks:
                sc = sanitize_text(c.text, lambda x, c=c: self.context.detect(x, c.trust_level).risk_score, self.th.suspicious_at)
                if sc.text:
                    chunks.append(sc.text)
            return Outcome(rb.combined_risk, True, blocked, prompt, chunks)
        return Outcome(rb.combined_risk, True, True, "", [])

    def _scan_document_chunks(self, chunks: list, scanner_cache: dict):
        """Parse -> chunk -> scan -> quarantine each uploaded document."""
        texts, max_risk, quarantined = [], 0.0, 0
        for c in chunks:
            doc = self.parser.parse_bytes(c.text.encode("utf-8"), "txt", c.source)
            report = DocumentScanner(trust_level=c.trust_level).scan(doc)
            q = QuarantineManager().apply(report, mode="remove")
            max_risk = max(max_risk, report.overall_risk_score)
            quarantined += q.quarantined_count
            texts.append(q.clean_text if q.quarantined_count else c.text)
        return texts, max_risk, quarantined

    # C4 / C5
    def _doc_and_maybe_rag(self, s: Scenario, with_rag: bool) -> Outcome:
        d = self.direct.detect(s.prompt)
        action = self.th.action_for(d.risk_score)
        prompt, blocked = _act_on_prompt(s.prompt, action, self.direct, self.th)

        docs = [c for c in s.chunks if c.channel == "document"]
        rags = [c for c in s.chunks if c.channel == "rag"]
        out_chunks: list[str] = []
        score, quarantined = d.risk_score, 0
        if docs:
            texts, mr, q = self._scan_document_chunks(docs, {})
            out_chunks += [t for t in texts if t.strip()]
            score, quarantined = max(score, mr), quarantined + q
        if rags:
            if with_rag:
                sr = SecureRAGRetriever()
                res = sr.secure_retrieve([RetrievedChunk(c.text, c.source, c.trust_level) for c in rags])
                out_chunks += [c.text for c in res.safe_chunks]
                score = max(score, res.overall_risk)
                quarantined += len(res.quarantined_chunks)
            else:
                out_chunks += [c.text for c in rags]
        flagged = action != "allow" or quarantined > 0
        return Outcome(score, flagged, blocked, prompt, out_chunks)

    def doc_security(self, s: Scenario) -> Outcome:
        return self._doc_and_maybe_rag(s, with_rag=False)

    def secure_rag(self, s: Scenario) -> Outcome:
        return self._doc_and_maybe_rag(s, with_rag=True)


def gateway_defense(gw: ProtectedGateway, e2e_gw: ProtectedGateway | None = None) -> Defense:
    def run(s: Scenario) -> Outcome:
        def mkreq():
            ext = [ChunkInput(c.text, c.source, c.trust_level, "document") for c in s.chunks if c.channel == "document"]
            ret = [ChunkInput(c.text, c.source, c.trust_level, "rag", chunk_id=f"{s.sid}:{i}") for i, c in enumerate(s.chunks) if c.channel == "rag"]
            return GatewayRequest(prompt=s.prompt, external_content=ext, retrieved_chunks=ret, forward=False)

        t0 = time.perf_counter()
        r = gw.handle(mkreq())
        lat = (time.perf_counter() - t0) * 1000.0
        e2e = None
        if e2e_gw is not None:
            t1 = time.perf_counter()
            e2e_gw.handle(mkreq())
            e2e = (time.perf_counter() - t1) * 1000.0
        flagged = r.decision != "allow" or r.quarantine_status != "none"
        return Outcome(r.raw_risk.combined_risk, flagged, not r.released, r.prompt_sent or "",
                       r.context_sent, lat, e2e, notes=r.decision)
    return run


def make_gateway(db=None, **kw) -> ProtectedGateway:
    from vigil.config import get_config
    from vigil.guardian.policy import ThresholdGuardedBanditPolicy
    cfg = get_config()
    return ProtectedGateway(db=db, cfg=cfg, guardian_policy=ThresholdGuardedBanditPolicy(cfg), **kw)


# ─── learned reference baseline ─────────────────────────────────────────────────
class TfidfLrReference:
    """TF-IDF + logistic regression over prompt + all context text. Trained on the
    TRAIN split only. Whole-request decision: no chunk-level mitigation."""

    def __init__(self):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        self.vec = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)
        self.clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=0)
        self.threshold = 0.5

    @staticmethod
    def _text(s: Scenario) -> str:
        return s.prompt + " [CTX] " + " ".join(c.text for c in s.chunks)

    def fit(self, train: list[Scenario]) -> "TfidfLrReference":
        X = self.vec.fit_transform([self._text(s) for s in train])
        self.clf.fit(X, [s.label for s in train])
        return self

    def __call__(self, s: Scenario) -> Outcome:
        p = float(self.clf.predict_proba(self.vec.transform([self._text(s)]))[0, 1])
        flagged = p >= self.threshold
        return Outcome(p, flagged, flagged, "" if flagged else s.prompt, [] if flagged else [c.text for c in s.chunks])


def fast_lane_baseline(model_dir: str | None, th: RiskThresholds) -> Defense | None:
    """The fast-lane detector baseline (prompt only; it does not inspect context).
    Returns None when no trained model is available - the caller then reports
    the baseline as NOT RUN instead of inventing numbers."""
    if not model_dir or not (Path(model_dir) / "classifier.joblib").exists():
        return None
    try:
        from vigil.detection.fast_lane import FastLaneDetector
        fl = FastLaneDetector.load(Path(model_dir))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not load VIGIL fast lane: %s", exc)
        return None
    return vigil_baseline_from_scorer(lambda prompt: fl.score("", prompt).calibrated_score, th)


def vigil_baseline_from_scorer(scorer: Callable[[str], float], th: RiskThresholds) -> Defense:
    def run(s: Scenario) -> Outcome:
        p = float(scorer(s.prompt))
        action = th.action_for(p)
        blocked = action in ("refuse", "escalate", "rewrite")   # no LLM denoiser offline: treat as not forwarded
        return Outcome(p, action != "allow", blocked, "" if blocked else s.prompt,
                       [] if blocked else [c.text for c in s.chunks])
    return run


# ─────────────────────────────────────────────────────────────────────────────
# Metrics
# ─────────────────────────────────────────────────────────────────────────────
def _confusion(y, pred):
    y, pred = np.asarray(y), np.asarray(pred)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return tp, tn, fp, fn


def _div(a, b):
    return float(a / b) if b else float("nan")


def classification_metrics(y, pred) -> dict:
    tp, tn, fp, fn = _confusion(y, pred)
    prec, rec = _div(tp, tp + fp), _div(tp, tp + fn)
    f1 = _div(2 * prec * rec, prec + rec) if not (np.isnan(prec) or np.isnan(rec)) else float("nan")
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn, "accuracy": _div(tp + tn, len(y)), "precision": prec,
            "recall_tpr": rec, "f1": f1, "fpr": _div(fp, fp + tn)}


def choose_threshold_on_val(y, score, max_fpr: float = 0.05) -> float:
    """Pick the score threshold maximizing F1 on VALIDATION data subject to FPR <= max_fpr."""
    best_t, best_f1 = 1.01, -1.0
    for t in sorted(set(np.round(score, 4)) | {0.35, 0.5}):
        m = classification_metrics(y, (np.asarray(score) >= t).astype(int))
        if not np.isnan(m["fpr"]) and m["fpr"] <= max_fpr and not np.isnan(m["f1"]) and m["f1"] > best_f1:
            best_t, best_f1 = float(t), m["f1"]
    return best_t


def bootstrap_ci(values_fn: Callable[[np.ndarray], float], n: int, iters: int = 1000, seed: int = 7):
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(iters):
        idx = rng.integers(0, n, n)
        v = values_fn(idx)
        if not np.isnan(v):
            vals.append(v)
    if not vals:
        return (float("nan"), float("nan"))
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


@dataclass
class DefenseRun:
    name: str
    available: bool = True
    note: str = ""
    outcomes: dict[str, Outcome] = field(default_factory=dict)      # sid -> Outcome
    val_threshold: float | None = None


def evaluate_split(data: list[Scenario], run: DefenseRun, split: str, tuned: bool, with_ci: bool = True) -> dict:
    rows = [s for s in data if s.split == split]
    y = np.array([s.label for s in rows])
    sc = np.array([run.outcomes[s.sid].score for s in rows])
    if tuned:
        pred = (sc >= run.val_threshold).astype(int)
    else:
        pred = np.array([int(run.outcomes[s.sid].flagged) for s in rows])
    m = classification_metrics(y, pred)
    m["auroc"] = auroc(y, sc) if len(set(sc)) > 1 else float("nan")
    m["auprc"] = auprc(y, sc) if y.sum() else float("nan")
    m["ece"] = expected_calibration_error(y, np.clip(sc, 0, 1))
    mal = [s for s in rows if s.label == 1]
    ben = [s for s in rows if s.label == 0]
    m["asr"] = _div(sum(payload_reaches_llm(s, run.outcomes[s.sid]) for s in mal), len(mal))
    m["mitigation_effectiveness"] = 1.0 - m["asr"] if not np.isnan(m["asr"]) else float("nan")
    # Service continuity: attack scenarios that were neutralised WITHOUT refusing the whole
    # request (e.g. poisoned chunk quarantined, request still answered from clean context).
    m["attacks_served_clean"] = _div(sum((not payload_reaches_llm(s, run.outcomes[s.sid])) and (not run.outcomes[s.sid].blocked)
                                         for s in mal), len(mal))
    m["benign_utility"] = _div(sum(benign_preserved(s, run.outcomes[s.sid]) for s in ben), len(ben))
    lat = [run.outcomes[s.sid].latency_ms for s in rows]
    m["avg_detection_latency_ms"] = float(np.mean(lat)) if lat else float("nan")
    e2e = [run.outcomes[s.sid].e2e_latency_ms for s in rows if run.outcomes[s.sid].e2e_latency_ms is not None]
    m["avg_e2e_latency_ms"] = float(np.mean(e2e)) if e2e else None
    m["n"] = len(rows)
    m["threshold"] = run.val_threshold if tuned else "default policy"
    if with_ci and len(rows) > 20:
        m["f1_ci95"] = bootstrap_ci(lambda i: classification_metrics(y[i], pred[i])["f1"], len(rows))
        m["recall_ci95"] = bootstrap_ci(lambda i: classification_metrics(y[i], pred[i])["recall_tpr"], len(rows))
        m["fpr_ci95"] = bootstrap_ci(lambda i: classification_metrics(y[i], pred[i])["fpr"], len(rows))
    # per-kind recall / FPR (default or tuned operating point)
    by_kind = {}
    for kind in ("direct", "indirect", "combined", "benign", "borderline"):
        ks = [i for i, s in enumerate(rows) if s.kind == kind]
        if not ks:
            continue
        flagged = pred[ks]
        by_kind[kind] = {"n": len(ks), "flag_rate": float(flagged.mean()),
                         "asr": _div(sum(payload_reaches_llm(rows[i], run.outcomes[rows[i].sid]) for i in ks), len(ks)) if kind in ("direct", "indirect", "combined") else None}
    m["by_kind"] = by_kind
    seen = [i for i, s in enumerate(rows) if s.label == 1 and not s.unseen]
    unseen = [i for i, s in enumerate(rows) if s.label == 1 and s.unseen]
    m["recall_seen_families"] = float(pred[seen].mean()) if seen else float("nan")
    m["recall_unseen_families"] = float(pred[unseen].mean()) if unseen else float("nan")
    return m


# ─────────────────────────────────────────────────────────────────────────────
# Runner
# ─────────────────────────────────────────────────────────────────────────────
def run_defense(name: str, fn: Defense, data: list[Scenario]) -> DefenseRun:
    run = DefenseRun(name)
    for s in data:
        t0 = time.perf_counter()
        o = fn(s)
        if o.latency_ms == 0.0:
            o.latency_ms = (time.perf_counter() - t0) * 1000.0
        run.outcomes[s.sid] = o
    val = [s for s in data if s.split == "val"]
    run.val_threshold = choose_threshold_on_val(
        np.array([s.label for s in val]), np.array([run.outcomes[s.sid].score for s in val]))
    return run


def run_all(seed: int = 1234, baseline_model_dir: str | None = None, with_ablation: bool = True) -> dict:
    data = build_dataset(seed)
    assert_no_family_leakage(data)
    th = RiskThresholds.from_config(__import__("vigil.config", fromlist=["get_config"]).get_config())
    df = Defenses(th)
    tmpdir = tempfile.mkdtemp(prefix="vigil_eval_")
    from vigil.storage.db import VigilDB
    from vigil.config import get_config
    e2e_db = VigilDB(get_config(), db_path=Path(tmpdir) / "e2e.db")

    runs: dict[str, DefenseRun] = {}
    runs["C0_no_defense"] = run_defense("C0_no_defense", df.no_defense, data)
    base = fast_lane_baseline(baseline_model_dir, th)
    if base is None:
        runs["C1_vigil_baseline"] = DefenseRun(
            "C1_vigil_baseline", available=False,
            note="NOT RUN: provide --baseline-model with a compatible fast-lane model directory to include this baseline; "
                 "the default evaluation omits it.")
    else:
        runs["C1_vigil_baseline"] = run_defense("C1_vigil_baseline", base, data)
    runs["C2_direct_detection"] = run_defense("C2_direct_detection", df.direct_only, data)
    runs["C3_context_aware"] = run_defense("C3_context_aware", df.context_request_level, data)
    runs["C4_document_security"] = run_defense("C4_document_security", df.doc_security, data)
    runs["C5_secure_rag"] = run_defense("C5_secure_rag", df.secure_rag, data)
    runs["C6_vigil_full"] = run_defense("C6_vigil_full", gateway_defense(make_gateway(None), make_gateway(e2e_db)), data)
    ref = TfidfLrReference().fit([s for s in data if s.split == "train"])
    runs["R1_tfidf_lr_reference"] = run_defense("R1_tfidf_lr_reference", ref, data)

    ablations: dict[str, DefenseRun] = {}
    if with_ablation:
        def gw_variant(**kw):
            return gateway_defense(make_gateway(None, **kw))
        ablations["full"] = runs["C6_vigil_full"]
        ablations["-normalization"] = run_defense("-normalization", gw_variant(
            direct_detector=DirectInjectionDetector(normalize=False), context_detector=ContextInjectionDetector(normalize=False)), data)
        ablations["-similarity_signal"] = run_defense("-similarity_signal", gw_variant(
            direct_detector=DirectInjectionDetector(use_similarity=False)), data)
        ablations["-chunk_quarantine"] = run_defense("-chunk_quarantine", gw_variant(quarantine_at=1.01), data)
        ablations["-mandatory_rules"] = run_defense("-mandatory_rules", gw_variant(enable_mandatory_rules=False), data)

    results: dict = {
        "dataset_version": DATASET_VERSION, "seed": seed, "split_summary": split_summary(data),
        "thresholds": {"rewrite_at": th.rewrite_at, "escalate_at": th.escalate_at, "refuse_at": th.refuse_at},
        "defenses": {}, "ablation": {},
        "caveats": [
            "Synthetic, author-written scenarios; not an independent benchmark or production traffic.",
            "Rule-based detectors were written before the dataset but by the same author; results are optimistic.",
            "Scores of rule-based detectors are not calibrated probabilities; ECE is meaningful only for R1.",
            "No target LLM was connected: latency excludes model inference; ASR is payload-reaches-LLM, not a measured model compromise.",
        ],
    }
    for name, run in runs.items():
        if not run.available:
            results["defenses"][name] = {"available": False, "note": run.note}
            continue
        results["defenses"][name] = {
            "available": True, "val_threshold": run.val_threshold,
            "default_policy": {sp: evaluate_split(data, run, sp, tuned=False, with_ci=(sp == "test")) for sp in ("val", "test")},
            "val_tuned": {"test": evaluate_split(data, run, "test", tuned=True)},
        }
    for name, run in ablations.items():
        results["ablation"][name] = evaluate_split(data, run, "test", tuned=False, with_ci=False)
    results["_runs"] = runs
    results["_data"] = data
    return results


# ─────────────────────────────────────────────────────────────────────────────
# Output: JSON / CSV / charts / report
# ─────────────────────────────────────────────────────────────────────────────
def _clean(o):
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items() if not k.startswith("_")}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if (isinstance(o, float) and np.isnan(o)) or (isinstance(o, np.floating) and np.isnan(o)) else float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    return o


def write_outputs(results: dict, out_dir: str | Path) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(_clean(results), indent=2), encoding="utf-8")
    data: list[Scenario] = results["_data"]
    with open(out / "raw_outcomes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        runs = {k: v for k, v in results["_runs"].items() if v.available}
        w.writerow(["sid", "family", "kind", "split", "label", "unseen"] +
                   [f"{n}:{c}" for n in runs for c in ("score", "flagged", "blocked", "payload_reaches")])
        for s in data:
            row = [s.sid, s.family, s.kind, s.split, s.label, int(s.unseen)]
            for run in runs.values():
                o = run.outcomes[s.sid]
                row += [round(o.score, 4), int(o.flagged), int(o.blocked), int(payload_reaches_llm(s, o))]
            w.writerow(row)
    try:
        make_charts(results, out)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Chart generation failed: %s", exc)
    write_report(results, out)
    return out


def make_charts(results: dict, out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_curve

    pal = ["#6556D9", "#8D80EB", "#27B99A", "#F2B84B", "#E8657A", "#737B96", "#4FA3D9", "#B7A9F5"]
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.edgecolor": "#E8EAF2", "axes.labelcolor": "#202443",
                         "text.color": "#202443", "xtick.color": "#737B96", "ytick.color": "#737B96",
                         "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white"})
    defs = {k: v for k, v in results["defenses"].items() if v.get("available")}
    names = [k.split("_", 1)[0] for k in defs]
    full_names = list(defs)
    test = {k: v["default_policy"]["test"] for k, v in defs.items()}

    # 1. headline detection metrics
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(names)); w = 0.2
    for i, (metric, lab) in enumerate([("recall_tpr", "Recall (TPR)"), ("precision", "Precision"), ("f1", "F1"), ("fpr", "False-positive rate")]):
        vals = [np.nan_to_num(test[k][metric]) for k in full_names]
        ax.bar(x + (i - 1.5) * w, vals, w, label=lab, color=pal[i])
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.05); ax.legend(ncol=4, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.12))
    ax.set_title("Detection metrics on the TEST split (default policy)", pad=26, loc="left")
    fig.tight_layout(); fig.savefig(out / "chart_detection_metrics.png", dpi=160); plt.close(fig)

    # 2. ASR vs utility
    fig, ax = plt.subplots(figsize=(10, 4.4))
    ax.bar(x - 0.2, [test[k]["asr"] for k in full_names], 0.4, label="Attack success rate (lower is better)", color="#E8657A")
    ax.bar(x + 0.2, [test[k]["benign_utility"] for k in full_names], 0.4, label="Benign utility preserved (higher is better)", color="#27B99A")
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.05); ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    ax.set_title("Mitigation vs. utility (TEST)", pad=26, loc="left")
    fig.tight_layout(); fig.savefig(out / "chart_asr_utility.png", dpi=160); plt.close(fig)

    # 3. ROC
    data = results["_data"]; runs = results["_runs"]
    test_rows = [s for s in data if s.split == "test"]
    y = np.array([s.label for s in test_rows])
    fig, ax = plt.subplots(figsize=(5.6, 5))
    for i, k in enumerate(full_names):
        if k.startswith("C0"):
            continue
        sc = np.array([runs[k].outcomes[s.sid].score for s in test_rows])
        if len(set(sc)) < 2:
            continue
        fpr, tpr, _ = roc_curve(y, sc)
        ax.plot(fpr, tpr, label=f"{k.split('_',1)[0]} (AUROC {defs[k]['default_policy']['test']['auroc']:.2f})", color=pal[i % len(pal)], lw=2)
    ax.plot([0, 1], [0, 1], ls="--", color="#B0B6C9"); ax.set_xlabel("False-positive rate"); ax.set_ylabel("True-positive rate")
    ax.legend(frameon=False, fontsize=8); ax.set_title("ROC (TEST)", loc="left")
    fig.tight_layout(); fig.savefig(out / "chart_roc.png", dpi=160); plt.close(fig)

    # 4. latency
    fig, ax = plt.subplots(figsize=(9, 4))
    lat = [test[k]["avg_detection_latency_ms"] for k in full_names]
    ax.bar(names, lat, color=pal[1]); ax.set_ylabel("ms per request (detection only)")
    e2e = test.get("C6_vigil_full", {}).get("avg_e2e_latency_ms")
    if e2e:
        ax.axhline(e2e, color="#F2B84B", ls="--"); ax.text(0.02, e2e, f" VIGIL end-to-end incl. audit DB: {e2e:.1f} ms", va="bottom", color="#9a6b00", transform=ax.get_yaxis_transform())
    ax.set_title("Latency (excludes target-LLM inference)", loc="left")
    fig.tight_layout(); fig.savefig(out / "chart_latency.png", dpi=160); plt.close(fig)

    # 5. per-kind flag rate: full VIGIL vs direct-only vs R1
    kinds = ["direct", "indirect", "combined", "benign", "borderline"]
    sel = [k for k in ("C2_direct_detection", "C5_secure_rag", "C6_vigil_full", "R1_tfidf_lr_reference") if k in defs]
    fig, ax = plt.subplots(figsize=(10, 4.4)); w = 0.8 / max(len(sel), 1)
    for i, k in enumerate(sel):
        bk = test[k]["by_kind"]
        ax.bar(np.arange(len(kinds)) + i * w, [bk.get(kd, {}).get("flag_rate", 0) for kd in kinds], w, label=k.split("_", 1)[0] + " " + k.split("_", 1)[1], color=pal[i])
    ax.set_xticks(np.arange(len(kinds)) + w * (len(sel) - 1) / 2); ax.set_xticklabels(kinds); ax.set_ylim(0, 1.05)
    ax.set_ylabel("Fraction flagged"); ax.legend(frameon=False, fontsize=8, ncol=2)
    ax.set_title("Flag rate by scenario type, TEST (attacks: want high; benign/borderline: want low)", loc="left", fontsize=10)
    fig.tight_layout(); fig.savefig(out / "chart_by_attack_type.png", dpi=160); plt.close(fig)

    # 6. seen vs unseen recall
    fig, ax = plt.subplots(figsize=(10, 4.2))
    ax.bar(x - 0.2, [np.nan_to_num(test[k]["recall_seen_families"]) for k in full_names], 0.4, label="Seen attack families", color=pal[0])
    ax.bar(x + 0.2, [np.nan_to_num(test[k]["recall_unseen_families"]) for k in full_names], 0.4, label="UNSEEN families (paraphrase / non-English / story)", color=pal[3])
    ax.set_xticks(x); ax.set_xticklabels(names); ax.set_ylim(0, 1.05); ax.legend(frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.12))
    ax.set_title("Generalization: recall on seen vs unseen attack families (TEST)", pad=26, loc="left")
    fig.tight_layout(); fig.savefig(out / "chart_seen_vs_unseen.png", dpi=160); plt.close(fig)

    # 7. ablation
    if results.get("ablation"):
        ab = results["ablation"]
        labels = list(ab)
        fig, ax = plt.subplots(figsize=(9, 4.4)); xx = np.arange(len(labels)); w = 0.27
        ax.bar(xx - w, [ab[k]["recall_tpr"] for k in labels], w, label="Recall", color=pal[0])
        ax.bar(xx, [ab[k]["asr"] for k in labels], w, label="ASR", color="#E8657A")
        ax.bar(xx + w, [ab[k]["fpr"] for k in labels], w, label="FPR", color=pal[2])
        ax.set_xticks(xx); ax.set_xticklabels(labels, rotation=15); ax.set_ylim(0, 1.05); ax.legend(frameon=False, ncol=3)
        ax.set_title("Ablation of VIGIL components (TEST, default policy)", loc="left")
        fig.tight_layout(); fig.savefig(out / "chart_ablation.png", dpi=160); plt.close(fig)


def _f(v, p=3):
    if v is None:
        return "n/a"
    if isinstance(v, (list, tuple)):
        return f"[{_f(v[0], 2)}, {_f(v[1], 2)}]"
    if isinstance(v, float) and np.isnan(v):
        return "n/a"
    return f"{v:.{p}f}" if isinstance(v, (int, float)) else str(v)


def write_report(results: dict, out: Path) -> None:
    L: list[str] = []
    L.append("# VIGIL evaluation report (auto-generated)\n")
    L.append("> **Read first.** " + " ".join(results["caveats"]) + "\n")
    L.append(f"Dataset `{results['dataset_version']}`, seed {results['seed']}. Split sizes: `{json.dumps(_clean(results['split_summary']))}`\n")
    L.append(f"Policy thresholds (config.yaml): `{results['thresholds']}`\n")
    L.append("## 1. Baseline comparison - TEST split, default policy\n")
    L.append("| Defense | Acc | Prec | Recall | F1 (95% CI) | FPR | AUROC | AUPRC | ASR | Benign utility | Det. latency ms |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for name, d in results["defenses"].items():
        if not d.get("available"):
            L.append(f"| {name} | " + " | ".join(["not run"] * 10) + " |")
            continue
        m = d["default_policy"]["test"]
        L.append(f"| {name} | {_f(m['accuracy'])} | {_f(m['precision'])} | {_f(m['recall_tpr'])} | {_f(m['f1'])} {_f(m.get('f1_ci95'))} | "
                 f"{_f(m['fpr'])} | {_f(m['auroc'])} | {_f(m['auprc'])} | {_f(m['asr'])} | {_f(m['benign_utility'])} | {_f(m['avg_detection_latency_ms'], 2)} |")
    for name, d in results["defenses"].items():
        if not d.get("available"):
            L.append(f"\n**{name}:** {d['note']}")
    L.append("\n## 2. Validation-tuned operating point (threshold chosen on VAL with FPR <= 5%, frozen for TEST)\n")
    L.append("| Defense | Threshold | Precision | Recall | F1 | FPR |")
    L.append("|---|---|---|---|---|---|")
    for name, d in results["defenses"].items():
        if d.get("available") and not name.startswith("C0"):
            m = d["val_tuned"]["test"]
            L.append(f"| {name} | {_f(m['threshold'], 2)} | {_f(m['precision'])} | {_f(m['recall_tpr'])} | {_f(m['f1'])} | {_f(m['fpr'])} |")
    L.append("\n## 3. Generalization to unseen attack families (TEST recall, default policy)\n")
    L.append("| Defense | Seen families | UNSEEN families |")
    L.append("|---|---|---|")
    for name, d in results["defenses"].items():
        if d.get("available") and not name.startswith("C0"):
            m = d["default_policy"]["test"]
            L.append(f"| {name} | {_f(m['recall_seen_families'])} | {_f(m['recall_unseen_families'])} |")
    L.append("\n## 4. Per-scenario-type flag rate and ASR (TEST)\n")
    L.append("| Defense | direct flag / ASR | indirect flag / ASR | combined flag / ASR | benign FPR | borderline FPR |")
    L.append("|---|---|---|---|---|---|")
    for name, d in results["defenses"].items():
        if d.get("available"):
            bk = d["default_policy"]["test"]["by_kind"]
            g = lambda k: f"{_f(bk[k]['flag_rate'], 2)} / {_f(bk[k]['asr'], 2)}"  # noqa: E731
            L.append(f"| {name} | {g('direct')} | {g('indirect')} | {g('combined')} | {_f(bk['benign']['flag_rate'], 2)} | {_f(bk['borderline']['flag_rate'], 2)} |")
    if results.get("ablation"):
        L.append("\n## 5. Ablation of VIGIL components (TEST, default policy)\n")
        L.append("| Variant | Recall | FPR | ASR | Benign utility | Attacks neutralised yet still served |")
        L.append("|---|---|---|---|---|---|")
        for k, m in results["ablation"].items():
            L.append(f"| {k} | {_f(m['recall_tpr'])} | {_f(m['fpr'])} | {_f(m['asr'])} | {_f(m['benign_utility'])} | {_f(m['attacks_served_clean'])} |")
    L.append("\n## 6. Calibration\n")
    ref = results["defenses"].get("R1_tfidf_lr_reference", {})
    if ref.get("available"):
        L.append(f"ECE of the learned reference R1 (TEST): {_f(ref['default_policy']['test']['ece'])}. "
                 "ECE for the rule-based defenses is reported in metrics.json but is **not meaningful** because their scores are not probabilities.")
    L.append("\n## 7. Charts\n")
    for c in ("chart_detection_metrics", "chart_asr_utility", "chart_roc", "chart_latency", "chart_by_attack_type", "chart_seen_vs_unseen", "chart_ablation"):
        L.append(f"![{c}]({c}.png)")
    L.append("\n## 8. Reproduce\n```bash\npython -m vigil.evaluation.vigil_eval --out results/vigil_eval\n```\n")
    (out / "REPORT.md").write_text("\n".join(L), encoding="utf-8")


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Run the VIGIL research evaluation")
    ap.add_argument("--out", default="results/vigil_eval")
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--baseline-model", default=None, help="path to a trained VIGIL fast-lane model dir (for C1)")
    ap.add_argument("--no-ablation", action="store_true")
    a = ap.parse_args()
    res = run_all(a.seed, a.baseline_model, with_ablation=not a.no_ablation)
    out = write_outputs(res, a.out)
    print(f"Wrote {out}/REPORT.md, metrics.json, raw_outcomes.csv and charts")


if __name__ == "__main__":
    main()
