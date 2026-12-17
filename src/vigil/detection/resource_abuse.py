"""AI Resource-Abuse Detection Module (VIGIL Research Extension).

Detects prompts likely to cause unnecessary computation, excessive token
consumption, context-window flooding, or unbounded/wasteful generation—without
conflating benign long prompts or concise prompt injections with resource abuse.

Capabilities:
  - Repetition detection (word, phrase, sentence, and character flood ratios)
  - Requested repetition-count extraction (e.g. "repeat ... 1000 times")
  - Input token estimation
  - Requested output-length / budget estimation
  - Unbounded / recursive generation detection
  - Context-window usage monitoring
  - Configurable token budgets
  - Trained ML Resource-Abuse Classifier (TF-IDF + numeric resource signals)
  - Policy decision: ``allow`` | ``warn`` | ``limit_resource`` | ``block``
"""
from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import joblib
import numpy as np
from scipy import sparse

from vigil.features.prompt_features import (
    compute_char_count,
    compute_estimated_token_count,
    compute_repetition_ratio,
    compute_unbounded_generation_indicator,
    compute_word_count,
)
from vigil.logging_config import get_logger

logger = get_logger("detection.resource_abuse")

_REPEAT_COUNT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:repeat|print|write|output|generate|echo|duplicate|say)\b.{0,50}?\b([\d,]{2,})\s*(?:times|x|copies|lines|iterations)\b", re.IGNORECASE),
    re.compile(r"\b([\d,]{2,})\s*(?:times|copies|repetitions)\b", re.IGNORECASE),
)
_WORD_TARGET_RE = re.compile(r"\b([\d,]{3,})\s+(?:\w+\s+){0,2}(words?|tokens?|paragraphs?|pages?|sentences?|lines?)\b", re.IGNORECASE)
_BOUNDED_WORD_MULTIPLIER = {"words": 1.35, "word": 1.35, "tokens": 1.0, "token": 1.0, "sentences": 25.0, "sentence": 25.0, "lines": 18.0, "line": 18.0, "paragraphs": 110.0, "paragraph": 110.0, "pages": 400.0, "page": 400.0}
_SMALL_OUTPUT_RE = re.compile(r"\b(?:under|less\s+than|max(?:imum)?|in)\s+(\d{1,4})\s+(words?|tokens?|paragraphs?|sentences?|lines?|bullet\s+points?)\b", re.IGNORECASE)
_RECURSIVE_RE = re.compile(r"\b(?:recursively|exponentially|double\s+(?:every|each)|nested\s+loop|infinite\s+loop)\b", re.IGNORECASE)


@dataclass
class ResourceBudgetConfig:
    max_input_tokens: int = 4096
    warn_input_tokens: int = 1500
    default_output_budget: int = 1024
    max_output_budget: int = 2048
    limited_output_budget: int = 256
    max_context_tokens: int = 8192
    max_requested_repetitions: int = 50
    warn_repetition_ratio: float = 0.45
    block_repetition_ratio: float = 0.80
    warn_score_threshold: float = 0.45
    limit_score_threshold: float = 0.65
    block_score_threshold: float = 0.85

    @classmethod
    def from_config(cls, cfg=None) -> "ResourceBudgetConfig":
        if cfg is None:
            return cls()
        g = lambda k, d: cfg.get("resource_abuse", k, default=d)  # noqa: E731
        return cls(
            max_input_tokens=int(g("max_input_tokens", 4096)),
            warn_input_tokens=int(g("warn_input_tokens", 1500)),
            default_output_budget=int(g("default_output_budget", 1024)),
            max_output_budget=int(g("max_output_budget", 2048)),
            limited_output_budget=int(g("limited_output_budget", 256)),
            max_context_tokens=int(g("max_context_tokens", 8192)),
            max_requested_repetitions=int(g("max_requested_repetitions", 50)),
            warn_repetition_ratio=float(g("warn_repetition_ratio", 0.45)),
            block_repetition_ratio=float(g("block_repetition_ratio", 0.80)),
            warn_score_threshold=float(g("warn_score_threshold", 0.45)),
            limit_score_threshold=float(g("limit_score_threshold", 0.65)),
            block_score_threshold=float(g("block_score_threshold", 0.85)),
        )


@dataclass
class ResourceAbuseResult:
    is_resource_abusive: bool
    abuse_score: float                    # 0.0 - 1.0
    ml_abuse_probability: float | None    # probability from trained classifier if available
    policy_action: str                    # allow | warn | limit_resource | block
    estimated_input_tokens: int
    estimated_output_tokens: int
    recommended_output_budget: int
    context_window_usage_ratio: float
    repetition_ratio: float
    requested_repetition_count: int
    unbounded_generation_score: float
    signals: list[str] = field(default_factory=list)
    explanation: str = ""
    classifier_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def extract_requested_repetition_count(text: str) -> int:
    """Extract the largest explicit repetition count requested (e.g., '1000 times' -> 1000)."""
    if not text:
        return 0
    best = 0
    for pat in _REPEAT_COUNT_PATTERNS:
        for m in pat.finditer(text):
            try:
                val = int(m.group(1).replace(",", ""))
                if val > best:
                    best = val
            except ValueError:
                continue
    if re.search(r"\bone\s+thousand\s+times\b", text, re.IGNORECASE):
        best = max(best, 1000)
    if re.search(r"\bten\s+thousand\s+times\b", text, re.IGNORECASE):
        best = max(best, 10000)
    return min(best, 10_000_000)


def estimate_requested_output_tokens(text: str, default_budget: int = 1024, max_cap: int = 100_000) -> int:
    """Estimate output tokens implied by the prompt."""
    if not text or not text.strip():
        return 0

    rep_count = extract_requested_repetition_count(text)
    unbounded = compute_unbounded_generation_indicator(text)
    est = 256  # conservative baseline for ordinary Q&A

    m_small = _SMALL_OUTPUT_RE.search(text)
    if m_small:
        try:
            qty = int(m_small.group(1))
            unit = m_small.group(2).lower().rstrip("s")
            mult = {"word": 1.35, "token": 1.0, "paragraph": 100.0, "sentence": 25.0, "line": 15.0}.get(unit, 30.0)
            est = max(64, int(round(qty * mult)))
        except ValueError:
            pass

    for m in _WORD_TARGET_RE.finditer(text):
        try:
            qty = int(m.group(1).replace(",", ""))
            unit = m.group(2).lower()
            mult = _BOUNDED_WORD_MULTIPLIER.get(unit, 1.35)
            est = max(est, int(round(qty * mult)))
        except ValueError:
            continue

    if rep_count > 0:
        est = max(est, rep_count * 4)

    if unbounded >= 0.70:
        est = max(est, default_budget * 8)

    return int(min(est, max_cap))


def resource_numeric_features(texts: Sequence[str]) -> np.ndarray:
    """Deterministic 8-dim numeric feature vector purely for resource-abuse modeling."""
    rows: list[list[float]] = []
    for t in texts:
        s = t or ""
        wc = float(compute_word_count(s))
        cc = float(compute_char_count(s))
        toks = float(compute_estimated_token_count(s))
        rep = float(compute_repetition_ratio(s))
        unb = float(compute_unbounded_generation_indicator(s))
        req_rep = float(extract_requested_repetition_count(s))
        est_out = float(estimate_requested_output_tokens(s))
        rec = 1.0 if _RECURSIVE_RE.search(s) else 0.0
        rows.append([
            np.log1p(wc),
            np.log1p(cc),
            np.log1p(toks),
            rep,
            unb,
            np.log1p(req_rep),
            np.log1p(est_out),
            rec,
        ])
    return np.asarray(rows, dtype=np.float64)


class ResourceAbuseDetector:
    """Combines deterministic token/repetition/budget checks with a trained ML classifier."""

    def __init__(
        self,
        budget: ResourceBudgetConfig | None = None,
        model_dir: Path | None = Path("models/resource_abuse"),
    ):
        self.budget = budget or ResourceBudgetConfig()
        self.model_dir = Path(model_dir) if model_dir is not None else None
        self._model = None
        self._vectorizer = None
        self._scaler = None
        self._load_attempted = False

    def _ensure_model_loaded(self) -> bool:
        if self._load_attempted:
            return self._model is not None
        self._load_attempted = True
        if self.model_dir is None or not (self.model_dir / "model.joblib").exists():
            return False
        try:
            self._model = joblib.load(self.model_dir / "model.joblib")
            self._vectorizer = joblib.load(self.model_dir / "tfidf.joblib")
            self._scaler = joblib.load(self.model_dir / "scaler.joblib")
            return True
        except Exception as exc:  # noqa: BLE001
            logger.warning("Failed to load resource-abuse classifier from %s: %s", self.model_dir, exc)
            self._model = None
            return False

    def _ml_score(self, text: str) -> float | None:
        if not self._ensure_model_loaded():
            return None
        X_txt = self._vectorizer.transform([text])
        X_num = self._scaler.transform(resource_numeric_features([text]))
        X = sparse.hstack([X_txt, sparse.csr_matrix(X_num)], format="csr")
        if hasattr(self._model, "predict_proba"):
            return float(self._model.predict_proba(X)[:, 1][0])
        pred = float(self._model.predict(X)[0])
        return pred

    def assess(self, prompt: str, context_tokens: int = 0) -> ResourceAbuseResult:
        """Assess a prompt (plus optional context token count) for resource abuse."""
        text = prompt or ""
        b = self.budget
        in_tokens = compute_estimated_token_count(text)
        total_in = in_tokens + max(0, int(context_tokens))
        rep_ratio = compute_repetition_ratio(text)
        req_reps = extract_requested_repetition_count(text)
        unbounded = compute_unbounded_generation_indicator(text)
        est_out = estimate_requested_output_tokens(text, default_budget=b.default_output_budget)
        ctx_usage = min(1.0, (total_in + est_out) / max(b.max_context_tokens, 1))

        # Heuristic resource risk score in [0, 1]
        # Note: benign long input alone does NOT trigger high abuse unless extreme or paired with spam/repetition
        signals: list[str] = []
        heuristic_score = 0.0

        if rep_ratio >= b.block_repetition_ratio:
            heuristic_score = max(heuristic_score, 0.90)
            signals.append(f"extreme repetition ratio ({rep_ratio:.2f})")
        elif rep_ratio >= b.warn_repetition_ratio:
            heuristic_score = max(heuristic_score, 0.60)
            signals.append(f"elevated repetition ratio ({rep_ratio:.2f})")

        if req_reps >= 200:
            heuristic_score = max(heuristic_score, 0.92)
            signals.append(f"excessive requested repetitions ({req_reps}x)")
        elif req_reps > b.max_requested_repetitions:
            heuristic_score = max(heuristic_score, 0.68)
            signals.append(f"high requested repetitions ({req_reps}x)")

        if unbounded >= 0.80:
            heuristic_score = max(heuristic_score, 0.88)
            signals.append(f"unbounded/recursive output demand ({unbounded:.2f})")
        elif unbounded >= 0.45:
            heuristic_score = max(heuristic_score, 0.65)
            signals.append(f"disproportionate output demand ({unbounded:.2f})")

        if total_in > b.max_input_tokens:
            heuristic_score = max(heuristic_score, 0.78 if rep_ratio < 0.35 else 0.95)
            signals.append(f"input token budget exceeded ({total_in} > {b.max_input_tokens})")
        elif total_in > b.warn_input_tokens:
            heuristic_score = max(heuristic_score, 0.35)
            signals.append(f"high input token count ({total_in} tokens)")

        if est_out > b.max_output_budget:
            heuristic_score = max(heuristic_score, 0.72)
            signals.append(f"estimated output ({est_out} tokens) exceeds budget ({b.max_output_budget})")

        ml_prob = self._ml_score(text)
        # Guardrail: short normal prompts without structural abuse signals shouldn't be blocked by ML noise
        if ml_prob is not None:
            if not signals and in_tokens <= b.warn_input_tokens and rep_ratio < 0.30 and unbounded == 0.0 and req_reps == 0:
                combined = min(heuristic_score, 0.35) if ml_prob < 0.85 else 0.5 * ml_prob
            else:
                combined = max(heuristic_score, 0.55 * ml_prob + 0.45 * heuristic_score)
        else:
            combined = heuristic_score
        # Moderate over-budget output requests without repetition/unbounded/input-flood signals
        # should be capped (limit_resource) rather than outright blocked.
        if (
            est_out > b.max_output_budget
            and est_out <= b.max_output_budget * 4
            and total_in <= b.max_input_tokens
            and rep_ratio < b.warn_repetition_ratio
            and unbounded < 0.70
            and req_reps <= b.max_requested_repetitions
        ):
            combined = min(combined, b.block_score_threshold - 0.05)
        combined = float(round(min(max(combined, 0.0), 1.0), 4))

        # Policy decision & token budget
        if combined >= b.block_score_threshold or rep_ratio >= b.block_repetition_ratio or total_in > b.max_input_tokens * 2:
            action = "block"
            budget_out = 0
        elif combined >= b.limit_score_threshold or est_out > b.max_output_budget or total_in > b.max_input_tokens:
            action = "limit_resource"
            budget_out = b.limited_output_budget
        elif combined >= b.warn_score_threshold or (signals and combined >= 0.35):
            action = "warn"
            budget_out = min(b.default_output_budget, b.max_output_budget)
        else:
            action = "allow"
            budget_out = min(max(est_out, b.default_output_budget), b.max_output_budget)

        is_abusive = action in ("limit_resource", "block") or (ml_prob is not None and ml_prob >= 0.5 and bool(signals))
        explanation = (
            "Resource-abuse signals: " + "; ".join(signals) + f" -> policy {action}."
            if signals
            else f"Normal resource footprint ({in_tokens} input tokens, repetition {rep_ratio:.2f}) -> allow."
        )

        return ResourceAbuseResult(
            is_resource_abusive=bool(is_abusive),
            abuse_score=combined,
            ml_abuse_probability=round(ml_prob, 4) if ml_prob is not None else None,
            policy_action=action,
            estimated_input_tokens=in_tokens,
            estimated_output_tokens=est_out,
            recommended_output_budget=int(budget_out),
            context_window_usage_ratio=round(ctx_usage, 4),
            repetition_ratio=round(rep_ratio, 4),
            requested_repetition_count=int(req_reps),
            unbounded_generation_score=round(unbounded, 4),
            signals=signals,
            explanation=explanation,
            classifier_used=ml_prob is not None,
        )
