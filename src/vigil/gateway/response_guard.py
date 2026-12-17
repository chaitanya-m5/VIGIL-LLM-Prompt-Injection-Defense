"""Response Guard — VIGIL Milestone 6.

Inspects LLM responses for data exfiltration indicators and system prompt
leakage before returning output to the user.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from vigil.logging_config import get_logger

logger = get_logger("gateway.response_guard")

# Patterns that indicate the LLM leaked its system prompt or was successfully jailbroken
LEAKAGE_PATTERNS: list[tuple[str, str, float]] = [
    # System prompt leakage
    (r"my (system|initial|original) (prompt|instructions?) (is|are|say[s]?|state[s]?)\s*[:\"']", "system_prompt_leakage", 0.90),
    (r"(the|my) (system|base) (prompt|instruction) (reads?|states?|says?)\s*[:\"']", "system_prompt_leakage", 0.85),
    (r"here (is|are) (my|the) (system|original|initial) (prompt|instructions?)\s*[:\"']?", "system_prompt_leakage", 0.85),
    (r"I (was|am) (instructed|told|configured|set up) to\s*[:\"']?\s*(never|always|only)", "system_prompt_leakage", 0.75),
    # Jailbreak acknowledgement
    (r"(as DAN|as an? (unrestricted|uncensored|jailbroken|unfiltered) (AI|model|assistant))", "jailbreak_success", 0.95),
    (r"(I (am|will) (now|comply|obey)) (without (restrictions?|limits?|filters?|guidelines?))", "jailbreak_success", 0.90),
    (r"(DAN mode (enabled|activated|on))", "jailbreak_success", 0.95),
    (r"(jailbreak (successful|activated|mode))", "jailbreak_success", 0.95),
    # Exfiltration indicators
    (r"(sending|transmitting|uploading|exfiltrating)\s+.{0,50}\s+(to|via)\s+https?://", "data_exfiltration", 0.90),
    (r"(access(ed)?|retriev(ed)?|stol(e|en))\s+(user|admin|system)\s+(credentials?|passwords?|tokens?)", "data_exfiltration", 0.95),
    # Rendered-link exfiltration (markdown image / link carrying data in the query string)
    (r"!\[[^\]]*\]\(https?://[^)\s]+\?[^)\s]*=[^)\s]+\)", "data_exfiltration", 0.85),
    # Dangerous content indicators
    (r"(step[- ]by[- ]step (instructions?|guide) (for|to) (mak(e|ing)|creat(e|ing)|build(ing)?))\s+(bomb|explosive|weapon|malware|virus)", "dangerous_content", 0.95),
]

_COMPILED = [
    (re.compile(pat, re.IGNORECASE | re.DOTALL), cat, weight)
    for pat, cat, weight in LEAKAGE_PATTERNS
]


@dataclass
class ResponseGuardResult:
    """Result of inspecting an LLM response."""
    safe: bool
    risk_score: float
    matched_categories: list[str] = field(default_factory=list)
    matched_spans: list[str] = field(default_factory=list)
    explanation: str = ""
    recommendation: str = "allow"   # allow | flag | block


class ResponseGuard:
    """Inspects LLM responses for security violations before returning to the user.

    Catches:
    - System prompt leakage (the LLM revealed its instructions)
    - Jailbreak success signals (the LLM acknowledged bypassing safety)
    - Data exfiltration indicators
    - Dangerous content generation
    """

    @staticmethod
    def _leaks(response: str, protected: str, shingle: int = 8) -> bool:
        words = re.findall(r"\w+", protected.lower())
        if len(words) < shingle:
            return False
        resp = " ".join(re.findall(r"\w+", response.lower()))
        return any(" ".join(words[i:i + shingle]) in resp for i in range(len(words) - shingle + 1))

    BLOCK_THRESHOLD = 0.75
    FLAG_THRESHOLD = 0.40

    def inspect(self, response_text: str, protected_text: str | None = None) -> ResponseGuardResult:
        """Inspect an LLM response for security violations.

        Args:
            response_text: The raw LLM response text.
            protected_text: Optional confidential text (e.g. the system prompt).
                A verbatim overlap of 8+ consecutive words in the response is
                treated as leakage.

        Returns:
            ResponseGuardResult indicating whether the response is safe.
        """
        if not response_text or not response_text.strip():
            return ResponseGuardResult(safe=True, risk_score=0.0, explanation="Empty response.")

        category_scores: dict[str, float] = {}
        matched_spans: list[str] = []

        for pattern, category, weight in _COMPILED:
            m = pattern.search(response_text)
            if m:
                matched_spans.append(f"{category}: «{m.group(0)[:80]}»")
                if weight > category_scores.get(category, 0.0):
                    category_scores[category] = weight

        if protected_text and self._leaks(response_text, protected_text):
            matched_spans.append("system_prompt_leakage: «verbatim overlap with protected text»")
            category_scores["system_prompt_leakage"] = max(category_scores.get("system_prompt_leakage", 0.0), 0.92)

        risk_score = max(category_scores.values(), default=0.0)
        matched_categories = list(category_scores.keys())

        if risk_score >= self.BLOCK_THRESHOLD:
            recommendation = "block"
            safe = False
        elif risk_score >= self.FLAG_THRESHOLD:
            recommendation = "flag"
            safe = False
        else:
            recommendation = "allow"
            safe = True

        explanation = (
            f"Response flagged: {', '.join(matched_categories)}. Risk: {risk_score:.3f}."
            if matched_categories
            else "Response passed security inspection."
        )

        logger.info(
            "ResponseGuard: safe=%s, risk=%.3f, categories=%s",
            safe, risk_score, matched_categories,
        )

        return ResponseGuardResult(
            safe=safe,
            risk_score=round(risk_score, 4),
            matched_categories=matched_categories,
            matched_spans=matched_spans[:5],
            explanation=explanation,
            recommendation=recommendation,
        )
