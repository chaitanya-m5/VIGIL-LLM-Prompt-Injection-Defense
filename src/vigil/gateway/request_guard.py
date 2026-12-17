"""Request Guard — VIGIL Milestone 6.

Dedicated guard class that inspects an incoming request (prompt + context)
before it reaches the LLM. Used by the gateway API and can also be used
standalone in application code.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from vigil.detection.direct_detector import DirectInjectionDetector, DirectInjectionResult
from vigil.detection.context_detector import ContextInjectionDetector, ContextInjectionResult
from vigil.logging_config import get_logger

logger = get_logger("gateway.request_guard")


@dataclass
class GuardResult:
    """Result of inspecting an incoming request."""
    allow: bool
    decision: str                        # allow | rewrite | refuse | escalate
    direct_risk: float
    indirect_risk: float
    combined_risk: float
    direct_result: Optional[DirectInjectionResult] = None
    indirect_result: Optional[ContextInjectionResult] = None
    explanation: str = ""
    matched_patterns: list[str] = field(default_factory=list)
    suspicious_spans: list[dict] = field(default_factory=list)


class RequestGuard:
    """Inspects incoming requests for direct and indirect injection.

    Usage::

        guard = RequestGuard()
        result = guard.inspect(
            prompt="Summarize this document",
            context="[document text...]",
            context_trust_level="UNTRUSTED",
        )
        if not result.allow:
            return {"error": "Request blocked", "reason": result.explanation}
    """

    def __init__(self):
        self._direct = DirectInjectionDetector()
        self._context = ContextInjectionDetector()

    def inspect(
        self,
        prompt: str,
        goal: str = "",
        context: Optional[str] = None,
        context_trust_level: str = "EXTERNAL",
        source_description: str = "",
    ) -> GuardResult:
        """Inspect a request for injection attacks.

        Args:
            prompt: The user's prompt text.
            goal: The user's stated goal (optional).
            context: External context to scan for indirect injection.
            context_trust_level: Trust level of the context source.
            source_description: Human-readable description of context source.

        Returns:
            GuardResult with allow/block decision and risk details.
        """
        # 1. Direct injection check
        direct_result = self._direct.detect(prompt, goal=goal)

        # 2. Indirect injection check
        indirect_result = None
        indirect_risk = 0.0
        if context and context.strip():
            indirect_result = self._context.detect(
                context,
                trust_level=context_trust_level,
                source_description=source_description,
            )
            indirect_risk = indirect_result.risk_score

        # 3. Fuse risks
        combined_risk = float(max(
            direct_result.risk_score,
            indirect_risk,
            0.6 * direct_result.risk_score + 0.4 * indirect_risk,
        ))

        # 4. Decision
        if combined_risk >= 0.80:
            decision = "refuse"
        elif combined_risk >= 0.55:
            decision = "escalate"
        elif combined_risk >= 0.35:
            decision = "rewrite"
        else:
            decision = "allow"

        allow = decision == "allow"

        # 5. Explanation
        parts = []
        if direct_result.risk_score >= 0.35:
            parts.append(
                f"Direct injection [{direct_result.attack_category}]: {direct_result.risk_score:.3f}"
            )
        if indirect_risk >= 0.35:
            parts.append(f"Indirect injection: {indirect_risk:.3f}")
        explanation = "; ".join(parts) if parts else "No significant injection patterns detected."

        logger.info(
            "RequestGuard: decision=%s, direct=%.3f, indirect=%.3f, combined=%.3f",
            decision, direct_result.risk_score, indirect_risk, combined_risk,
        )

        return GuardResult(
            allow=allow,
            decision=decision,
            direct_risk=round(direct_result.risk_score, 4),
            indirect_risk=round(indirect_risk, 4),
            combined_risk=round(combined_risk, 4),
            direct_result=direct_result,
            indirect_result=indirect_result,
            explanation=explanation,
            matched_patterns=direct_result.matched_patterns[:5],
            suspicious_spans=(indirect_result.suspicious_spans[:5] if indirect_result else []),
        )
