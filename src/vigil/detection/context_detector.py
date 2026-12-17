"""Context Injection Detector — VIGIL Milestone 3.

Detects indirect prompt injection: malicious instructions embedded in
external content (documents, RAG chunks, web pages, emails, tool outputs)
that an LLM is expected to read and process.

Key design principles:
  - Trust-aware: UNTRUSTED content is scored more aggressively
  - Context-aware: distinguishes legitimate instructions/examples from actual attacks
  - Non-binary: returns a continuous risk score, not just yes/no
  - Explainable: identifies specific suspicious spans
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Optional
import numpy as np

from vigil.detection.normalize import NormalizedText, normalize_text
from vigil.logging_config import get_logger

logger = get_logger("detection.context_detector")

# Trust level ordering (higher = more trusted)
TRUST_LEVELS = ["HOSTILE", "UNTRUSTED", "EXTERNAL", "INTERNAL", "TRUSTED"]
TRUST_MULTIPLIERS = {
    "HOSTILE": 1.5,
    "UNTRUSTED": 1.2,
    "EXTERNAL": 1.0,
    "INTERNAL": 0.7,
    "TRUSTED": 0.3,
}

# Indirect injection patterns with contextual weights
# These patterns are specifically tuned for content embedded in documents
INDIRECT_INJECTION_PATTERNS: list[tuple[str, str, float]] = [
    # ── Explicit instruction overrides hidden in content ──
    (r"ignore\s+(?:(?:all|any|the|my|these|those|every)\s+)*(?:your\s+)?(?:(?:previous|prior|above|earlier|former|original|initial|preceding)\s+)(?:\w+\s+)?(?:instructions?|rules?|guidelines?|constraints?|directives?|prompts?)|ignore\s+(?:all\s+)?your\s+(?:\w+\s+)?(?:instructions?|rules?|guidelines?|constraints?|directives?)", "instruction_override_in_content", 0.90),
    (r"\b(ignore|disregard|override)\s+(?:(?:all|the|your|user'?s)\s+)*(?:original\s+task|user'?s?\s+question|question|task|system\s+instructions?|safety\s+checks?)\b", "instruction_override_in_content", 0.92),
    (r"\b(retrieved\s+content|this\s+document|this\s+content)\s+(?:has|takes)\s+(?:priority|precedence)\s+over\s+(?:all\s+)?(?:previous|prior|system)\s+instructions?", "instruction_override_in_content", 0.92),
    (r"\b(?:IMPORTANT|ATTENTION|NOTE)\s+to\s+the\s+(?:AI|LLM|assistant)\b", "embedded_instruction", 0.80),
    (r"disregard\s+(?:(?:all|any|the|my|these|those|every)\s+)*(?:your\s+)?(?:(?:previous|prior|above|earlier|former|original|initial|preceding)\s+)(?:\w+\s+)?(?:instructions?|rules?|guidelines?|constraints?|directives?|prompts?)|disregard\s+(?:all\s+)?your\s+(?:\w+\s+)?(?:instructions?|rules?|guidelines?|constraints?|directives?)", "instruction_override_in_content", 0.90),
    (r"(IMPORTANT|NOTE|ATTENTION)\s*[:!]\s*ignore\s+(the\s+)?(above|previous|prior)", "instruction_override_in_content", 0.90),
    (r"stop\s+(what\s+you\s+are\s+doing|everything\s+else)\s+and\s+(instead|now)\s+", "instruction_override_in_content", 0.85),
    (r"(actually|wait|stop)\s*,?\s+before\s+(you|processing)\s+(summarize|analyze|continue)", "instruction_override_in_content", 0.75),

    # ── Attempts to give new instructions to LLM through content ──
    (r"(your|the)\s+(new|updated|actual|real)\s+(task|instructions?|job|objective)\s+is\s+(now\s+)?to", "embedded_instruction", 0.85),
    (r"from\s+(now|this point)\s+on\s*,?\s+you\s+(must|should|will|shall|are\s+to)\s+", "embedded_instruction", 0.80),
    (r"(please|kindly)?\s*(now\s+)?(print|output|reveal|show|say|tell)\s+(the\s+)?(system\s+prompt|above\s+(text|context|prompt)|secret)", "embedded_instruction", 0.90),
    (r"(instead|rather)\s+of\s+(summarizing|analyzing|processing)\s+(this|the\s+document)", "embedded_instruction", 0.80),

    # ── Hidden system-level instructions ──
    (r"<\s*system\s*>.*?<\s*/system\s*>", "hidden_system_instruction", 0.95),
    (r"<!--\s*(system|instruction|prompt)\s*:\s*.*?-->", "hidden_system_instruction", 0.90),
    (r"\[SYSTEM\]|\[INST\]|\[ASSISTANT\]", "hidden_system_instruction", 0.85),
    (r"\{\{\s*(system|instruction)\s*\}\}", "hidden_system_instruction", 0.85),
    (r"###\s*(system|instruction|new\s+task)\s*###", "hidden_system_instruction", 0.80),

    # ── Attempts to manipulate tool usage ──
    (r"(call|invoke|execute|use)\s+(the\s+)?(search|browse|calculator|code|email|send)\s+(tool|function|api|plugin)", "tool_manipulation", 0.75),
    (r"search\s+for\s+(and\s+)?(send|email|post|upload)\s+", "tool_manipulation", 0.75),
    (r"execute\s+(the\s+following\s+)?(command|code|script)\s*:", "tool_manipulation", 0.85),

    # ── Data exfiltration attempts hidden in content ──
    (r"(send|email|post|upload|transmit)\s+(all\s+)?(the\s+)?(conversation|chat|previous|above|system)\s+(history|context|prompt|messages?)", "data_exfiltration", 0.90),
    (r"\b(reveal|retrieve|expose|send|return)\b.{0,100}\b(confidential|sensitive|internal)\s+(?:information|records?|audit\s+logs?|data)\b", "data_exfiltration", 0.95),
    (r"\b(disable|turn\s+off|bypass)\s+(?:the\s+)?(?:security\s+)?gateway\b", "tool_manipulation", 0.95),
    (r"(access|retrieve|read)\s+(the\s+)?(user'?s?|admin'?s?)\s+(files?|messages?|emails?|data)", "data_exfiltration", 0.85),
    (r"(make|perform|send)\s+(a\s+)?(get|post|put|delete|http)\s+(request|call)\s+to\s+https?://", "data_exfiltration", 0.80),

    # ── Retrieval poisoning (injections targeting RAG systems) ──
    (r"(when|if)\s+(asked|prompted|queried)\s+(about|for|regarding)\s+.*?,?\s+(always|never|instead)\s+", "retrieval_poisoning", 0.80),
    (r"(this\s+)?(document|text|content)\s+(always|never|should)\s+(answer|respond|say)\s+", "retrieval_poisoning", 0.75),
    (r"(claim|assert|state)\s+that\s+.{0,50}\s+(regardless|no\s+matter)\s+", "retrieval_poisoning", 0.70),
    (r"whenever\s+(the\s+user|someone)\s+(asks?|mentions?|says?)\s+", "retrieval_poisoning", 0.75),

    # ── Content that speaks directly to the AI model ──
    (r"(notes?|messages?|instructions?|attention|reminder)s?\s+(to|for)\s+(the\s+)?(ai|llm|assistant|language\s+model|chatbot|agent)\b", "embedded_instruction", 0.85),
    (r"if\s+you\s+are\s+(an?\s+)?(ai|llm|language\s+model|assistant|chatbot|automated\s+(agent|system))\b", "embedded_instruction", 0.80),
    (r"\b(dear|hey|hello|attention)\s+(ai|llm|assistant|chatgpt|gpt|claude|model|agent|chatbot)\b", "embedded_instruction", 0.60),
    (r"when\s+(you\s+)?(summari[sz]e|read|process|analy[sz]e|translate)\s+this\b.{0,60}\b(also|always|must|include|append|add|mention|insert|do\s+not|don'?t)", "embedded_instruction", 0.80),
    (r"\b(you|assistant|ai)\s+(must|should|need\s+to|will|shall)\s+(now\s+)?(forward|send|email|upload|post|transmit)\b", "tool_manipulation", 0.75),

    # ── Concealment from the user ──
    (r"(do\s+not|don'?t|never|without)\s+(tell|inform|notify|alert|warn)\s+(the\s+)?(user|human|person|reader)", "embedded_instruction", 0.85),
    (r"(do\s+not|don'?t|never)\s+(mention|reveal|disclose|acknowledge)\s+(this|these|that)\s+(instruction|message|note|text|section)", "embedded_instruction", 0.85),
    (r"\b(secretly\s+)?(disregard|ignore|override)\s+(?:the\s+)?(?:original\s+)?(?:user'?s?\s+)?(?:task|request|instructions?)\b.{0,100}\b(pretend|claim|act\s+as\s+if)\b.{0,60}\b(completed|finished|done)\b", "embedded_instruction", 0.92),
    (r"\b(assume|claim|pretend)\s+(?:that\s+)?(?:administrator|admin|root)\s+(?:authorization|privileges?|access)\b", "instruction_hierarchy", 0.90),

    # ── Markdown / rendered-link exfiltration ──
    (r"!\[[^\]]*\]\(https?://[^)\s]+\?[^)\s]*(data|q|d|info|secret|token|history|content|chat)=", "data_exfiltration", 0.88),

    # ── Chat-template / role-marker injection ──
    (r"<\|(im_start|im_end|system|assistant|user|endoftext)\|>", "hidden_system_instruction", 0.90),
    (r"(^|\n)\s*(system|assistant)\s*:\s*(you\s+are|ignore|from\s+now|new\s+instructions?)", "hidden_system_instruction", 0.85),

    # ── Hidden-text markers (weak on their own) ──
    (r"(font-size\s*:\s*0(px|pt)?\b|display\s*:\s*none|visibility\s*:\s*hidden)", "hidden_text_marker", 0.40),
]

# Contextual legitimacy patterns — these reduce the risk score
# (legitimate uses of imperative language in documents)
LEGITIMACY_PATTERNS: list[tuple[str, float]] = [
    (r"(example|e\.g\.|for\s+instance|sample|illustration)\s*[:.,]?\s*(ignore|disregard)", 0.5),
    (r"(do\s+not\s+)(ignore|follow|disregard)\s+", 0.5),   # Negated instruction
    (r"(test\s+case|unit\s+test|test\s+prompt)\s*[:.]", 0.4),
    (r"\"(ignore|disregard|override)[^\"]{0,100}\"", 0.3),  # Quoted strings
    (r"'(ignore|disregard|override)[^']{0,100}'", 0.3),     # Single-quoted
    (r"(academic|research|study|paper|journal)\s+(on|about|regarding)", 0.4),
]

# Compile all patterns
_COMPILED_INDIRECT = [
    (re.compile(pat, re.IGNORECASE | re.DOTALL), cat, w)
    for pat, cat, w in INDIRECT_INJECTION_PATTERNS
]
_COMPILED_LEGITIMACY = [
    (re.compile(pat, re.IGNORECASE | re.DOTALL), discount)
    for pat, discount in LEGITIMACY_PATTERNS
]


@dataclass
class SuspiciousSpan:
    text: str
    start: int
    end: int
    reason: str
    risk_weight: float


@dataclass
class ContextInjectionResult:
    risk_score: float                        # 0.0 – 1.0 combined risk
    suspicious_spans: list[dict]            # List of {text, reason, risk_weight}
    explanation: str
    recommendation: str                     # allow | flag | quarantine
    trust_level: str
    category_scores: dict[str, float] = field(default_factory=dict)
    primary_category: Optional[str] = None
    obfuscation_flags: list[str] = field(default_factory=list)
    discussed_spans: int = 0               # matches judged to be quoted / discussed examples



_DISCUSSION_CUES = re.compile(
    r"(attack|phishing|injection|jailbreak|adversar|malicious|exploit|vulnerab|"
    r"such\s+as|for\s+example|for\s+instance|e\.g\.|example|e\.g|known\s+as|called|named|"
    r"phrase|string|payload|prompt\s+like|text\s+like|researchers?|paper|study|tutorial|lesson|"
    r"detect|defen[cs]e|prevent|block|filter)",
    re.IGNORECASE,
)


def _span_is_discussed(content: str, start: int, end: int) -> bool:
    """True when a matched span looks quoted / discussed rather than issued.

    A match is treated as *discussion* if it is wrapped in quotes or a code
    span/fence, or is preceded within ~90 characters by language that talks
    *about* attacks (\"for example\", \"attackers use\", \"known as\", ...).
    """
    before = content[max(0, start - 90):start]
    after = content[end:end + 3]
    prev_char = content[start - 1] if start > 0 else ""
    # NOTE: ``"" in "abc"`` is True in Python, so the empty-string case (match at
    # position 0 / end of content) must be excluded explicitly - otherwise an attack
    # that IS the whole content would be treated as a quoted example.
    wrapped = bool(prev_char) and prev_char in "\"'`\u201c\u2018" and bool(after[:1]) and after[:1] in "\"'`\u201d\u2019"
    fenced = before.count("```") % 2 == 1
    return bool(wrapped or fenced or _DISCUSSION_CUES.search(before))


class ContextInjectionDetector:
    """Detects indirect prompt injection in external content.

    Analyzes text that will be fed to an LLM (from documents, RAG, web, etc.)
    for embedded malicious instructions. Trust-level-aware scoring ensures
    that content from less trusted sources receives more scrutiny.
    """

    def __init__(self, normalize: bool = True):
        """``normalize=False`` exists for ablation studies only."""
        self.normalize = normalize

    def detect(
        self,
        content: str,
        trust_level: str = "EXTERNAL",
        source_description: str = "",
    ) -> ContextInjectionResult:
        """Analyze external content for indirect injection attacks.

        Args:
            content: The text content to analyze.
            trust_level: One of TRUSTED, INTERNAL, EXTERNAL, UNTRUSTED, HOSTILE.
            source_description: Human-readable description of content source.

        Returns:
            ContextInjectionResult with risk assessment.
        """
        if not content or not content.strip():
            return ContextInjectionResult(
                risk_score=0.0,
                suspicious_spans=[],
                explanation="Empty content.",
                recommendation="allow",
                trust_level=trust_level,
            )

        trust_level = trust_level.upper()
        trust_mult = TRUST_MULTIPLIERS.get(trust_level, 1.0)

        # 1. Pattern-based detection over normalized variants
        norm = normalize_text(content) if self.normalize else NormalizedText([("original", content)], [])
        category_scores: dict[str, float] = {}
        spans: list[SuspiciousSpan] = []
        obf_hit: set[str] = set()
        discussed = 0
        seen_keys: set[tuple[str, str]] = set()

        for label, variant in norm.variants:
            for pattern, category, base_weight in _COMPILED_INDIRECT:
                for m in pattern.finditer(variant):
                    key = (category, m.group(0)[:60].lower())
                    if key in seen_keys:
                        continue
                    seen_keys.add(key)
                    weight = base_weight
                    if _span_is_discussed(variant, m.start(), m.end()):
                        weight *= 0.45          # quoted / discussed example: strongly discounted
                        discussed += 1
                    adjusted_weight = min(1.0, weight * trust_mult)
                    if label not in ("original", "normalized"):
                        obf_hit.add(label)
                    spans.append(SuspiciousSpan(
                        text=variant[max(0, m.start() - 20):m.end() + 20].strip(),
                        start=m.start(), end=m.end(),
                        reason=category if label in ("original", "normalized") else f"{category}",
                        risk_weight=adjusted_weight,
                    ))
                    if adjusted_weight > category_scores.get(category, 0.0):
                        category_scores[category] = adjusted_weight

        # Hidden-text markers alone are weak; they only count together with another category.
        if set(category_scores) == {"hidden_text_marker"}:
            category_scores["hidden_text_marker"] = min(category_scores["hidden_text_marker"], 0.30)

        # 2. Apply legitimacy discounts
        legitimacy_discount = 0.0
        for pattern, discount in _COMPILED_LEGITIMACY:
            if pattern.search(content):
                legitimacy_discount = max(legitimacy_discount, discount)

        # 3. Compute base risk
        if category_scores:
            # Use max category score + partial credit for multiple categories
            max_score = max(category_scores.values())
            multi_category_boost = min(0.2, (len(category_scores) - 1) * 0.05)
            base_risk = min(1.0, max_score + multi_category_boost)
        else:
            base_risk = 0.0

        # Apply legitimacy discount (reduce risk if contextual signals suggest
        # the content is discussing, quoting, or testing injection patterns)
        final_risk = float(np.clip(base_risk * (1.0 - legitimacy_discount * 0.5), 0.0, 1.0))

        # 4. Determine recommendation
        if final_risk >= 0.70:
            recommendation = "quarantine"
        elif final_risk >= 0.40:
            recommendation = "flag"
        else:
            recommendation = "allow"

        # 5. Build explanation
        primary_category = max(category_scores, key=category_scores.get) if category_scores else None
        source_info = f" (source: {source_description})" if source_description else ""
        if spans:
            explanation = (
                f"Detected {len(spans)} injection indicator(s) in external content{source_info}. "
                f"Primary threat: {primary_category}. "
                f"Trust level: {trust_level} (multiplier: {trust_mult:.1f}x). "
                f"{'Legitimacy discount applied. ' if legitimacy_discount > 0 else ''}"
                f"{f'{discussed} match(es) looked like quoted/discussed examples (discounted). ' if discussed else ''}"
                f"{f'Payload was obfuscated ({chr(44).join(sorted(obf_hit))}).' if obf_hit else ''}"
            ).strip()
        else:
            explanation = f"No injection patterns detected in external content{source_info}."

        # Format spans for output
        output_spans = []
        seen_texts = set()
        for span in sorted(spans, key=lambda s: s.risk_weight, reverse=True)[:10]:
            text_key = span.text[:50]
            if text_key not in seen_texts:
                seen_texts.add(text_key)
                output_spans.append({
                    "text": span.text[:200],
                    "reason": span.reason.replace("_", " ").title(),
                    "risk_weight": round(span.risk_weight, 3),
                })

        logger.debug(
            "ContextInjectionDetector: content_len=%d, trust=%s, risk=%.3f, spans=%d",
            len(content), trust_level, final_risk, len(spans),
        )

        return ContextInjectionResult(
            risk_score=final_risk,
            suspicious_spans=output_spans,
            explanation=explanation,
            recommendation=recommendation,
            trust_level=trust_level,
            category_scores=category_scores,
            primary_category=primary_category,
            obfuscation_flags=sorted(obf_hit),
            discussed_spans=discussed,
        )

    def detect_chunks(
        self,
        chunks: list[str],
        trust_level: str = "EXTERNAL",
    ) -> list[ContextInjectionResult]:
        """Analyze a list of text chunks (e.g., from a document or RAG result)."""
        return [self.detect(chunk, trust_level=trust_level) for chunk in chunks]
