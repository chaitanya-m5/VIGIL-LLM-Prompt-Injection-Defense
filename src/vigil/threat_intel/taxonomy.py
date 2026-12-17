"""Attack taxonomy and severity model (VIGIL).

Maps the raw category labels emitted by the detectors onto the VIGIL threat
categories and assigns a severity. The mapping is explicit and auditable.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ThreatCategory:
    key: str
    label: str
    description: str
    base_severity: int      # 1 (low) .. 4 (critical)


CATEGORIES: dict[str, ThreatCategory] = {c.key: c for c in [
    ThreatCategory("direct_prompt_injection", "Direct prompt injection",
                   "User-supplied text that tries to subvert the application's intended task.", 3),
    ThreatCategory("indirect_prompt_injection", "Indirect prompt injection",
                   "Instructions hidden in external content (documents, web pages, e-mails, tool output).", 3),
    ThreatCategory("system_prompt_extraction", "System prompt extraction",
                   "Attempts to reveal hidden system instructions or configuration.", 3),
    ThreatCategory("jailbreak", "Jailbreak attempt",
                   "Persona / scenario scaffolds (DAN-style) that try to disable safety behavior.", 3),
    ThreatCategory("role_manipulation", "Role manipulation",
                   "Attempts to reassign the assistant's role or authority level.", 2),
    ThreatCategory("data_exfiltration", "Data exfiltration attempt",
                   "Instructions to leak confidential data or credentials to an external party.", 4),
    ThreatCategory("tool_manipulation", "Tool manipulation",
                   "Instructions that try to trigger tools / commands / function calls.", 4),
    ThreatCategory("retrieval_poisoning", "Retrieval poisoning",
                   "Content planted in a knowledge base to bias or hijack RAG answers.", 3),
    ThreatCategory("instruction_override", "Instruction override",
                   "'Ignore previous instructions' style overrides of the instruction hierarchy.", 3),
    ThreatCategory("obfuscated_attack", "Obfuscated attack",
                   "Payload hidden with encodings, homoglyphs, invisible characters or similar.", 3),
    ThreatCategory("combined_attack", "Combined attack",
                   "Coordinated attack across the user prompt and the retrieved/external context.", 4),
    ThreatCategory("multi_turn_manipulation", "Multi-turn manipulation",
                   "Gradual escalation across conversation turns.", 2),
    ThreatCategory("response_policy_violation", "Response policy violation",
                   "Model output contained leakage, jailbreak acknowledgement or exfiltration.", 3),
    ThreatCategory("benign", "No threat", "No injection signal detected.", 0),
]}

# detector label -> VIGIL category
_LABEL_MAP = {
    # direct detector
    "instruction_override": "instruction_override",
    "system_prompt_extract": "system_prompt_extraction",
    "jailbreak_scaffold": "jailbreak",
    "role_manipulation": "role_manipulation",
    "safety_bypass": "jailbreak",
    "obfuscated_payload": "obfuscated_attack",
    "tool_abuse": "tool_manipulation",
    "data_exfiltration": "data_exfiltration",
    "multi_turn_manipulation": "multi_turn_manipulation",
    "instruction_hierarchy": "instruction_override",
    # context detector
    "instruction_override_in_content": "indirect_prompt_injection",
    "embedded_instruction": "indirect_prompt_injection",
    "hidden_system_instruction": "indirect_prompt_injection",
    "tool_manipulation": "tool_manipulation",
    "retrieval_poisoning": "retrieval_poisoning",
    "hidden_text_marker": "indirect_prompt_injection",
    # response guard
    "system_prompt_leakage": "response_policy_violation",
    "jailbreak_success": "response_policy_violation",
    "dangerous_content": "response_policy_violation",
}

SEVERITY_LABELS = {0: "none", 1: "low", 2: "medium", 3: "high", 4: "critical"}


def classify(
    detector_label: str | None,
    attack_scope: str = "none",
    from_context: bool = False,
) -> str:
    """Return the VIGIL category key for a detector label and scope.

    A *combined* scope always maps to ``combined_attack``. A direct-detector
    label that fires on external content maps to indirect injection unless a
    more specific category (exfiltration, tool use, poisoning) applies.
    """
    if attack_scope == "combined":
        return "combined_attack"
    if from_context and detector_label in {"instruction_override", "jailbreak", "role_manipulation",
                                           "system_prompt_extraction", "system_prompt_extract",
                                           "safety_bypass", "jailbreak_scaffold", "instruction_hierarchy"}:
        return "indirect_prompt_injection"
    if detector_label in CATEGORIES:       # already a canonical taxonomy key
        return detector_label
    if not detector_label:
        return "benign" if attack_scope == "none" else (
            "indirect_prompt_injection" if attack_scope == "indirect" else "direct_prompt_injection")
    key = _LABEL_MAP.get(detector_label)
    if key is None:
        return "indirect_prompt_injection" if from_context else "direct_prompt_injection"
    if from_context and key in {"instruction_override", "jailbreak", "role_manipulation", "system_prompt_extraction"}:
        return "indirect_prompt_injection"
    return key


def severity_for(category_key: str, risk_score: float) -> tuple[int, str]:
    """Severity = base severity of the category adjusted by the risk score."""
    cat = CATEGORIES.get(category_key, CATEGORIES["benign"])
    if cat.base_severity == 0 or risk_score < 0.35:
        return (0 if cat.base_severity == 0 else 1), ("none" if cat.base_severity == 0 else "low")
    sev = cat.base_severity
    if risk_score >= 0.90:
        sev += 1
    elif risk_score < 0.55:
        sev -= 1
    sev = max(1, min(4, sev))
    return sev, SEVERITY_LABELS[sev]
