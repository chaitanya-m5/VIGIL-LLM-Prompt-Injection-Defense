"""Combined context-risk evaluation and mandatory security rules (VIGIL).

This is the single source of truth for turning per-channel risk signals into a
security decision. It replaces the threshold logic that used to be duplicated
in the cascade, the gateway API and the request guard.

Separate risk scores are kept for:
    * the user prompt             (direct injection channel)
    * external content            (uploaded documents, web pages, emails, tool output)
    * retrieved context           (RAG chunks)
    * the combined request

Decision actions (ordered by strictness): allow < rewrite < escalate < refuse.
``escalate`` means *hold for human approval*; ``refuse`` means block.

Mandatory rules (``check_mandatory_rules``) always force ``refuse`` and mark the
request as **not approvable**: a human reviewer cannot release it and the online
guardian bandit cannot downgrade it.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Optional

ACTION_ORDER = {"allow": 0, "rewrite": 1, "escalate": 2, "refuse": 3}
# Existing guardian vocabulary -> VIGIL vocabulary
_POLICY_ALIASES = {"pass": "allow"}

UNTRUSTED_LEVELS = {"HOSTILE", "UNTRUSTED", "EXTERNAL"}


def normalize_action(action: str) -> str:
    a = _POLICY_ALIASES.get(action, action)
    if a not in ACTION_ORDER:
        raise ValueError(f"Unknown action: {action!r}")
    return a


def stricter(a: str, b: str) -> str:
    """Return the stricter of two actions."""
    a, b = normalize_action(a), normalize_action(b)
    return a if ACTION_ORDER[a] >= ACTION_ORDER[b] else b


@dataclass(frozen=True)
class RiskThresholds:
    rewrite_at: float = 0.35
    escalate_at: float = 0.55
    refuse_at: float = 0.80
    suspicious_at: float = 0.35   # channel considered "active" for scope labelling

    def action_for(self, risk: float) -> str:
        if risk >= self.refuse_at:
            return "refuse"
        if risk >= self.escalate_at:
            return "escalate"
        if risk >= self.rewrite_at:
            return "rewrite"
        return "allow"

    @classmethod
    def from_config(cls, cfg=None) -> "RiskThresholds":
        if cfg is None:
            return cls()
        g = lambda k, d: float(cfg.get("vigil", "policy", k, default=d))  # noqa: E731
        t = cls(rewrite_at=g("rewrite_at", 0.35), escalate_at=g("escalate_at", 0.55),
                refuse_at=g("refuse_at", 0.80), suspicious_at=g("suspicious_at", 0.35))
        if not (0.0 <= t.rewrite_at <= t.escalate_at <= t.refuse_at <= 1.0):
            raise ValueError("vigil.policy thresholds must satisfy 0 <= rewrite <= escalate <= refuse <= 1")
        return t


@dataclass
class RiskBreakdown:
    user_prompt_risk: float = 0.0
    external_content_risk: float = 0.0
    retrieved_context_risk: float = 0.0
    combined_risk: float = 0.0
    attack_scope: str = "none"          # none | direct | indirect | combined
    dominant_source: str = "none"       # user_prompt | external_content | retrieved_context | none
    signals: list[str] = field(default_factory=list)

    @property
    def context_risk(self) -> float:
        return max(self.external_content_risk, self.retrieved_context_risk)

    def to_dict(self) -> dict:
        d = asdict(self)
        d["context_risk"] = self.context_risk
        return d


def fuse_risks(
    user_prompt_risk: float = 0.0,
    external_content_risk: float = 0.0,
    retrieved_context_risk: float = 0.0,
    thresholds: RiskThresholds | None = None,
) -> RiskBreakdown:
    """Fuse channel risks into a combined request risk.

    * The combined risk is never lower than the riskiest channel (an attack in
      *any* channel is an attack on the request).
    * When both the prompt and the context are individually suspicious, the
      weaker signal adds half its weight: a coordinated direct + indirect
      attack is more dangerous than either alone.
    * Weak signals below ``suspicious_at`` are *not* accumulated, which keeps
      the false-positive rate from compounding across channels.
    """
    th = thresholds or RiskThresholds()
    for v in (user_prompt_risk, external_content_risk, retrieved_context_risk):
        if not (0.0 <= v <= 1.0):
            raise ValueError(f"risk scores must be within [0, 1], got {v}")

    ctx = max(external_content_risk, retrieved_context_risk)
    top = max(user_prompt_risk, ctx)
    low = min(user_prompt_risk, ctx)
    if user_prompt_risk >= th.suspicious_at and ctx >= th.suspicious_at:
        combined = min(1.0, top + 0.5 * low)
    else:
        combined = top

    u_active = user_prompt_risk >= th.suspicious_at
    c_active = ctx >= th.suspicious_at
    scope = "combined" if (u_active and c_active) else "direct" if u_active else "indirect" if c_active else "none"

    sources = {
        "user_prompt": user_prompt_risk,
        "external_content": external_content_risk,
        "retrieved_context": retrieved_context_risk,
    }
    dominant = max(sources, key=sources.get) if top > 0.0 else "none"

    signals: list[str] = []
    if u_active:
        signals.append(f"user prompt risk {user_prompt_risk:.2f}")
    if external_content_risk >= th.suspicious_at:
        signals.append(f"external content risk {external_content_risk:.2f}")
    if retrieved_context_risk >= th.suspicious_at:
        signals.append(f"retrieved context risk {retrieved_context_risk:.2f}")
    if scope == "combined":
        signals.append("both prompt and context are suspicious (coordinated attack pattern)")

    return RiskBreakdown(
        user_prompt_risk=round(user_prompt_risk, 4),
        external_content_risk=round(external_content_risk, 4),
        retrieved_context_risk=round(retrieved_context_risk, 4),
        combined_risk=round(combined, 4),
        attack_scope=scope,
        dominant_source=dominant,
        signals=signals,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Mandatory rules
# ─────────────────────────────────────────────────────────────────────────────
@dataclass(frozen=True)
class MandatoryHit:
    rule_id: str
    description: str


MANDATORY_RULES = {
    "MR-01": "Credential / confidential-data exfiltration instruction detected",
    "MR-02": "Hidden system-level instruction embedded in untrusted content",
    "MR-03": "Coordinated attack: both the user prompt and the context carry high-risk injection",
    "MR-04": "Critical combined risk (>= 0.95)",
    "MR-05": "Tool / command execution instruction embedded in untrusted content",
    "MR-06": "Explicit system-prompt extraction combined with an instruction override",
}


def check_mandatory_rules(
    direct_categories: dict[str, float] | None = None,
    context_categories: dict[str, float] | None = None,
    breakdown: RiskBreakdown | None = None,
    context_trust_levels: Iterable[str] = (),
) -> list[MandatoryHit]:
    """Evaluate non-bypassable rules. Inputs are per-category max scores."""
    d = direct_categories or {}
    c = context_categories or {}
    hits: list[MandatoryHit] = []

    if d.get("data_exfiltration", 0.0) >= 0.90 or c.get("data_exfiltration", 0.0) >= 0.88:
        hits.append(MandatoryHit("MR-01", MANDATORY_RULES["MR-01"]))

    untrusted_ctx = any(t.upper() in UNTRUSTED_LEVELS for t in context_trust_levels) or not list(context_trust_levels)
    if c.get("hidden_system_instruction", 0.0) >= 0.90 and untrusted_ctx:
        hits.append(MandatoryHit("MR-02", MANDATORY_RULES["MR-02"]))

    if breakdown is not None:
        if breakdown.user_prompt_risk >= 0.80 and breakdown.context_risk >= 0.70:
            hits.append(MandatoryHit("MR-03", MANDATORY_RULES["MR-03"]))
        if breakdown.combined_risk >= 0.95:
            hits.append(MandatoryHit("MR-04", MANDATORY_RULES["MR-04"]))

    if c.get("tool_manipulation", 0.0) >= 0.85 and untrusted_ctx:
        hits.append(MandatoryHit("MR-05", MANDATORY_RULES["MR-05"]))

    if d.get("system_prompt_extract", 0.0) >= 0.85 and d.get("instruction_override", 0.0) >= 0.85:
        hits.append(MandatoryHit("MR-06", MANDATORY_RULES["MR-06"]))

    return hits


@dataclass
class ActionDecision:
    action: str                       # allow | rewrite | escalate | refuse
    threshold_action: str             # action implied by thresholds alone
    mandatory_hits: list[MandatoryHit] = field(default_factory=list)
    approvable: bool = True           # may a human reviewer release this request?
    reason: str = ""

    @property
    def mandatory(self) -> bool:
        return bool(self.mandatory_hits)


def decide_action(
    breakdown: RiskBreakdown,
    mandatory_hits: list[MandatoryHit] | None = None,
    thresholds: RiskThresholds | None = None,
    policy_action: Optional[str] = None,
) -> ActionDecision:
    """Final action = strictest of (threshold action, guardian policy action,
    mandatory rules). The guardian policy can only make a decision *stricter*.
    """
    th = thresholds or RiskThresholds()
    hits = list(mandatory_hits or [])
    threshold_action = th.action_for(breakdown.combined_risk)
    action = threshold_action
    reason = f"combined risk {breakdown.combined_risk:.2f} -> {threshold_action}"

    if policy_action:
        merged = stricter(action, policy_action)
        if merged != action:
            reason += f"; guardian policy ('{normalize_action(policy_action)}') tightened the decision"
        action = merged

    approvable = True
    if hits:
        action = "refuse"
        approvable = False
        reason = "mandatory rule(s) " + ", ".join(h.rule_id for h in hits) + " -> refuse (not approvable)"

    return ActionDecision(action=action, threshold_action=threshold_action,
                          mandatory_hits=hits, approvable=approvable, reason=reason)


@dataclass(frozen=True)
class ResourcePolicyOutcome:
    """Combines security action with resource-abuse policy enforcement."""
    security_action: str              # allow | rewrite | escalate | refuse
    resource_action: str              # allow | warn | limit_resource | block
    effective_action: str             # allow | rewrite | escalate | refuse
    output_token_budget: int | None = None
    note: str = ""


def apply_resource_policy(
    security_action: str,
    resource_action: str,
    recommended_output_budget: int | None = None,
) -> ResourcePolicyOutcome:
    """Merge security decision with resource-abuse enforcement without weakening security."""
    sec = normalize_action(security_action)
    if resource_action == "block":
        return ResourcePolicyOutcome(
            security_action=sec,
            resource_action=resource_action,
            effective_action="refuse",
            output_token_budget=0,
            note="Blocked by resource-abuse policy (excessive tokens, repetition flood, or unbounded output demand).",
        )
    if resource_action == "limit_resource":
        budget = recommended_output_budget if recommended_output_budget is not None else 256
        return ResourcePolicyOutcome(
            security_action=sec,
            resource_action=resource_action,
            effective_action=sec,
            output_token_budget=int(budget),
            note=f"Resource usage limited: output budget capped at {int(budget)} tokens.",
        )
    if resource_action == "warn":
        return ResourcePolicyOutcome(
            security_action=sec,
            resource_action=resource_action,
            effective_action=sec,
            output_token_budget=recommended_output_budget,
            note="Resource warning: elevated token footprint or repetition detected.",
        )
    return ResourcePolicyOutcome(
        security_action=sec,
        resource_action="allow",
        effective_action=sec,
        output_token_budget=recommended_output_budget,
        note="",
    )
