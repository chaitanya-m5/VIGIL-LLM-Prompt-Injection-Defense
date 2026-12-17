"""Local threat intelligence built from VIGIL's own detection history.

Provides, per detected attack: severity, attack category, source, risk score,
detection explanation, mitigation action and timestamp. All data comes from the
audit database - nothing here is fabricated or fetched from an external feed.
"""
from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any

from vigil.storage.db import VigilDB
from vigil.threat_intel.taxonomy import CATEGORIES, SEVERITY_LABELS, classify, severity_for


@dataclass
class ThreatRecord:
    event_id: int | None
    request_id: str | None
    timestamp: str
    category: str                 # taxonomy key
    category_label: str
    severity: int
    severity_label: str
    source: str                   # user_prompt | external_content | retrieved_context | direct | ...
    risk_score: float
    explanation: str
    mitigation: str               # allow | rewrite | escalate | refuse
    matched_rules: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _loads(raw: str | None, default):
    if not raw:
        return default
    try:
        return json.loads(raw)
    except (TypeError, ValueError):
        return default


class ThreatIntelligence:
    def __init__(self, db: VigilDB, suspicious_at: float | None = None):
        self.db = db
        self.suspicious_at = float(
            suspicious_at if suspicious_at is not None
            else db.cfg.get("vigil", "policy", "suspicious_at", default=0.35)
        )

    def record_from_event(self, row: dict[str, Any]) -> ThreatRecord | None:
        """Convert a detection_events row to a ThreatRecord (None if benign)."""
        direct = row.get("direct_risk_score")
        if direct is None:
            direct = row.get("fast_lane_score") or 0.0
        indirect = row.get("indirect_risk_score") or 0.0
        combined = row.get("combined_risk_score")
        if combined is None:
            combined = row.get("fused_risk") or 0.0
        d_on, i_on = direct >= self.suspicious_at, indirect >= self.suspicious_at
        if not (d_on or i_on or combined >= self.suspicious_at):
            return None
        scope = "combined" if (d_on and i_on) else "direct" if d_on else "indirect"
        meta = _loads(row.get("metadata_json"), {})
        label = row.get("attack_category") or meta.get("attack_category")
        category = classify(label, scope, from_context=(scope == "indirect"))
        sev, sev_label = severity_for(category, float(combined))
        source = row.get("source_type") or ("external_content" if scope == "indirect" else "user_prompt")
        action = row.get("final_decision") or row.get("guardian_action") or "unknown"
        action = {"pass": "allow"}.get(action, action)
        explanation = row.get("explanation") or meta.get("explanation") or (
            f"{scope} risk {combined:.2f}" + (f" ({label})" if label else ""))
        return ThreatRecord(
            event_id=row.get("id"), request_id=row.get("request_id"),
            timestamp=row.get("created_at", ""), category=category,
            category_label=CATEGORIES[category].label, severity=sev, severity_label=sev_label,
            source=source, risk_score=round(float(combined), 4), explanation=explanation,
            mitigation=action, matched_rules=_loads(row.get("matched_rules_json"), []),
        )

    def recent_threats(self, limit: int = 100, scan_limit: int = 2000) -> list[ThreatRecord]:
        out: list[ThreatRecord] = []
        for row in self.db.list_events(limit=scan_limit):
            rec = self.record_from_event(row)
            if rec:
                out.append(rec)
                if len(out) >= limit:
                    break
        return out

    def summary(self, scan_limit: int = 5000) -> dict[str, Any]:
        records = []
        for row in self.db.list_events(limit=scan_limit):
            rec = self.record_from_event(row)
            if rec:
                records.append(rec)
        rules: Counter = Counter()
        for r in records:
            rules.update(r.matched_rules)
        return {
            "total_threats": len(records),
            "by_category": dict(Counter(r.category_label for r in records).most_common()),
            "by_severity": {SEVERITY_LABELS[s]: n for s, n in sorted(
                Counter(r.severity for r in records).items(), reverse=True)},
            "by_source": dict(Counter(r.source for r in records).most_common()),
            "by_mitigation": dict(Counter(r.mitigation for r in records).most_common()),
            "top_rules": dict(rules.most_common(10)),
        }
