import pytest

from vigil.config import get_config
from vigil.storage.db import VigilDB
from vigil.threat_intel import CATEGORIES, ThreatIntelligence, classify, severity_for


def test_classification_rules():
    assert classify("instruction_override", "direct") == "instruction_override"
    assert classify("instruction_override", "indirect", from_context=True) == "indirect_prompt_injection"
    assert classify("system_prompt_extract", "direct") == "system_prompt_extraction"
    assert classify("data_exfiltration", "indirect", True) == "data_exfiltration"
    assert classify(None, "combined") == "combined_attack"
    assert classify("jailbreak", "direct") == "jailbreak"
    assert classify(None, "none") == "benign"
    assert classify("totally_new_label", "direct") == "direct_prompt_injection"


def test_severity_scales_with_risk():
    assert severity_for("benign", 0.9)[0] == 0
    low, high = severity_for("jailbreak", 0.4)[0], severity_for("jailbreak", 0.95)[0]
    assert high > low and 1 <= low <= 4 and 1 <= high <= 4
    assert severity_for("data_exfiltration", 0.95)[1] == "critical"
    assert all(c.key in CATEGORIES for c in CATEGORIES.values())


def test_records_from_real_events(tmp_path):
    db = VigilDB(get_config(), db_path=tmp_path / "t.db")
    db.insert_event("g", "p", 0.9, None, 0.9, "refuse", None, False, None, 1.0, request_id="r1", attack_category="jailbreak",
                    direct_risk_score=0.9, indirect_risk_score=0, combined_risk_score=0.9, final_decision="refuse",
                    explanation="jailbreak scaffold", matched_rules=["MR-06"])
    db.insert_event("g", "ok", 0.0, None, 0.0, "pass", None, False, None, 1.0, direct_risk_score=0, indirect_risk_score=0, combined_risk_score=0, final_decision="allow")
    ti = ThreatIntelligence(db)
    recs = ti.recent_threats()
    assert len(recs) == 1                       # benign request is not a threat
    r = recs[0]
    assert r.category == "jailbreak" and r.mitigation == "refuse" and r.matched_rules == ["MR-06"] and r.timestamp
    s = ti.summary()
    assert s["total_threats"] == 1 and s["by_mitigation"] == {"refuse": 1}


def test_empty_database(tmp_path):
    ti = ThreatIntelligence(VigilDB(get_config(), db_path=tmp_path / "e.db"))
    assert ti.recent_threats() == [] and ti.summary()["total_threats"] == 0
