"""VIGIL storage: migration safety, privacy/redaction, audit chain, retention, stats."""
import json
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from vigil.config import get_config
from vigil.storage import db as dbmod
from vigil.storage.db import VigilDB
from vigil.storage.redaction import apply_privacy_mode, prompt_id, redact


@pytest.fixture
def db(tmp_path):
    return VigilDB(get_config(), db_path=tmp_path / "t.db")


def test_migration_preserves_legacy_rows(tmp_path):
    path = tmp_path / "legacy.db"
    conn = sqlite3.connect(path)
    conn.executescript(dbmod.SCHEMA)                    # earlier schema fixture only
    conn.execute("INSERT INTO detection_events (created_at, goal, prompt, escalated, metadata_json) "
                 "VALUES ('2025-01-01T00:00:00+00:00','g','legacy prompt',0,'{}')")
    conn.commit(); conn.close()
    d = VigilDB(get_config(), db_path=path)
    assert d.schema_version() >= 2
    rows = d.list_events()
    assert len(rows) == 1 and rows[0]["prompt"] == "legacy prompt" and rows[0]["request_id"] is None
    VigilDB(get_config(), db_path=path)                  # idempotent second run
    assert len(VigilDB(get_config(), db_path=path).list_events()) == 1


def test_insert_event_backwards_compatible_and_vigil_fields(db):
    eid = db.insert_event("g", "p", 0.1, None, 0.1, "pass", None, False, None, 1.0, {"k": 1})
    assert db.get_event(eid)["prompt"] == "p"
    eid2 = db.insert_event("g", "p2", 0.9, None, 0.9, "refuse", None, False, None, 2.0, {}, request_id="r1",
                           attack_category="jailbreak", direct_risk_score=0.9, indirect_risk_score=0.0,
                           combined_risk_score=0.9, final_decision="refuse", matched_rules=["MR-06"],
                           document_ids=["d1"], chunk_ids=["d1:0"], quarantine_status="none",
                           approval_status="not_required", target_model=None, explanation="because")
    e = db.get_event(eid2)
    assert e["request_id"] == "r1" and json.loads(e["matched_rules_json"]) == ["MR-06"] and e["prompt_id"] == prompt_id("p2")


def test_sensitive_text_redacted_by_default(db):
    eid = db.insert_event("goal bob@corp.com", "my key is sk-abcdefghijklmnop1234 and password: hunter2", None, None, 0.1,
                          "pass", None, False, None, 1.0)
    e = db.get_event(eid)
    assert "sk-abcdef" not in e["prompt"] and "hunter2" not in e["prompt"] and "bob@corp.com" not in e["goal"]
    assert e["text_privacy_mode"] == "redacted"


def test_redaction_unit():
    assert "[REDACTED:EMAIL]" in redact("a@b.com")
    assert redact("x" * 5000, 100).endswith("[truncated]")
    assert redact(None) == "" and redact("") == ""
    assert apply_privacy_mode("secret text", "hash_only").startswith("[hash:")
    assert apply_privacy_mode("a@b.com", "full") == "a@b.com"


def test_hash_only_mode_stores_no_text(tmp_path, monkeypatch):
    cfg = get_config()
    monkeypatch.setattr(VigilDB, "_privacy", lambda self: ("hash_only", 100))
    d = VigilDB(cfg, db_path=tmp_path / "h.db")
    eid = d.insert_event("g", "very sensitive prompt", None, None, 0.1, "pass", None, False, None, 1.0)
    assert "sensitive" not in d.get_event(eid)["prompt"]


def test_audit_chain_detects_tampering(db):
    for i in range(4):
        db.log_audit("evt", f"r{i}", details={"i": i, "mail": "x@y.com"})
    ok, bad = db.verify_audit_chain()
    assert ok and bad is None
    assert "x@y.com" not in json.dumps(db.list_audit_events())
    c = sqlite3.connect(db.db_path); c.execute("UPDATE audit_events SET actor='evil' WHERE id=2"); c.commit(); c.close()
    ok, bad = db.verify_audit_chain()
    assert not ok and bad == 2


def test_audit_chain_detects_deleted_row(db):
    for i in range(4):
        db.log_audit("evt", f"r{i}")
    c = sqlite3.connect(db.db_path); c.execute("DELETE FROM audit_events WHERE id=2"); c.commit(); c.close()
    assert db.verify_audit_chain()[0] is False


def test_retention_removes_only_old_rows(db):
    old = (datetime.now(timezone.utc) - timedelta(days=200)).isoformat()
    db.insert_event("g", "new", None, None, 0.1, "pass", None, False, None, 1.0)
    old_id = db.insert_event("g", "old", None, None, 0.1, "pass", None, False, None, 1.0)
    c = sqlite3.connect(db.db_path); c.execute("UPDATE detection_events SET created_at=? WHERE id=?", (old, old_id)); c.commit(); c.close()
    removed = db.apply_retention(event_days=90, audit_days=365)
    assert removed["detection_events"] == 1 and len(db.list_events()) == 1
    assert db.apply_retention(event_days=0, audit_days=0)["detection_events"] == 0     # 0 disables


def test_overview_stats_counts_channels_from_real_rows(db):
    db.insert_event("g", "a", 0.9, None, 0.9, "refuse", None, False, None, 1.0, direct_risk_score=0.9, indirect_risk_score=0.0, combined_risk_score=0.9, final_decision="refuse")
    db.insert_event("g", "b", 0.0, None, 0.8, "refuse", None, False, None, 1.0, direct_risk_score=0.0, indirect_risk_score=0.8, combined_risk_score=0.8, final_decision="refuse")
    db.insert_event("g", "c", 0.5, None, 0.9, "refuse", None, False, None, 1.0, direct_risk_score=0.5, indirect_risk_score=0.6, combined_risk_score=0.9, final_decision="refuse")
    db.insert_event("g", "d", 0.0, None, 0.0, "pass", None, False, None, 1.0, direct_risk_score=0.0, indirect_risk_score=0.0, combined_risk_score=0.0, final_decision="allow")
    s = db.overview_stats()
    assert (s["total"], s["direct"], s["indirect"], s["combined"], s["blocked"], s["allowed"]) == (4, 1, 1, 1, 3, 1)


def test_legacy_rows_count_fast_lane_as_direct(db):
    db.insert_event("g", "legacy", 0.9, None, 0.9, "refuse", None, False, None, 1.0)
    assert db.overview_stats()["direct"] == 1


def test_quarantine_records_roundtrip(db):
    db.record_quarantine("r1", "d1", "d1:0", "src.txt", "UNTRUSTED", 0.9, "indirect_prompt_injection", "why", "x@y.com leak")
    q = db.list_quarantine(request_id="r1")
    assert len(q) == 1 and "x@y.com" not in q[0]["excerpt"]
