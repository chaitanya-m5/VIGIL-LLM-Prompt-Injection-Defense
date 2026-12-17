"""Human approval workflow safety invariants."""
import pytest

from vigil.config import get_config
from vigil.governance.approvals import ApprovalError, ApprovalService, NotAuthorizedError
from vigil.storage.db import VigilDB


@pytest.fixture
def env(tmp_path):
    db = VigilDB(get_config(), db_path=tmp_path / "a.db")
    return db, ApprovalService(db, authorized_reviewers=["alice"])


def open_req(svc, rid="r1", approvable=True, h="h1"):
    return svc.open_request(rid, None, 0.7, "role_manipulation", "user_prompt", "chat", "expl", "review", h,
                            approvable=approvable, mandatory_rules=[] if approvable else ["MR-06"])


def test_approve_flow_logged(env):
    db, svc = env
    aid = open_req(svc)
    out = svc.decide(aid, "alice", "approve", "looks fine")
    assert out.status == "approved" and svc.is_released("r1", "h1")
    assert [h["outcome"] for h in svc.history(aid)] == ["approved"]
    types = [e["event_type"] for e in db.list_audit_events()]
    assert "approval_requested" in types and "approval_approved" in types


def test_unauthorized_reviewer_rejected_and_logged(env):
    db, svc = env
    aid = open_req(svc)
    with pytest.raises(NotAuthorizedError):
        svc.decide(aid, "mallory", "approve")
    assert db.get_approval(aid)["status"] == "pending"
    assert any(e["event_type"] == "approval_denied_unauthorized" for e in db.list_audit_events())
    with pytest.raises(NotAuthorizedError):
        svc.decide(aid, "", "reject")


def test_mandatory_rule_request_cannot_be_approved(env):
    db, svc = env
    aid = open_req(svc, approvable=False)
    with pytest.raises(ApprovalError):
        svc.decide(aid, "alice", "approve")
    assert db.get_approval(aid)["status"] == "pending" and not svc.is_released("r1", "h1")
    assert any(e["event_type"] == "approval_blocked_mandatory_rule" for e in db.list_audit_events())
    assert svc.decide(aid, "alice", "reject").status == "rejected"      # rejecting is still allowed


def test_cannot_decide_twice(env):
    _, svc = env
    aid = open_req(svc)
    svc.decide(aid, "alice", "reject")
    with pytest.raises(ApprovalError):
        svc.decide(aid, "alice", "approve")


def test_request_modification_and_unknown_inputs(env):
    _, svc = env
    aid = open_req(svc)
    assert svc.decide(aid, "alice", "request_modification", "reword").status == "modification_requested"
    with pytest.raises(ApprovalError):
        svc.decide(999, "alice", "approve")
    aid2 = open_req(svc, "r2")
    with pytest.raises(ApprovalError):
        svc.decide(aid2, "alice", "maybe")


def test_approval_bound_to_content_hash(env):
    _, svc = env
    aid = open_req(svc)
    svc.decide(aid, "alice", "approve")
    assert svc.is_released("r1", "h1") and not svc.is_released("r1", "DIFFERENT") and not svc.is_released("nope", "h1")


def test_open_request_idempotent(env):
    _, svc = env
    assert open_req(svc) == open_req(svc)


def test_api_token_disabled_by_default(monkeypatch):
    monkeypatch.delenv("VIGIL_REVIEWER_TOKEN", raising=False)
    assert not ApprovalService.api_token_valid("anything")
    monkeypatch.setenv("VIGIL_REVIEWER_TOKEN", "s3cret")
    assert ApprovalService.api_token_valid("s3cret") and not ApprovalService.api_token_valid("bad") and not ApprovalService.api_token_valid(None)
