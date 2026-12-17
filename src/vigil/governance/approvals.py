"""Human approval workflow (VIGIL).

Requests whose decision is ``escalate`` are *held* until an authorized reviewer
decides. Reviewers can approve, reject, or request a modification, and every
action is written to both ``approval_history`` and the tamper-evident audit
chain.

Safety invariants (enforced here, covered by tests/test_approvals.py):

1. Authorization - only reviewers listed in ``vigil.approval.authorized_reviewers``
   (dashboard) or holding the configured API token (REST) may decide.
2. **Approval can never bypass a mandatory rule.** A request created with
   ``approvable=False`` (a mandatory rule fired) cannot be approved - the attempt
   is refused *and* logged.
3. Only ``pending`` requests can be decided; decisions are not silently
   overwritten.
4. An approval authorizes exactly one content hash: the gateway re-checks the
   hash of the retried request, so an approval cannot be reused for different
   content.
"""
from __future__ import annotations

import hmac
import os
from dataclasses import dataclass

from vigil.logging_config import get_logger
from vigil.storage.db import VigilDB

logger = get_logger("governance.approvals")

DECISIONS = ("approve", "reject", "request_modification")
_STATUS_FOR = {"approve": "approved", "reject": "rejected", "request_modification": "modification_requested"}


class ApprovalError(Exception):
    """Invalid approval operation (unknown id, wrong state, mandatory rule...)."""


class NotAuthorizedError(ApprovalError):
    """Reviewer is not authorized."""


@dataclass
class ApprovalOutcome:
    approval_id: int
    request_id: str
    status: str
    reviewer: str
    note: str = ""


class ApprovalService:
    def __init__(self, db: VigilDB, authorized_reviewers: list[str] | None = None):
        self.db = db
        if authorized_reviewers is None:
            authorized_reviewers = list(
                db.cfg.get("vigil", "approval", "authorized_reviewers", default=["analyst", "admin"])
            )
        self.authorized = {r.strip() for r in authorized_reviewers if r and r.strip()}

    # ── authorization ────────────────────────────────────────────────────────
    def is_authorized(self, reviewer: str) -> bool:
        return bool(reviewer) and reviewer.strip() in self.authorized

    @staticmethod
    def api_token_valid(supplied: str | None) -> bool:
        """Constant-time check of the REST reviewer token. Disabled (always
        False) unless VIGIL_REVIEWER_TOKEN is set - secure by default."""
        expected = os.environ.get("VIGIL_REVIEWER_TOKEN", "")
        if not expected or not supplied:
            return False
        return hmac.compare_digest(expected.encode(), supplied.encode())

    # ── creation ─────────────────────────────────────────────────────────────
    def open_request(
        self,
        request_id: str,
        event_id: int | None,
        risk_score: float,
        attack_category: str | None,
        source_type: str,
        source_description: str,
        explanation: str,
        recommended_action: str,
        content_hash: str,
        approvable: bool = True,
        mandatory_rules: list[str] | None = None,
    ) -> int:
        approval_id = self.db.create_approval_request(
            request_id=request_id, event_id=event_id, risk_score=risk_score,
            attack_category=attack_category, source_type=source_type,
            source_description=source_description, explanation=explanation,
            recommended_action=recommended_action, content_hash=content_hash,
            approvable=approvable, mandatory_rules=mandatory_rules,
        )
        self.db.log_audit("approval_requested", request_id, "system",
                          {"approval_id": approval_id, "risk": risk_score, "approvable": approvable,
                           "category": attack_category})
        return approval_id

    # ── decisions ────────────────────────────────────────────────────────────
    def decide(self, approval_id: int, reviewer: str, decision: str, note: str = "") -> ApprovalOutcome:
        if decision not in DECISIONS:
            raise ApprovalError(f"decision must be one of {DECISIONS}")
        record = self.db.get_approval(approval_id=approval_id)
        if record is None:
            raise ApprovalError(f"approval request {approval_id} not found")
        request_id = record["request_id"]

        if not self.is_authorized(reviewer):
            self.db.log_audit("approval_denied_unauthorized", request_id, reviewer or "anonymous",
                              {"approval_id": approval_id, "attempted": decision})
            raise NotAuthorizedError(f"'{reviewer}' is not an authorized reviewer")

        if record["status"] != "pending":
            self.db.log_audit("approval_rejected_not_pending", request_id, reviewer,
                              {"approval_id": approval_id, "status": record["status"], "attempted": decision})
            raise ApprovalError(f"request already decided ({record['status']})")

        if decision == "approve" and not record["approvable"]:
            self.db.set_approval_decision(approval_id, reviewer, decision, "blocked_by_mandatory_rule",
                                          None, note)
            self.db.log_audit("approval_blocked_mandatory_rule", request_id, reviewer,
                              {"approval_id": approval_id, "rules": record.get("mandatory_rules_json")})
            raise ApprovalError("this request violates a mandatory security rule and cannot be approved")

        status = _STATUS_FOR[decision]
        self.db.set_approval_decision(approval_id, reviewer, decision, status, status, note)
        self.db.log_audit(f"approval_{status}", request_id, reviewer,
                          {"approval_id": approval_id, "note": note})
        logger.info("Approval %s: %s by %s", approval_id, status, reviewer)
        return ApprovalOutcome(approval_id, request_id, status, reviewer, note)

    # ── gateway-side check ───────────────────────────────────────────────────
    def is_released(self, request_id: str, content_hash: str) -> bool:
        """True iff the request was approved *for exactly this content*."""
        rec = self.db.get_approval(request_id=request_id)
        return bool(rec and rec["status"] == "approved" and rec["approvable"]
                    and rec["content_hash"] == content_hash)

    # ── queries ──────────────────────────────────────────────────────────────
    def pending(self) -> list[dict]:
        return self.db.list_approvals(status="pending")

    def history(self, approval_id: int | None = None) -> list[dict]:
        return self.db.list_approval_history(approval_id)
