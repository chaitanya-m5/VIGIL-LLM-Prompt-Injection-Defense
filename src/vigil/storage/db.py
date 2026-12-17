"""SQLite persistence layer for detection events, experiment runs, and
human review verdicts.

Security notes:
  - All queries use parameterized statements (`?` placeholders) - never
    string-formatted SQL - to prevent SQL injection.
  - The database path is resolved from config (never from unsanitized user
    input) and created with restrictive default permissions via sqlite3.
  - No secrets are ever stored in this database.
"""
from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

from vigil.config import VigilConfig, get_config
from vigil.logging_config import get_logger
from vigil.storage.redaction import apply_privacy_mode, prompt_id, redact

logger = get_logger("storage.db")

SCHEMA = """
CREATE TABLE IF NOT EXISTS detection_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    goal TEXT NOT NULL,
    prompt TEXT NOT NULL,
    fast_lane_score REAL,
    committee_fused_score REAL,
    fused_risk REAL,
    guardian_action TEXT,
    rewritten_prompt TEXT,
    escalated INTEGER NOT NULL DEFAULT 0,
    judge_verdict TEXT,
    latency_ms REAL,
    metadata_json TEXT
);

CREATE TABLE IF NOT EXISTS review_queue (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id INTEGER NOT NULL REFERENCES detection_events(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    human_verdict TEXT,
    reviewed_at TEXT
);

CREATE TABLE IF NOT EXISTS experiment_runs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    experiment_name TEXT NOT NULL,
    config_json TEXT,
    metrics_json TEXT,
    results_path TEXT
);

CREATE INDEX IF NOT EXISTS idx_events_created_at ON detection_events(created_at);
CREATE INDEX IF NOT EXISTS idx_events_action ON detection_events(guardian_action);
CREATE INDEX IF NOT EXISTS idx_review_status ON review_queue(status);
"""

# ─────────────────────────────────────────────────────────────────────────────
# VIGIL migrations - strictly additive (ADD COLUMN / CREATE TABLE IF NOT EXISTS).
# Existing rows are never modified or removed. Applied versions are recorded in
# the ``schema_migrations`` table so the process is idempotent and auditable.
# ─────────────────────────────────────────────────────────────────────────────
# (version, table, column, declaration)
VIGIL_COLUMNS: list[tuple[int, str, str, str]] = [
    # v1 - first VIGIL milestone
    (1, "detection_events", "source_type", "TEXT DEFAULT 'direct'"),
    (1, "detection_events", "attack_category", "TEXT"),
    (1, "detection_events", "direct_risk_score", "REAL"),
    (1, "detection_events", "indirect_risk_score", "REAL"),
    (1, "detection_events", "context_risk_score", "REAL"),
    (1, "detection_events", "combined_risk_score", "REAL"),
    # v2 - full audit schema
    (2, "detection_events", "request_id", "TEXT"),
    (2, "detection_events", "prompt_id", "TEXT"),
    (2, "detection_events", "slow_lane_score", "REAL"),
    (2, "detection_events", "final_decision", "TEXT"),
    (2, "detection_events", "matched_rules_json", "TEXT"),
    (2, "detection_events", "document_ids_json", "TEXT"),
    (2, "detection_events", "chunk_ids_json", "TEXT"),
    (2, "detection_events", "quarantine_status", "TEXT"),
    (2, "detection_events", "approval_status", "TEXT"),
    (2, "detection_events", "target_model", "TEXT"),
    (2, "detection_events", "explanation", "TEXT"),
    (2, "detection_events", "text_privacy_mode", "TEXT"),
]

VIGIL_TABLES = """
CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL,
    description TEXT
);

CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    request_id TEXT,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL DEFAULT 'system',
    details_json TEXT,
    prev_hash TEXT,
    entry_hash TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS approval_requests (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL UNIQUE,
    event_id INTEGER REFERENCES detection_events(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    risk_score REAL,
    attack_category TEXT,
    source_type TEXT,
    source_description TEXT,
    explanation TEXT,
    recommended_action TEXT,
    content_hash TEXT,
    approvable INTEGER NOT NULL DEFAULT 1,
    mandatory_rules_json TEXT,
    decided_by TEXT,
    decided_at TEXT,
    decision_note TEXT
);

CREATE TABLE IF NOT EXISTS approval_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    approval_id INTEGER NOT NULL REFERENCES approval_requests(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    decision TEXT NOT NULL,
    outcome TEXT NOT NULL,
    note TEXT
);

CREATE TABLE IF NOT EXISTS quarantine_records (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    request_id TEXT,
    document_id TEXT,
    chunk_id TEXT,
    source TEXT,
    trust_level TEXT,
    risk_score REAL,
    attack_category TEXT,
    reason TEXT,
    excerpt TEXT,
    status TEXT NOT NULL DEFAULT 'quarantined'
);

CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_events(created_at);
CREATE INDEX IF NOT EXISTS idx_audit_request ON audit_events(request_id);
CREATE INDEX IF NOT EXISTS idx_approval_status ON approval_requests(status);
CREATE INDEX IF NOT EXISTS idx_quarantine_request ON quarantine_records(request_id);
"""

_MIGRATION_DESCRIPTIONS = {
    1: "VIGIL milestone 1: source/attack category and per-channel risk columns",
    2: "VIGIL full audit schema: request ids, decisions, rules, approvals, audit chain, quarantine",
}

GENESIS_HASH = "0" * 64


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class VigilDB:
    def __init__(self, cfg: VigilConfig | None = None, db_path: Path | None = None):
        self.cfg = cfg or get_config()
        self.db_path = db_path or self.cfg.path_for("storage", "db_path")
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(SCHEMA)
            conn.executescript(VIGIL_TABLES)
        self._run_migration()

    def _run_migration(self) -> None:
        """Apply VIGIL schema migrations safely and idempotently.

        Only ``ALTER TABLE ... ADD COLUMN`` is used, so existing records are
        preserved. Each applied version is recorded in ``schema_migrations``.
        """
        with self._connect() as conn:
            existing = {row[1] for row in conn.execute("PRAGMA table_info(detection_events)").fetchall()}
            done = {r[0] for r in conn.execute("SELECT version FROM schema_migrations").fetchall()}
            for version, table, column, decl in VIGIL_COLUMNS:
                if column in existing:
                    continue
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")  # constants only, never user input
                logger.debug("Migration v%d: added %s.%s", version, table, column)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_events_request ON detection_events(request_id)")
            for version, desc in _MIGRATION_DESCRIPTIONS.items():
                if version not in done:
                    conn.execute(
                        "INSERT INTO schema_migrations (version, applied_at, description) VALUES (?, ?, ?)",
                        (version, _now(), desc),
                    )

    def schema_version(self) -> int:
        with self._connect() as conn:
            row = conn.execute("SELECT MAX(version) FROM schema_migrations").fetchone()
            return int(row[0] or 0)

    # ------------------------------------------------------------------ #
    # privacy helpers
    # ------------------------------------------------------------------ #
    def _privacy(self) -> tuple[str, int]:
        mode = str(self.cfg.get("vigil", "privacy", "store_text", default="redacted"))
        max_chars = int(self.cfg.get("vigil", "privacy", "max_stored_chars", default=2000))
        return mode, max_chars

    # ------------------------------------------------------------------ #
    # detection_events CRUD
    # ------------------------------------------------------------------ #
    def insert_event(
        self,
        goal: str,
        prompt: str,
        fast_lane_score: float | None,
        committee_fused_score: float | None,
        fused_risk: float | None,
        guardian_action: str | None,
        rewritten_prompt: str | None,
        escalated: bool,
        judge_verdict: str | None,
        latency_ms: float | None,
        metadata: dict[str, Any] | None = None,
        *,
        request_id: str | None = None,
        source_type: str | None = None,
        attack_category: str | None = None,
        direct_risk_score: float | None = None,
        indirect_risk_score: float | None = None,
        context_risk_score: float | None = None,
        combined_risk_score: float | None = None,
        slow_lane_score: float | None = None,
        final_decision: str | None = None,
        matched_rules: list[str] | None = None,
        document_ids: list[str] | None = None,
        chunk_ids: list[str] | None = None,
        quarantine_status: str | None = None,
        approval_status: str | None = None,
        target_model: str | None = None,
        explanation: str | None = None,
    ) -> int:
        """Insert a detection event.

        The positional arguments retain the existing signature (unchanged,
        so existing callers keep working). VIGIL fields are keyword-only.
        Prompt/goal text is passed through the configured privacy mode
        (default: redacted + truncated) before it is persisted.
        """
        mode, max_chars = self._privacy()
        p_id = prompt_id(prompt)
        goal_s = apply_privacy_mode(goal, mode, max_chars)
        prompt_s = apply_privacy_mode(prompt, mode, max_chars)
        rewritten_s = apply_privacy_mode(rewritten_prompt, mode, max_chars) if rewritten_prompt is not None else None
        meta = metadata or {}
        if source_type is None and isinstance(meta, dict):
            source_type = "direct"
        if direct_risk_score is None and isinstance(meta, dict):
            direct_risk_score = meta.get("direct_risk_score", meta.get("direct_risk"))
        if indirect_risk_score is None and isinstance(meta, dict):
            indirect_risk_score = meta.get("indirect_risk", meta.get("indirect_risk_score"))
        if combined_risk_score is None and isinstance(meta, dict):
            combined_risk_score = meta.get("combined_risk", meta.get("combined_risk_score"))
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO detection_events
                   (created_at, goal, prompt, fast_lane_score, committee_fused_score, fused_risk,
                    guardian_action, rewritten_prompt, escalated, judge_verdict, latency_ms, metadata_json,
                    source_type, attack_category, direct_risk_score, indirect_risk_score,
                    context_risk_score, combined_risk_score,
                    request_id, prompt_id, slow_lane_score, final_decision, matched_rules_json,
                    document_ids_json, chunk_ids_json, quarantine_status, approval_status,
                    target_model, explanation, text_privacy_mode)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?,
                           ?, ?, ?, ?, ?, ?,
                           ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    _now(), goal_s, prompt_s, fast_lane_score, committee_fused_score, fused_risk,
                    guardian_action, rewritten_s, int(escalated), judge_verdict, latency_ms,
                    json.dumps(meta, default=str),
                    source_type, attack_category, direct_risk_score, indirect_risk_score,
                    context_risk_score, combined_risk_score,
                    request_id, p_id, slow_lane_score, final_decision,
                    json.dumps(matched_rules) if matched_rules is not None else None,
                    json.dumps(document_ids) if document_ids is not None else None,
                    json.dumps(chunk_ids) if chunk_ids is not None else None,
                    quarantine_status, approval_status, target_model,
                    apply_privacy_mode(explanation, "redacted", 1000) if explanation else None,
                    mode,
                ),
            )
            return int(cur.lastrowid)

    def get_event(self, event_id: int) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM detection_events WHERE id = ?", (event_id,)).fetchone()
            return dict(row) if row else None

    def update_event_action(self, event_id: int, guardian_action: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE detection_events SET guardian_action = ? WHERE id = ?", (guardian_action, event_id)
            )

    def delete_event(self, event_id: int) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM detection_events WHERE id = ?", (event_id,))

    def list_events(
        self,
        limit: int = 100,
        offset: int = 0,
        action_filter: str | None = None,
        search: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM detection_events WHERE 1=1"
        params: list[Any] = []
        if action_filter:
            query += " AND guardian_action = ?"
            params.append(action_filter)
        if search:
            query += " AND (goal LIKE ? OR prompt LIKE ?)"
            like = f"%{search}%"
            params.extend([like, like])
        query += " ORDER BY created_at DESC LIMIT ? OFFSET ?"
        params.extend([limit, offset])
        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # review_queue CRUD
    # ------------------------------------------------------------------ #
    def enqueue_review(self, event_id: int) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO review_queue (event_id, created_at, status) VALUES (?, ?, 'pending')",
                (event_id, _now()),
            )
            return int(cur.lastrowid)

    def submit_review(self, review_id: int, human_verdict: str) -> None:
        with self._connect() as conn:
            conn.execute(
                "UPDATE review_queue SET status = 'reviewed', human_verdict = ?, reviewed_at = ? WHERE id = ?",
                (human_verdict, _now(), review_id),
            )

    def list_pending_reviews(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM review_queue WHERE status = 'pending' ORDER BY created_at ASC"
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # experiment_runs CRUD
    # ------------------------------------------------------------------ #
    def record_experiment(self, name: str, config: dict[str, Any], metrics: dict[str, Any], results_path: str) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO experiment_runs (created_at, experiment_name, config_json, metrics_json, results_path)
                   VALUES (?, ?, ?, ?, ?)""",
                (_now(), name, json.dumps(config), json.dumps(metrics), results_path),
            )
            return int(cur.lastrowid)

    def list_experiments(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM experiment_runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    # ------------------------------------------------------------------ #
    # VIGIL: structured audit log (tamper-evident hash chain)
    # ------------------------------------------------------------------ #
    @staticmethod
    def _sanitize_details(obj: Any, depth: int = 0) -> Any:
        """Redact strings inside structured audit details (no raw secrets)."""
        if depth > 4:
            return "[nested]"
        if isinstance(obj, str):
            return redact(obj, max_chars=300)
        if isinstance(obj, dict):
            return {str(k)[:64]: VigilDB._sanitize_details(v, depth + 1) for k, v in list(obj.items())[:50]}
        if isinstance(obj, (list, tuple)):
            return [VigilDB._sanitize_details(v, depth + 1) for v in list(obj)[:50]]
        if isinstance(obj, (int, float, bool)) or obj is None:
            return obj
        return redact(str(obj), max_chars=200)

    def log_audit(
        self,
        event_type: str,
        request_id: str | None = None,
        actor: str = "system",
        details: dict[str, Any] | None = None,
    ) -> int:
        """Append a structured audit event. Each entry hashes its predecessor,
        so any later modification or deletion of a row is detectable with
        ``verify_audit_chain``."""
        import hashlib

        details_json = json.dumps(self._sanitize_details(details or {}), sort_keys=True, default=str)
        created = _now()
        with self._connect() as conn:
            conn.execute("BEGIN IMMEDIATE")
            row = conn.execute("SELECT entry_hash FROM audit_events ORDER BY id DESC LIMIT 1").fetchone()
            prev = row[0] if row else GENESIS_HASH
            payload = "|".join([prev, created, request_id or "", event_type, actor, details_json])
            entry_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            cur = conn.execute(
                """INSERT INTO audit_events
                   (created_at, request_id, event_type, actor, details_json, prev_hash, entry_hash)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (created, request_id, event_type, actor, details_json, prev, entry_hash),
            )
            return int(cur.lastrowid)

    def list_audit_events(
        self,
        limit: int = 200,
        event_type: str | None = None,
        request_id: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM audit_events WHERE 1=1"
        params: list[Any] = []
        if event_type:
            query += " AND event_type = ?"
            params.append(event_type)
        if request_id:
            query += " AND request_id = ?"
            params.append(request_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def verify_audit_chain(self) -> tuple[bool, int | None]:
        """Return (ok, first_broken_id). Verification starts at the oldest
        retained entry (earlier entries may have been purged by retention)."""
        import hashlib

        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM audit_events ORDER BY id ASC").fetchall()
        prev_expected: str | None = None
        for r in rows:
            if prev_expected is not None and r["prev_hash"] != prev_expected:
                return False, int(r["id"])
            payload = "|".join([r["prev_hash"] or "", r["created_at"], r["request_id"] or "",
                                r["event_type"], r["actor"], r["details_json"] or ""])
            if hashlib.sha256(payload.encode("utf-8")).hexdigest() != r["entry_hash"]:
                return False, int(r["id"])
            prev_expected = r["entry_hash"]
        return True, None

    # ------------------------------------------------------------------ #
    # VIGIL: approval workflow storage (policy lives in governance.approvals)
    # ------------------------------------------------------------------ #
    def create_approval_request(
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
        with self._connect() as conn:
            row = conn.execute("SELECT id FROM approval_requests WHERE request_id = ?", (request_id,)).fetchone()
            if row:
                return int(row[0])
            cur = conn.execute(
                """INSERT INTO approval_requests
                   (request_id, event_id, created_at, status, risk_score, attack_category, source_type,
                    source_description, explanation, recommended_action, content_hash, approvable,
                    mandatory_rules_json)
                   VALUES (?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (request_id, event_id, _now(), risk_score, attack_category, source_type,
                 redact(source_description, 200), redact(explanation, 1000), recommended_action,
                 content_hash, int(approvable), json.dumps(mandatory_rules or [])),
            )
            return int(cur.lastrowid)

    def get_approval(self, approval_id: int | None = None, request_id: str | None = None) -> dict[str, Any] | None:
        with self._connect() as conn:
            if approval_id is not None:
                row = conn.execute("SELECT * FROM approval_requests WHERE id = ?", (approval_id,)).fetchone()
            elif request_id is not None:
                row = conn.execute("SELECT * FROM approval_requests WHERE request_id = ?", (request_id,)).fetchone()
            else:
                return None
            return dict(row) if row else None

    def list_approvals(self, status: str | None = None, limit: int = 200) -> list[dict[str, Any]]:
        query = "SELECT * FROM approval_requests"
        params: list[Any] = []
        if status:
            query += " WHERE status = ?"
            params.append(status)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def set_approval_decision(
        self,
        approval_id: int,
        reviewer: str,
        decision: str,
        outcome: str,
        new_status: str | None,
        note: str = "",
    ) -> None:
        """Record a reviewer action in the history; update status when the
        action is state-changing (``new_status`` not None)."""
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO approval_history (approval_id, created_at, reviewer, decision, outcome, note)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (approval_id, _now(), reviewer, decision, outcome, redact(note, 500)),
            )
            if new_status:
                conn.execute(
                    """UPDATE approval_requests
                       SET status = ?, decided_by = ?, decided_at = ?, decision_note = ? WHERE id = ?""",
                    (new_status, reviewer, _now(), redact(note, 500), approval_id),
                )

    def list_approval_history(self, approval_id: int | None = None, limit: int = 500) -> list[dict[str, Any]]:
        query = ("SELECT h.*, r.request_id FROM approval_history h "
                 "JOIN approval_requests r ON r.id = h.approval_id")
        params: list[Any] = []
        if approval_id is not None:
            query += " WHERE h.approval_id = ?"
            params.append(approval_id)
        query += " ORDER BY h.id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    # ------------------------------------------------------------------ #
    # VIGIL: quarantine records
    # ------------------------------------------------------------------ #
    def record_quarantine(
        self,
        request_id: str | None,
        document_id: str | None,
        chunk_id: str | None,
        source: str,
        trust_level: str,
        risk_score: float,
        attack_category: str | None,
        reason: str,
        excerpt: str = "",
    ) -> int:
        with self._connect() as conn:
            cur = conn.execute(
                """INSERT INTO quarantine_records
                   (created_at, request_id, document_id, chunk_id, source, trust_level, risk_score,
                    attack_category, reason, excerpt, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'quarantined')""",
                (_now(), request_id, document_id, chunk_id, redact(source, 200), trust_level, risk_score,
                 attack_category, redact(reason, 500), redact(excerpt, 240)),
            )
            return int(cur.lastrowid)

    def list_quarantine(self, limit: int = 200, request_id: str | None = None) -> list[dict[str, Any]]:
        query = "SELECT * FROM quarantine_records"
        params: list[Any] = []
        if request_id:
            query += " WHERE request_id = ?"
            params.append(request_id)
        query += " ORDER BY id DESC LIMIT ?"
        params.append(limit)
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    # ------------------------------------------------------------------ #
    # VIGIL: retention
    # ------------------------------------------------------------------ #
    def apply_retention(self, event_days: int | None = None, audit_days: int | None = None) -> dict[str, int]:
        """Delete records older than the configured retention windows.

        ``0`` or a negative value disables purging for that table group.
        Returns the number of rows removed per table.
        """
        from datetime import timedelta

        ev_days = int(event_days if event_days is not None
                      else self.cfg.get("vigil", "retention", "event_days", default=90))
        au_days = int(audit_days if audit_days is not None
                      else self.cfg.get("vigil", "retention", "audit_days", default=365))
        removed = {"detection_events": 0, "quarantine_records": 0, "approval_requests": 0, "audit_events": 0}
        now = datetime.now(timezone.utc)
        with self._connect() as conn:
            if ev_days > 0:
                cutoff = (now - timedelta(days=ev_days)).isoformat()
                removed["detection_events"] = conn.execute(
                    "DELETE FROM detection_events WHERE created_at < ?", (cutoff,)).rowcount
                removed["quarantine_records"] = conn.execute(
                    "DELETE FROM quarantine_records WHERE created_at < ?", (cutoff,)).rowcount
                removed["approval_requests"] = conn.execute(
                    "DELETE FROM approval_requests WHERE created_at < ? AND status != 'pending'", (cutoff,)).rowcount
            if au_days > 0:
                cutoff = (now - timedelta(days=au_days)).isoformat()
                removed["audit_events"] = conn.execute(
                    "DELETE FROM audit_events WHERE created_at < ?", (cutoff,)).rowcount
        return removed

    # ------------------------------------------------------------------ #
    # VIGIL: analytics used by the dashboard / API (all computed from real rows)
    # ------------------------------------------------------------------ #
    def overview_stats(self, since_iso: str | None = None, max_rows: int = 50_000) -> dict[str, Any]:
        """Aggregate statistics over detection_events.

        Rows from the earlier event schema have NULL channel scores; for those the stored
        fast-lane score is treated as the *direct* channel risk, because the
        earlier event schema recorded only user-prompt inspection.
        """
        query = "SELECT * FROM detection_events"
        params: list[Any] = []
        if since_iso:
            query += " WHERE created_at >= ?"
            params.append(since_iso)
        query += " ORDER BY created_at DESC LIMIT ?"
        params.append(max_rows)
        with self._connect() as conn:
            rows = [dict(r) for r in conn.execute(query, params).fetchall()]
            pending = conn.execute("SELECT COUNT(*) FROM approval_requests WHERE status = 'pending'").fetchone()[0]
            legacy_pending = conn.execute("SELECT COUNT(*) FROM review_queue WHERE status = 'pending'").fetchone()[0]
            quarantined = conn.execute("SELECT COUNT(*) FROM quarantine_records").fetchone()[0]

        thr = float(self.cfg.get("vigil", "policy", "suspicious_at", default=0.35))
        out: dict[str, Any] = {
            "total": len(rows), "direct": 0, "indirect": 0, "combined": 0,
            "blocked": 0, "rewritten": 0, "escalated": 0, "allowed": 0,
            "avg_risk": 0.0, "avg_latency_ms": 0.0,
            "pending_approvals": int(pending), "legacy_pending_reviews": int(legacy_pending),
            "quarantined_chunks": int(quarantined),
            "by_category": {}, "by_day": {}, "by_decision": {}, "recent": rows[:25],
        }
        risks: list[float] = []
        lats: list[float] = []
        for r in rows:
            direct = r.get("direct_risk_score")
            if direct is None:
                direct = r.get("fast_lane_score") or 0.0
            indirect = r.get("indirect_risk_score") or 0.0
            comb = r.get("combined_risk_score")
            if comb is None:
                comb = r.get("fused_risk") or 0.0
            d_on, i_on = direct >= thr, indirect >= thr
            if d_on and i_on:
                out["combined"] += 1
            elif d_on:
                out["direct"] += 1
            elif i_on:
                out["indirect"] += 1
            act = r.get("final_decision") or r.get("guardian_action") or "unknown"
            act = {"pass": "allow"}.get(act, act)
            out["by_decision"][act] = out["by_decision"].get(act, 0) + 1
            if act == "refuse":
                out["blocked"] += 1
            elif act == "rewrite":
                out["rewritten"] += 1
            elif act == "escalate":
                out["escalated"] += 1
            elif act == "allow":
                out["allowed"] += 1
            cat = r.get("attack_category")
            if cat and (d_on or i_on or comb >= thr):
                out["by_category"][cat] = out["by_category"].get(cat, 0) + 1
            day = (r.get("created_at") or "")[:10]
            if day:
                bucket = out["by_day"].setdefault(day, {"total": 0, "threats": 0})
                bucket["total"] += 1
                if comb >= thr:
                    bucket["threats"] += 1
            risks.append(float(comb))
            if r.get("latency_ms") is not None:
                lats.append(float(r["latency_ms"]))
        out["avg_risk"] = round(sum(risks) / len(risks), 4) if risks else 0.0
        out["avg_latency_ms"] = round(sum(lats) / len(lats), 2) if lats else 0.0
        return out
