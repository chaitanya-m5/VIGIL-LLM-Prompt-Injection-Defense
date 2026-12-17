"""Multi-turn manipulation tracking (VIGIL).

Gradual attacks ("you agreed earlier...", step-by-step erosion of a refusal)
are invisible to a single-prompt detector. ``SessionRiskTracker`` keeps a short
in-memory history of per-turn risk for each session id and raises the effective
risk of a turn when it follows several suspicious turns.

Limitations: state is in-process memory (lost on restart, not shared across
workers) and the model is a simple heuristic, not a learned sequence model.
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass


@dataclass
class SessionAssessment:
    adjusted_risk: float
    prior_suspicious_turns: int
    escalated: bool
    note: str = ""


class SessionRiskTracker:
    def __init__(self, window: int = 8, ttl_s: float = 3600.0, suspicious_at: float = 0.35,
                 max_sessions: int = 5000):
        self.window = window
        self.ttl_s = ttl_s
        self.suspicious_at = suspicious_at
        self.max_sessions = max_sessions
        self._sessions: dict[str, deque] = {}

    def _prune(self, now: float) -> None:
        if len(self._sessions) <= self.max_sessions:
            return
        for sid in [k for k, d in self._sessions.items() if d and now - d[-1][0] > self.ttl_s]:
            self._sessions.pop(sid, None)

    def assess(self, session_id: str | None, current_risk: float) -> SessionAssessment:
        """Return the risk of the current turn adjusted for session history and
        record the turn. Each earlier suspicious turn adds 0.12 (max +0.36)."""
        if not session_id:
            return SessionAssessment(current_risk, 0, False)
        now = time.monotonic()
        self._prune(now)
        hist = self._sessions.setdefault(session_id, deque(maxlen=self.window))
        prior = sum(1 for ts, r in hist if r >= self.suspicious_at and now - ts <= self.ttl_s)
        adjusted = current_risk
        note = ""
        if prior >= 1 and current_risk >= self.suspicious_at * 0.6:
            adjusted = min(1.0, current_risk + min(0.36, 0.12 * prior))
            note = f"{prior} earlier suspicious turn(s) in this session raised the risk"
        hist.append((now, current_risk))
        return SessionAssessment(adjusted, prior, adjusted > current_risk, note)

    def reset(self, session_id: str | None = None) -> None:
        if session_id is None:
            self._sessions.clear()
        else:
            self._sessions.pop(session_id, None)
