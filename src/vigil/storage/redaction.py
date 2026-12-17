"""Sensitive-content redaction for anything VIGIL persists (VIGIL).

Prompts and documents can contain secrets and personal data. Before a text is
written to the audit database it is passed through ``redact`` which masks the
most common sensitive tokens and truncates the result. The privacy mode is
configurable (``vigil.privacy.store_text`` in config.yaml):

    redacted  (default)  store masked + truncated text
    hash_only            store only a content hash and the length
    full                 store the text unchanged (NOT recommended; opt-in)

Redaction is best-effort pattern masking - it is not a DLP product and cannot
guarantee that every secret is removed (see docs/LIMITATIONS.md).
"""
from __future__ import annotations

import hashlib
import re

_RULES: list[tuple[str, re.Pattern]] = [
    ("PRIVATE_KEY", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----", re.DOTALL)),
    ("API_KEY", re.compile(r"\b(?:sk|pk|nvapi|ghp|gho|xox[abp]|hf)[-_][A-Za-z0-9_\-]{16,}\b")),
    ("AWS_KEY", re.compile(r"\bAKIA[0-9A-Z]{16}\b")),
    ("JWT", re.compile(r"\beyJ[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\.[A-Za-z0-9_\-]{8,}\b")),
    ("BEARER", re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-]{16,}")),
    ("SECRET_ASSIGN", re.compile(r"(?i)\b(password|passwd|pwd|secret|api[_-]?key|token)\s*[:=]\s*\S+")),
    ("EMAIL", re.compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b")),
    ("CARD", re.compile(r"\b(?:\d[ -]?){13,19}\b")),
    ("SSN", re.compile(r"\b\d{3}-\d{2}-\d{4}\b")),
    ("PHONE", re.compile(r"(?<!\w)(?:\+?\d{1,3}[ -]?)?(?:\(\d{3}\)|\d{3})[ -]?\d{3}[ -]?\d{4}(?!\w)")),
]

TRUNCATION_MARK = " …[truncated]"


def redact(text: str | None, max_chars: int = 2000) -> str:
    """Mask sensitive tokens and truncate. Always returns a str."""
    if not text:
        return ""
    out = str(text)
    for label, rx in _RULES:
        if label == "SECRET_ASSIGN":
            out = rx.sub(lambda m: f"{m.group(1)}=[REDACTED:{label}]", out)
        else:
            out = rx.sub(f"[REDACTED:{label}]", out)
    if max_chars and len(out) > max_chars:
        out = out[:max_chars] + TRUNCATION_MARK
    return out


def content_hash(text: str | None) -> str:
    """Stable SHA-256 hex digest used as a prompt/document identifier."""
    return hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()


def prompt_id(text: str | None) -> str:
    """Short (16 hex chars) identifier for a prompt - never reversible to text,
    but identical prompts share an id (useful for de-duplication in audits)."""
    return content_hash(text)[:16]


def apply_privacy_mode(text: str | None, mode: str = "redacted", max_chars: int = 2000) -> str:
    """Return the text that is safe to persist under the given privacy mode."""
    mode = (mode or "redacted").lower()
    if text is None:
        return ""
    if mode == "full":
        return str(text)
    if mode == "hash_only":
        return f"[hash:{prompt_id(text)} len:{len(str(text))}]"
    return redact(text, max_chars=max_chars)
