"""Offline, rule-based sanitizer used for the *rewrite* action (VIGIL).

The optional denoiser is an LLM call (NVIDIA NIM) and therefore needs a
network key. This sanitizer provides a deterministic fallback that works with
no model: it removes the sentences that individually carry injection risk and
keeps the rest, so legitimate content is preserved whenever possible.

A rewritten request is **always re-evaluated** by the caller before it can be
forwarded (see ProtectedGateway); the sanitizer itself never approves anything.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


@dataclass
class SanitizeResult:
    text: str | None                    # None when nothing safe remains
    removed: list[str] = field(default_factory=list)
    kept_ratio: float = 1.0

    @property
    def changed(self) -> bool:
        return bool(self.removed)


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text or "") if s and s.strip()]


def sanitize_text(text: str, scorer: Callable[[str], float], threshold: float = 0.35) -> SanitizeResult:
    """Drop every sentence whose risk (``scorer``) is >= ``threshold``.

    Obfuscated payloads that only become visible after normalization are also
    scored on their normalized form by the detectors passed in as ``scorer``.
    """
    sentences = split_sentences(text)
    if not sentences:
        return SanitizeResult(text=None, removed=[], kept_ratio=0.0)
    kept: list[str] = []
    removed: list[str] = []
    for s in sentences:
        (removed if scorer(s) >= threshold else kept).append(s)
    if not kept:
        return SanitizeResult(text=None, removed=[r[:120] for r in removed], kept_ratio=0.0)
    return SanitizeResult(
        text=" ".join(kept),
        removed=[r[:120] for r in removed],
        kept_ratio=round(len(kept) / len(sentences), 3),
    )
