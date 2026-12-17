"""Secure RAG Pipeline — VIGIL Milestone 5.

Trust-aware retrieval augmented generation with per-chunk injection scanning.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from vigil.logging_config import get_logger

logger = get_logger("rag.secure_retrieval")


@dataclass
class RetrievedChunk:
    text: str
    source: str
    trust_level: str = "EXTERNAL"
    metadata: dict = field(default_factory=dict)
    doc_id: Optional[str] = None
    chunk_id: Optional[str] = None
    similarity: Optional[float] = None


@dataclass
class SecureRetrievalResult:
    safe_chunks: list[RetrievedChunk]
    quarantined_chunks: list[RetrievedChunk]
    security_report: list[dict]
    overall_risk: float


class SecureRAGRetriever:
    """Wraps a retrieval step with VIGIL injection scanning.
    
    Every retrieved chunk is passed through the ContextInjectionDetector
    before being included in the LLM context. High-risk chunks are quarantined.
    """

    QUARANTINE_THRESHOLD = 0.60
    FLAG_THRESHOLD = 0.35

    def __init__(self, quarantine_at: float | None = None, flag_at: float | None = None):
        from vigil.detection.context_detector import ContextInjectionDetector
        self.detector = ContextInjectionDetector()
        if quarantine_at is not None:
            self.QUARANTINE_THRESHOLD = quarantine_at
        if flag_at is not None:
            self.FLAG_THRESHOLD = flag_at

    def secure_retrieve(
        self,
        chunks: list[RetrievedChunk],
    ) -> SecureRetrievalResult:
        """Filter retrieved chunks through injection detection.
        
        Args:
            chunks: Retrieved text chunks with source metadata.
            
        Returns:
            SecureRetrievalResult with safe/quarantined separation.
        """
        safe_chunks = []
        quarantined_chunks = []
        security_report = []

        for chunk in chunks:
            result = self.detector.detect(
                chunk.text,
                trust_level=chunk.trust_level,
                source_description=chunk.source,
            )

            report_entry = {
                "doc_id": chunk.doc_id,
                "chunk_id": chunk.chunk_id,
                "similarity": chunk.similarity,
                "category": result.primary_category,
                "source": chunk.source,
                "trust_level": chunk.trust_level,
                "risk_score": round(result.risk_score, 4),
                "recommendation": result.recommendation,
                "explanation": result.explanation,
                "suspicious_spans": result.suspicious_spans[:3],
            }

            if result.risk_score >= self.QUARANTINE_THRESHOLD:
                quarantined_chunks.append(chunk)
                report_entry["action"] = "quarantined"
                report_entry["reason"] = (
                    f"Rejected: injection risk {result.risk_score:.2f} >= quarantine threshold "
                    f"{self.QUARANTINE_THRESHOLD:.2f} ({result.primary_category}); "
                    f"trust level {chunk.trust_level}."
                )
                logger.warning(
                    "RAG chunk quarantined (risk=%.3f, source=%s): %s",
                    result.risk_score, chunk.source, chunk.text[:80],
                )
            else:
                safe_chunks.append(chunk)
                report_entry["action"] = "allowed" if result.risk_score < self.FLAG_THRESHOLD else "flagged_allowed"
                report_entry["reason"] = (
                    f"Allowed: risk {result.risk_score:.2f} below quarantine threshold "
                    f"{self.QUARANTINE_THRESHOLD:.2f}."
                    + (" Flagged for review (above flag threshold)." if result.risk_score >= self.FLAG_THRESHOLD else "")
                )

            security_report.append(report_entry)

        overall_risk = max(
            (r["risk_score"] for r in security_report), default=0.0
        )

        return SecureRetrievalResult(
            safe_chunks=safe_chunks,
            quarantined_chunks=quarantined_chunks,
            security_report=security_report,
            overall_risk=overall_risk,
        )

    def build_safe_context(self, result: SecureRetrievalResult, separator: str = "\n\n---\n\n") -> str:
        """Build a safe context string from approved chunks only."""
        return separator.join(c.text for c in result.safe_chunks)
