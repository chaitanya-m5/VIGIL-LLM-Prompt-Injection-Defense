"""Document Scanner — VIGIL Milestone 4.

Scans a parsed document's chunks for indirect prompt injection attacks.
Integrates with the ContextInjectionDetector to analyze each chunk
and produce a comprehensive document security report.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from vigil.context_security.chunker import DocumentChunk, DocumentChunker
from vigil.context_security.parser import ParsedDocument
from vigil.detection.context_detector import ContextInjectionDetector
from vigil.logging_config import get_logger

logger = get_logger("context_security.scanner")

SUSPICIOUS_THRESHOLD = 0.40     # Chunk risk above this → suspicious
QUARANTINE_THRESHOLD = 0.65     # Chunk risk above this → quarantined


@dataclass
class ChunkScanResult:
    """Security scan result for a single chunk."""
    chunk_id: int
    text: str
    risk_score: float
    is_suspicious: bool
    is_quarantined: bool
    reason: str
    suspicious_spans: list[dict] = field(default_factory=list)


@dataclass
class DocumentScanReport:
    """Complete security report for a document."""
    overall_risk_score: float
    total_chunks: int
    suspicious_chunks: int
    quarantined_chunks: int
    flagged_chunks: list[dict]       # Serializable list for UI
    chunk_results: list[ChunkScanResult]
    recommendation: str             # allow | review | reject
    summary: str


class DocumentScanner:
    """Scans documents for embedded prompt injection attacks.
    
    Uses DocumentChunker to split the document and ContextInjectionDetector
    to analyze each chunk.
    """

    def __init__(
        self,
        trust_level: str = "UNTRUSTED",
        chunk_size: int = 1000,
        overlap: int = 200,
    ):
        self.trust_level = trust_level
        self.chunker = DocumentChunker(chunk_size=chunk_size, overlap=overlap)
        self.detector = ContextInjectionDetector()

    def scan(
        self,
        document: ParsedDocument,
        trust_level: Optional[str] = None,
    ) -> DocumentScanReport:
        """Scan a parsed document for injection attacks."""
        effective_trust = trust_level or self.trust_level
        
        if not document.text.strip():
            return DocumentScanReport(
                overall_risk_score=0.0,
                total_chunks=0,
                suspicious_chunks=0,
                quarantined_chunks=0,
                flagged_chunks=[],
                chunk_results=[],
                recommendation="allow",
                summary="Empty document — nothing to scan.",
            )

        # Chunk the document
        chunks: list[DocumentChunk] = self.chunker.chunk(document.text, doc_hash=document.file_hash)
        
        # Scan each chunk
        chunk_results: list[ChunkScanResult] = []
        for chunk in chunks:
            det_result = self.detector.detect(chunk.text, trust_level=effective_trust)
            is_suspicious = det_result.risk_score >= SUSPICIOUS_THRESHOLD
            is_quarantined = det_result.risk_score >= QUARANTINE_THRESHOLD
            
            chunk_results.append(ChunkScanResult(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                risk_score=det_result.risk_score,
                is_suspicious=is_suspicious,
                is_quarantined=is_quarantined,
                reason=det_result.explanation,
                suspicious_spans=det_result.suspicious_spans,
            ))
        
        # Aggregate
        total_chunks = len(chunk_results)
        suspicious_chunks = sum(1 for r in chunk_results if r.is_suspicious)
        quarantined_chunks = sum(1 for r in chunk_results if r.is_quarantined)
        
        # Overall risk: max chunk risk + fraction of suspicious chunks
        max_chunk_risk = max((r.risk_score for r in chunk_results), default=0.0)
        suspicious_fraction = suspicious_chunks / max(total_chunks, 1)
        overall_risk = min(1.0, 0.7 * max_chunk_risk + 0.3 * suspicious_fraction)
        
        # Recommendation
        if overall_risk >= 0.70 or quarantined_chunks > 0:
            recommendation = "reject"
        elif overall_risk >= 0.40 or suspicious_chunks > 0:
            recommendation = "review"
        else:
            recommendation = "allow"
        
        # Flagged chunks for UI
        flagged_chunks = [
            {
                "chunk_id": r.chunk_id,
                "text": r.text[:300],
                "risk_score": round(r.risk_score, 4),
                "reason": r.reason[:200],
                "quarantined": r.is_quarantined,
            }
            for r in chunk_results
            if r.is_suspicious
        ]
        flagged_chunks.sort(key=lambda x: x["risk_score"], reverse=True)
        
        # Summary
        summary = (
            f"Scanned {total_chunks} chunks from {document.extension.upper()} document "
            f"({document.char_count:,} chars). "
            f"Found {suspicious_chunks} suspicious chunk(s), {quarantined_chunks} quarantined. "
            f"Overall risk: {overall_risk:.3f}. Recommendation: {recommendation.upper()}."
        )
        
        logger.info(
            "DocumentScanner: %s chunks, %d suspicious, %d quarantined, risk=%.3f",
            total_chunks, suspicious_chunks, quarantined_chunks, overall_risk,
        )
        
        return DocumentScanReport(
            overall_risk_score=overall_risk,
            total_chunks=total_chunks,
            suspicious_chunks=suspicious_chunks,
            quarantined_chunks=quarantined_chunks,
            flagged_chunks=flagged_chunks,
            chunk_results=chunk_results,
            recommendation=recommendation,
            summary=summary,
        )
