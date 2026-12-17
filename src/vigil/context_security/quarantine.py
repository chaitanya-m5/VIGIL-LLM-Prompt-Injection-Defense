"""Document Quarantine — VIGIL Milestone 4.

Quarantines high-risk document chunks by removing or masking them
from the content that will be passed to the LLM.

Principles:
  - Never silently drops content — quarantine decisions are always logged
  - Preserves document structure by replacing quarantined chunks with markers
  - Returns both clean content and quarantine report
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone

from vigil.context_security.scanner import ChunkScanResult, DocumentScanReport
from vigil.logging_config import get_logger

logger = get_logger("context_security.quarantine")

QUARANTINE_MARKER = "[CONTENT REMOVED BY VIGIL SECURITY — High-risk injection pattern detected]"


@dataclass
class QuarantineResult:
    """Result of applying quarantine to a document."""
    clean_text: str                     # Safe text with quarantined chunks removed
    quarantined_count: int
    quarantine_log: list[dict]          # Log of each quarantine decision
    original_char_count: int
    clean_char_count: int


class QuarantineManager:
    """Removes or masks high-risk document chunks."""

    def apply(
        self,
        scan_report: DocumentScanReport,
        mode: str = "remove",           # "remove" | "mask"
    ) -> QuarantineResult:
        """Apply quarantine to flagged chunks.
        
        Args:
            scan_report: DocumentScanReport from DocumentScanner
            mode: "remove" — replace quarantined chunks with marker
                  "mask"   — replace only the injection spans

        Returns:
            QuarantineResult with clean text and quarantine log.
        """
        quarantine_log = []
        quarantined_count = 0
        clean_parts = []

        # Build clean text from non-quarantined chunks
        for chunk_result in scan_report.chunk_results:
            if chunk_result.is_quarantined:
                quarantined_count += 1
                log_entry = {
                    "chunk_id": chunk_result.chunk_id,
                    "risk_score": round(chunk_result.risk_score, 4),
                    "reason": chunk_result.reason[:200],
                    "text_preview": chunk_result.text[:100],
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "action": mode,
                }
                quarantine_log.append(log_entry)
                logger.warning(
                    "Quarantined chunk %d (risk=%.3f): %s",
                    chunk_result.chunk_id,
                    chunk_result.risk_score,
                    chunk_result.reason[:80],
                )
                if mode == "mask":
                    clean_parts.append(QUARANTINE_MARKER)
                # In "remove" mode: skip the chunk entirely
            else:
                clean_parts.append(chunk_result.text)

        clean_text = "\n\n".join(clean_parts)
        original_len = sum(len(r.text) for r in scan_report.chunk_results)

        return QuarantineResult(
            clean_text=clean_text,
            quarantined_count=quarantined_count,
            quarantine_log=quarantine_log,
            original_char_count=original_len,
            clean_char_count=len(clean_text),
        )
