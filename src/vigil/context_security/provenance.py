"""Document Provenance — VIGIL Milestone 4.

Tracks the origin, trust level, and lineage of document content.
Every chunk analyzed by VIGIL has a provenance record so security
decisions can be traced back to their source.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional


TRUST_LEVELS = ["HOSTILE", "UNTRUSTED", "EXTERNAL", "INTERNAL", "TRUSTED"]


@dataclass
class ProvenanceRecord:
    """Provenance metadata for a document or chunk."""
    source_id: str                  # Unique identifier (file hash, URL, etc.)
    source_type: str                # "file", "url", "rag", "api", "user_upload"
    trust_level: str                # One of TRUST_LEVELS
    timestamp: str                  # ISO 8601 UTC timestamp
    filename: Optional[str] = None  # Original filename if applicable
    url: Optional[str] = None       # Source URL if applicable
    description: str = ""           # Human-readable source description
    parent_source_id: Optional[str] = None  # For chunks: parent document ID
    chunk_index: Optional[int] = None       # Chunk position in parent
    tags: list[str] = field(default_factory=list)

    @classmethod
    def from_file(
        cls,
        file_hash: str,
        filename: str,
        trust_level: str = "UNTRUSTED",
    ) -> "ProvenanceRecord":
        return cls(
            source_id=file_hash,
            source_type="file",
            trust_level=trust_level,
            timestamp=datetime.now(timezone.utc).isoformat(),
            filename=filename,
            description=f"Uploaded file: {filename}",
        )

    @classmethod
    def from_url(
        cls,
        url: str,
        trust_level: str = "EXTERNAL",
    ) -> "ProvenanceRecord":
        import hashlib
        url_hash = hashlib.sha256(url.encode()).hexdigest()[:16]
        return cls(
            source_id=url_hash,
            source_type="url",
            trust_level=trust_level,
            timestamp=datetime.now(timezone.utc).isoformat(),
            url=url,
            description=f"Web content from: {url[:100]}",
        )

    @classmethod
    def chunk_record(
        cls,
        parent: "ProvenanceRecord",
        chunk_index: int,
    ) -> "ProvenanceRecord":
        return cls(
            source_id=f"{parent.source_id}:chunk:{chunk_index}",
            source_type=parent.source_type,
            trust_level=parent.trust_level,
            timestamp=parent.timestamp,
            filename=parent.filename,
            url=parent.url,
            description=f"Chunk {chunk_index} from {parent.description}",
            parent_source_id=parent.source_id,
            chunk_index=chunk_index,
        )

    def to_dict(self) -> dict:
        return {
            "source_id": self.source_id,
            "source_type": self.source_type,
            "trust_level": self.trust_level,
            "timestamp": self.timestamp,
            "filename": self.filename,
            "url": self.url,
            "description": self.description,
            "parent_source_id": self.parent_source_id,
            "chunk_index": self.chunk_index,
        }


class ProvenanceTracker:
    """Tracks provenance records for documents and chunks."""

    def __init__(self):
        self._records: dict[str, ProvenanceRecord] = {}

    def register(self, record: ProvenanceRecord) -> None:
        """Register a provenance record."""
        self._records[record.source_id] = record

    def get(self, source_id: str) -> Optional[ProvenanceRecord]:
        """Retrieve a provenance record by source ID."""
        return self._records.get(source_id)

    def create_chunk_records(
        self,
        parent_record: ProvenanceRecord,
        num_chunks: int,
    ) -> list[ProvenanceRecord]:
        """Create and register provenance records for all chunks of a document."""
        chunk_records = []
        for i in range(num_chunks):
            cr = ProvenanceRecord.chunk_record(parent_record, i)
            self.register(cr)
            chunk_records.append(cr)
        return chunk_records

    def infer_trust_level(self, source_type: str, url: str = "") -> str:
        """Infer an appropriate trust level from source characteristics."""
        if source_type == "user_upload":
            return "UNTRUSTED"
        if source_type == "url":
            # Could extend with domain allowlist logic here
            return "EXTERNAL"
        if source_type == "rag":
            return "EXTERNAL"
        if source_type == "file":
            return "UNTRUSTED"  # Files from external users are untrusted by default
        if source_type == "internal":
            return "INTERNAL"
        return "UNTRUSTED"
