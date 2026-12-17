"""Tests for provenance tracking — VIGIL Milestone 4."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from vigil.context_security.provenance import ProvenanceRecord, ProvenanceTracker


class TestProvenanceRecord:
    def test_from_file(self):
        rec = ProvenanceRecord.from_file("abc123hash", "report.pdf", trust_level="UNTRUSTED")
        assert rec.source_id == "abc123hash"
        assert rec.source_type == "file"
        assert rec.trust_level == "UNTRUSTED"
        assert rec.filename == "report.pdf"
        assert "report.pdf" in rec.description
        assert rec.timestamp  # Non-empty

    def test_from_url(self):
        rec = ProvenanceRecord.from_url("https://example.com/data.json", trust_level="EXTERNAL")
        assert rec.source_type == "url"
        assert rec.trust_level == "EXTERNAL"
        assert rec.url == "https://example.com/data.json"

    def test_chunk_record(self):
        parent = ProvenanceRecord.from_file("parent_hash", "doc.txt", trust_level="UNTRUSTED")
        chunk = ProvenanceRecord.chunk_record(parent, chunk_index=5)
        assert chunk.parent_source_id == parent.source_id
        assert chunk.chunk_index == 5
        assert chunk.trust_level == parent.trust_level
        assert ":chunk:5" in chunk.source_id

    def test_to_dict_has_required_keys(self):
        rec = ProvenanceRecord.from_file("hash123", "test.pdf")
        d = rec.to_dict()
        required_keys = ["source_id", "source_type", "trust_level", "timestamp", "filename"]
        for key in required_keys:
            assert key in d, f"Missing key: {key}"


class TestProvenanceTracker:
    def test_register_and_retrieve(self):
        tracker = ProvenanceTracker()
        rec = ProvenanceRecord.from_file("hash_xyz", "data.pdf", trust_level="EXTERNAL")
        tracker.register(rec)
        retrieved = tracker.get("hash_xyz")
        assert retrieved is not None
        assert retrieved.filename == "data.pdf"

    def test_missing_source_returns_none(self):
        tracker = ProvenanceTracker()
        result = tracker.get("nonexistent_hash")
        assert result is None

    def test_create_chunk_records(self):
        tracker = ProvenanceTracker()
        parent = ProvenanceRecord.from_file("parent_hash", "big_doc.pdf", trust_level="UNTRUSTED")
        tracker.register(parent)
        chunk_records = tracker.create_chunk_records(parent, num_chunks=5)
        assert len(chunk_records) == 5
        for i, cr in enumerate(chunk_records):
            assert cr.chunk_index == i
            assert cr.parent_source_id == parent.source_id
            assert tracker.get(cr.source_id) is not None

    def test_infer_trust_user_upload(self):
        tracker = ProvenanceTracker()
        trust = tracker.infer_trust_level("user_upload")
        assert trust == "UNTRUSTED"

    def test_infer_trust_url(self):
        tracker = ProvenanceTracker()
        trust = tracker.infer_trust_level("url")
        assert trust == "EXTERNAL"

    def test_infer_trust_internal(self):
        tracker = ProvenanceTracker()
        trust = tracker.infer_trust_level("internal")
        assert trust == "INTERNAL"
