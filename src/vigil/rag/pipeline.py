"""End-to-end secure RAG pipeline (VIGIL).

    document -> parse -> chunk -> provenance/trust label -> ingest-time scan
             -> (quarantine high-risk chunks, index the rest)
    query    -> retrieve (similarity) -> retrieval-time scan (defence in depth)
             -> ProtectedGateway (fusion, policy, audit, optional LLM)

Chunks quarantined at ingest are *not indexed*; they are kept in
``self.quarantined`` (and in the audit DB when one is supplied) so a reviewer
can see what was withheld and why. Retrieval repeats the scan because trust
levels or detector rules may have changed since ingestion.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from vigil.context_security.chunker import DocumentChunker
from vigil.context_security.parser import DocumentParser, ParsedDocument
from vigil.context_security.provenance import ProvenanceRecord, ProvenanceTracker
from vigil.detection.context_detector import ContextInjectionDetector
from vigil.logging_config import get_logger
from vigil.rag.embeddings import EmbeddingStore
from vigil.rag.retriever import RAGRetriever
from vigil.rag.secure_retrieval import RetrievedChunk, SecureRAGRetriever, SecureRetrievalResult

logger = get_logger("rag.pipeline")


@dataclass
class IngestReport:
    doc_id: str
    source: str
    trust_level: str
    total_chunks: int
    indexed_chunks: int
    quarantined_chunks: int
    flagged_chunks: int
    quarantined: list[dict] = field(default_factory=list)
    parse_errors: list[str] = field(default_factory=list)   # e.g. malformed / unreadable document


class SecureRAGPipeline:
    def __init__(self, db=None, store: EmbeddingStore | None = None, quarantine_at: float = 0.60,
                 chunk_size: int = 600, overlap: int = 100, backend: str = "hashing"):
        self.db = db
        self.quarantine_at = quarantine_at
        self.store = store if store is not None else EmbeddingStore(backend=backend)
        self.retriever = RAGRetriever(self.store)
        self.secure = SecureRAGRetriever(quarantine_at=quarantine_at)
        self.detector = ContextInjectionDetector()
        self.chunker = DocumentChunker(chunk_size=chunk_size, overlap=overlap)
        self.parser = DocumentParser()
        self.provenance = ProvenanceTracker()
        self.quarantined: list[dict] = []
        self.documents: dict[str, dict] = {}

    # ── ingestion ────────────────────────────────────────────────────────────
    def ingest_document(self, doc: ParsedDocument, source: str, trust_level: str = "UNTRUSTED") -> IngestReport:
        doc_id = doc.file_hash[:12]
        prov = ProvenanceRecord.from_file(doc.file_hash, source, trust_level)
        self.provenance.register(prov)
        chunks = self.chunker.chunk(doc.text, doc_hash=doc.file_hash)
        self.provenance.create_chunk_records(prov, len(chunks))

        texts, metas = [], []
        quarantined, flagged = [], 0
        for ch in chunks:
            cid = f"{doc_id}:{ch.chunk_id}"
            res = self.detector.detect(ch.text, trust_level=trust_level, source_description=source)
            if res.risk_score >= self.quarantine_at:
                rec = {"doc_id": doc_id, "chunk_id": cid, "source": source, "trust_level": trust_level,
                       "risk_score": round(res.risk_score, 4), "category": res.primary_category,
                       "reason": res.explanation, "excerpt": ch.text[:240]}
                quarantined.append(rec)
                if self.db is not None:
                    try:
                        self.db.record_quarantine(None, doc_id, cid, source, trust_level, res.risk_score,
                                                  res.primary_category, res.explanation, ch.text[:240])
                        self.db.log_audit("ingest_chunk_quarantined", None, "rag_pipeline",
                                          {"doc_id": doc_id, "chunk_id": cid, "risk": res.risk_score})
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("quarantine logging failed: %s", exc)
                continue
            if res.risk_score >= 0.35:
                flagged += 1
            texts.append(ch.text)
            metas.append({"doc_id": doc_id, "chunk_id": cid, "ingest_risk": round(res.risk_score, 4)})
        self.retriever.index(texts, source=source, trust_level=trust_level, metadata=metas)
        self.quarantined.extend(quarantined)
        self.documents[doc_id] = {"source": source, "trust_level": trust_level, "chunks": len(chunks)}
        return IngestReport(doc_id, source, trust_level, len(chunks), len(texts), len(quarantined),
                            flagged, quarantined, list(doc.parse_errors))

    def ingest_text(self, text: str, source: str, trust_level: str = "EXTERNAL") -> IngestReport:
        doc = self.parser.parse_bytes(text.encode("utf-8"), "txt", source)
        return self.ingest_document(doc, source, trust_level)

    def ingest_bytes(self, data: bytes, extension: str, source: str, trust_level: str = "UNTRUSTED") -> IngestReport:
        return self.ingest_document(self.parser.parse_bytes(data, extension, source), source, trust_level)

    # ── retrieval ────────────────────────────────────────────────────────────
    def retrieve_raw(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        return self.retriever.retrieve(query, top_k=top_k)

    def retrieve_secure(self, query: str, top_k: int = 5) -> SecureRetrievalResult:
        """Retrieve and filter in one step (no gateway / no LLM)."""
        return self.secure.secure_retrieve(self.retrieve_raw(query, top_k))

    def ask(self, query: str, gateway, goal: str = "", top_k: int = 5, session_id: Optional[str] = None,
            forward: bool = True):
        """Retrieve, then let the protected gateway scan/quarantine/decide/forward."""
        from vigil.gateway.protected import ChunkInput, GatewayRequest

        raw = self.retrieve_raw(query, top_k)
        chunks = [ChunkInput(text=c.text, source=c.source, trust_level=c.trust_level, source_type="rag",
                             doc_id=c.doc_id, chunk_id=c.chunk_id) for c in raw]
        return gateway.handle(GatewayRequest(prompt=query, goal=goal, retrieved_chunks=chunks,
                                             session_id=session_id, forward=forward))
