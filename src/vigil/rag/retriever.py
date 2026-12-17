"""RAG Retriever — VIGIL Milestone 5.

Cosine-similarity retriever that wraps EmbeddingStore and assigns
trust labels based on the source of retrieved chunks.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from vigil.rag.embeddings import EmbeddingStore, EmbeddingEntry
from vigil.rag.secure_retrieval import RetrievedChunk
from vigil.logging_config import get_logger

logger = get_logger("rag.retriever")


class RAGRetriever:
    """Retrieves semantically similar chunks from an EmbeddingStore.

    Automatically wraps results as RetrievedChunk objects ready for
    SecureRAGRetriever injection scanning.
    """

    def __init__(self, store: EmbeddingStore | None = None):
        # NOTE: ``store or ...`` would discard an *empty* store (it defines __len__ -> falsy).
        self.store = store if store is not None else EmbeddingStore()

    def index(self, texts: list[str], source: str = "", trust_level: str = "EXTERNAL",
              metadata: list[dict] | None = None) -> None:
        """Index a list of text chunks into the store."""
        self.store.add_batch(texts, source=source, trust_level=trust_level, metadata=metadata)
        logger.info("RAGRetriever: indexed %d chunks from '%s' (trust=%s)", len(texts), source, trust_level)

    def retrieve(self, query: str, top_k: int = 5) -> list[RetrievedChunk]:
        """Retrieve top-k semantically similar chunks for a query.

        Returns:
            List of RetrievedChunk objects ready for security scanning.
        """
        entries: list[EmbeddingEntry] = self.store.search(query, top_k=top_k)
        return [
            RetrievedChunk(
                text=entry.text,
                source=entry.source,
                trust_level=entry.trust_level,
                metadata=entry.metadata,
                doc_id=entry.metadata.get("doc_id"),
                chunk_id=entry.metadata.get("chunk_id"),
                similarity=entry.metadata.get("similarity"),
            )
            for entry in entries
        ]

    def __len__(self) -> int:
        return len(self.store)
