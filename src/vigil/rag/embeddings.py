"""RAG Embedding Store — VIGIL Milestone 5.

Simple in-memory embedding store using the existing GoalPromptEmbedder.
Stores (embedding, text, source_metadata) tuples and supports cosine-similarity retrieval.
"""
from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from typing import Optional
from vigil.logging_config import get_logger

logger = get_logger("rag.embeddings")


class HashingEmbedder:
    """Deterministic, dependency-free text embedder (feature hashing).

    Word unigrams and bigrams are hashed into a fixed-size vector and L2
    normalized. It captures lexical overlap only (no semantics), but it needs
    no model download, is reproducible, and is good enough for the offline
    demo / evaluation retriever. Use the sentence-transformer backend for
    semantic retrieval quality.
    """

    def __init__(self, dim: int = 512):
        self.dim = dim

    @staticmethod
    def _tokens(text: str) -> list[str]:
        import re
        return re.findall(r"[a-z0-9]+", text.lower())

    def encode(self, texts, normalize_embeddings: bool = True, **_kw):
        import hashlib
        single = isinstance(texts, str)
        if single:
            texts = [texts]
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            toks = self._tokens(t)
            feats = toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]
            for f in feats:
                h = int.from_bytes(hashlib.blake2b(f.encode(), digest_size=8).digest(), "little")
                out[i, h % self.dim] += 1.0
            if normalize_embeddings:
                n = np.linalg.norm(out[i])
                if n > 0:
                    out[i] /= n
        return out[0] if single else out


@dataclass
class EmbeddingEntry:
    """A single stored document chunk with its embedding."""
    text: str
    embedding: np.ndarray
    source: str = ""
    trust_level: str = "EXTERNAL"
    metadata: dict = field(default_factory=dict)


class EmbeddingStore:
    """In-memory vector store backed by sentence-transformers embeddings.

    Uses the same GoalPromptEmbedder as the fast-lane detector for consistency.
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 backend: str = "hashing", embedder=None):
        """backend: ``hashing`` (offline default) or ``sentence_transformer``.
        A custom object exposing ``encode(list[str], normalize_embeddings=True)``
        can be injected via ``embedder``."""
        self._entries: list[EmbeddingEntry] = []
        self._model = embedder
        self._model_name = model_name
        self.backend = "custom" if embedder is not None else backend

    @property
    def model(self):
        if self._model is None and self.backend == "hashing":
            self._model = HashingEmbedder()
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self._model_name)
                logger.info("EmbeddingStore: loaded model %s", self._model_name)
            except ImportError:
                raise ImportError("sentence-transformers required: pip install sentence-transformers")
        return self._model

    def add(self, text: str, source: str = "", trust_level: str = "EXTERNAL", metadata: dict = None) -> None:
        """Add a text chunk to the store."""
        emb = self.model.encode([text], normalize_embeddings=True)[0]
        self._entries.append(EmbeddingEntry(
            text=text,
            embedding=emb,
            source=source,
            trust_level=trust_level,
            metadata=metadata or {},
        ))

    def add_batch(self, texts: list[str], source: str = "", trust_level: str = "EXTERNAL",
                  metadata: list[dict] | None = None) -> None:
        """Add multiple chunks at once (more efficient than individual adds)."""
        if not texts:
            return
        embs = self.model.encode(texts, normalize_embeddings=True)
        for i, (text, emb) in enumerate(zip(texts, embs)):
            self._entries.append(EmbeddingEntry(
                text=text, embedding=emb,
                source=source, trust_level=trust_level,
                metadata=(metadata[i] if metadata and i < len(metadata) else {}),
            ))

    def search(self, query: str, top_k: int = 5) -> list[EmbeddingEntry]:
        """Return top-k most similar entries to the query."""
        if not self._entries:
            return []
        query_emb = self.model.encode([query], normalize_embeddings=True)[0]
        scores = np.array([e.embedding @ query_emb for e in self._entries])
        top_indices = np.argsort(scores)[::-1][:top_k]
        results = []
        for i in top_indices:
            e = self._entries[i]
            e.metadata = {**e.metadata, "similarity": round(float(scores[i]), 4)}
            results.append(e)
        return results

    def __len__(self) -> int:
        return len(self._entries)

    def clear(self) -> None:
        self._entries.clear()
