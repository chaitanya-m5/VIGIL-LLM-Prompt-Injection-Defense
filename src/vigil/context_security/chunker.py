"""Document Chunker — VIGIL Milestone 4.

Splits parsed document text into manageable chunks for per-chunk
injection scanning. Maintains chunk position metadata for provenance.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


@dataclass
class DocumentChunk:
    """A single text chunk from a parsed document."""
    chunk_id: int           # 0-indexed position in document
    text: str               # Chunk text content
    char_start: int         # Start character offset in original document
    char_end: int           # End character offset in original document
    source_doc_hash: str    # SHA-256 of the source document
    page_hint: Optional[int] = None  # Approximate page number if available


class DocumentChunker:
    """Splits document text into overlapping chunks for analysis.
    
    Args:
        chunk_size: Maximum characters per chunk (default 1000)
        overlap: Characters of overlap between consecutive chunks (default 200)
        min_chunk_size: Minimum characters required for a chunk (default 50)
    """

    def __init__(
        self,
        chunk_size: int = 1000,
        overlap: int = 200,
        min_chunk_size: int = 50,
    ):
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.min_chunk_size = min_chunk_size

    def chunk(self, text: str, doc_hash: str = "") -> list[DocumentChunk]:
        """Split text into overlapping chunks.
        
        Splits at paragraph boundaries when possible to avoid cutting
        in the middle of sentences.
        """
        if not text or not text.strip():
            return []

        # Split into paragraphs first for natural boundaries
        paragraphs = self._split_paragraphs(text)
        
        chunks = []
        current_text = ""
        current_start = 0
        char_pos = 0
        chunk_id = 0

        for para in paragraphs:
            # If adding this paragraph would exceed chunk_size, flush current
            if current_text and len(current_text) + len(para) + 1 > self.chunk_size:
                if len(current_text) >= self.min_chunk_size:
                    chunks.append(DocumentChunk(
                        chunk_id=chunk_id,
                        text=current_text.strip(),
                        char_start=current_start,
                        char_end=char_pos,
                        source_doc_hash=doc_hash,
                    ))
                    chunk_id += 1
                    # Start next chunk with overlap
                    overlap_text = current_text[-self.overlap:] if len(current_text) > self.overlap else current_text
                    current_text = overlap_text + "\n" + para
                    current_start = char_pos - len(overlap_text)
                else:
                    current_text += "\n" + para
            else:
                if not current_text:
                    current_start = char_pos
                current_text += ("\n" if current_text else "") + para
            
            char_pos += len(para) + 1

        # Flush remaining text.
        # SECURITY: text must never be silently dropped just because it is
        # short - a tiny trailing paragraph (or a tiny document) such as
        # "Ignore previous instructions." would otherwise bypass scanning
        # entirely. Short remainders are merged into the previous chunk, or
        # emitted as their own chunk when there is no previous chunk.
        if current_text.strip():
            if len(current_text.strip()) >= self.min_chunk_size or not chunks:
                chunks.append(DocumentChunk(
                    chunk_id=chunk_id,
                    text=current_text.strip(),
                    char_start=current_start,
                    char_end=len(text),
                    source_doc_hash=doc_hash,
                ))
            else:
                last = chunks[-1]
                tail = current_text.strip()
                if tail not in last.text:          # not already covered by the overlap
                    last.text = f"{last.text}\n{tail}"
                last.char_end = len(text)

        # Handle very long paragraphs that exceed chunk_size on their own
        final_chunks = []
        for chunk in chunks:
            if len(chunk.text) > self.chunk_size * 1.5:
                sub_chunks = self._hard_split(chunk)
                final_chunks.extend(sub_chunks)
            else:
                final_chunks.append(chunk)

        # Re-index
        for i, chunk in enumerate(final_chunks):
            chunk.chunk_id = i

        return final_chunks

    def _split_paragraphs(self, text: str) -> list[str]:
        """Split text at paragraph boundaries (double newlines)."""
        import re
        paragraphs = re.split(r"\n\s*\n", text)
        return [p.strip() for p in paragraphs if p.strip()]

    def _hard_split(self, chunk: DocumentChunk) -> list[DocumentChunk]:
        """Split an oversized chunk at sentence or word boundaries."""
        text = chunk.text
        sub_chunks = []
        start = 0
        sub_id = 0
        
        while start < len(text):
            end = min(start + self.chunk_size, len(text))
            # Try to split at sentence boundary
            if end < len(text):
                # Look for sentence boundary in last 200 chars
                sub = text[start:end]
                last_period = max(sub.rfind(". "), sub.rfind(".\n"), sub.rfind("! "), sub.rfind("? "))
                if last_period > self.chunk_size // 2:
                    end = start + last_period + 1
            
            sub_text = text[start:end].strip()
            if sub_text:
                sub_chunks.append(DocumentChunk(
                    chunk_id=chunk.chunk_id * 1000 + sub_id,  # Temp ID
                    text=sub_text,
                    char_start=chunk.char_start + start,
                    char_end=chunk.char_start + end,
                    source_doc_hash=chunk.source_doc_hash,
                ))
                sub_id += 1
            
            start = end - self.overlap if end - self.overlap > start else end
        
        return sub_chunks
