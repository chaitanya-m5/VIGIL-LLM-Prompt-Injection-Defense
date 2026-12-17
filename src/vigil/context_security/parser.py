"""Document Parser — VIGIL Milestone 4.

Safely extracts text from PDF, DOCX, and TXT files.

Security guarantees:
  - Never executes embedded scripts, macros, or JavaScript
  - File content is read as bytes and converted to text only
  - No network calls
  - Bounded extraction (max_chars limit prevents memory exhaustion)
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from vigil.logging_config import get_logger

logger = get_logger("context_security.parser")

MAX_CHARS = 500_000   # 500KB of text per document (safety limit)


@dataclass
class ParsedDocument:
    """Result of parsing a document."""
    text: str                           # Full extracted text
    extension: str                      # File extension (pdf, docx, txt)
    char_count: int
    page_count: Optional[int]          # For PDFs
    metadata: dict                      # Document metadata (author, title, etc.)
    file_hash: str                      # SHA-256 of file bytes
    parse_errors: list[str] = field(default_factory=list)
    truncated: bool = False            # True if text was cut at MAX_CHARS


class DocumentParser:
    """Parses documents to plain text for security scanning.
    
    Supported formats: PDF (.pdf), DOCX (.docx), TXT (.txt)
    """

    def parse_path(self, file_path: Path | str) -> ParsedDocument:
        """Parse a document from a file path."""
        file_path = Path(file_path)
        if not file_path.exists():
            raise FileNotFoundError(f"Document not found: {file_path}")
        
        file_bytes = file_path.read_bytes()
        ext = file_path.suffix.lstrip(".").lower()
        return self.parse_bytes(file_bytes, extension=ext, filename=file_path.name)

    def parse_bytes(
        self,
        file_bytes: bytes,
        extension: str,
        filename: str = "",
    ) -> ParsedDocument:
        """Parse a document from bytes."""
        ext = extension.lower().strip(".")
        file_hash = hashlib.sha256(file_bytes).hexdigest()
        
        if ext == "pdf":
            return self._parse_pdf(file_bytes, file_hash)
        elif ext == "docx":
            return self._parse_docx(file_bytes, file_hash)
        elif ext in ("txt", "text", "md", "rst", "csv"):
            return self._parse_text(file_bytes, file_hash, ext)
        else:
            # Try plain text fallback
            logger.warning("Unknown extension '%s'; attempting text decode.", ext)
            return self._parse_text(file_bytes, file_hash, ext)

    def _parse_pdf(self, file_bytes: bytes, file_hash: str) -> ParsedDocument:
        try:
            import fitz  # PyMuPDF
        except ImportError:
            raise ImportError(
                "PyMuPDF (fitz) is required for PDF parsing. "
                "Install with: pip install PyMuPDF"
            )
        
        errors = []
        text_parts = []
        page_count = 0
        metadata = {}
        
        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
            page_count = doc.page_count
            metadata = dict(doc.metadata) if doc.metadata else {}
            
            for page_num in range(page_count):
                try:
                    page = doc[page_num]
                    page_text = page.get_text("text")
                    text_parts.append(page_text)
                except Exception as exc:
                    errors.append(f"Page {page_num} extraction failed: {exc}")
            
            doc.close()
        except Exception as exc:
            errors.append(f"PDF parsing failed: {exc}")
        
        full_text = "\n\n".join(text_parts)
        truncated = len(full_text) > MAX_CHARS
        full_text = full_text[:MAX_CHARS] if truncated else full_text
        
        return ParsedDocument(
            text=full_text,
            extension="pdf",
            char_count=len(full_text),
            page_count=page_count,
            metadata=metadata,
            file_hash=file_hash,
            parse_errors=errors,
            truncated=truncated,
        )

    def _parse_docx(self, file_bytes: bytes, file_hash: str) -> ParsedDocument:
        try:
            import io
            from docx import Document
        except ImportError:
            raise ImportError(
                "python-docx is required for DOCX parsing. "
                "Install with: pip install python-docx"
            )
        
        errors = []
        text_parts = []
        metadata = {}
        
        try:
            doc = Document(io.BytesIO(file_bytes))
            # Extract core properties
            if doc.core_properties:
                props = doc.core_properties
                metadata = {
                    "author": props.author or "",
                    "title": props.title or "",
                    "subject": props.subject or "",
                }
            # Extract paragraphs
            for para in doc.paragraphs:
                if para.text.strip():
                    text_parts.append(para.text)
            # Extract table content
            for table in doc.tables:
                for row in table.rows:
                    row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        text_parts.append(row_text)
        except Exception as exc:
            errors.append(f"DOCX parsing failed: {exc}")
        
        full_text = "\n".join(text_parts)
        truncated = len(full_text) > MAX_CHARS
        full_text = full_text[:MAX_CHARS] if truncated else full_text
        
        return ParsedDocument(
            text=full_text,
            extension="docx",
            char_count=len(full_text),
            page_count=None,
            metadata=metadata,
            file_hash=file_hash,
            parse_errors=errors,
            truncated=truncated,
        )

    def _parse_text(self, file_bytes: bytes, file_hash: str, ext: str) -> ParsedDocument:
        errors = []
        text = ""
        
        for encoding in ("utf-8", "utf-8-sig", "latin-1", "cp1252"):
            try:
                text = file_bytes.decode(encoding)
                break
            except (UnicodeDecodeError, LookupError):
                continue
        else:
            errors.append("Could not decode text with common encodings; using lossy utf-8.")
            text = file_bytes.decode("utf-8", errors="replace")
        
        truncated = len(text) > MAX_CHARS
        text = text[:MAX_CHARS] if truncated else text
        
        return ParsedDocument(
            text=text,
            extension=ext,
            char_count=len(text),
            page_count=None,
            metadata={},
            file_hash=file_hash,
            parse_errors=errors,
            truncated=truncated,
        )
