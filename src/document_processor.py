"""
Document Processor for ContractIQ
Handles PDF extraction and intelligent legal document sectioning.
"""

import io
import re
import logging
from datetime import datetime
from typing import List, Optional
import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

logger = logging.getLogger(__name__)


class LegalDocumentProcessor:
    """
    Processes legal PDF documents by extracting text and intelligently
    splitting them into clauses and sections for downstream analysis.
    """

    # Patterns that typically indicate a new legal section or clause
    SECTION_PATTERNS = [
        r"^\s*(?:ARTICLE|Article)\s+[IVXLCDM]+[\.\s]",          # Article I, Article II
        r"^\s*(?:SECTION|Section)\s+\d+[\.\s]",                  # Section 1.
        r"^\s*(?:CLAUSE|Clause)\s+\d+[\.\s]",                    # Clause 1.
        r"^\s*\d+\.\s+[A-Z]",                                    # 1. TERM
        r"^\s*\d+\.\d+\s+[A-Z]",                                 # 1.1 Sub-section
        r"^\s*(?:NOW,?\s+THEREFORE|WHEREAS|IN WITNESS WHEREOF)",  # Recital openings
        r"^\s*(?:SCHEDULE|Schedule|ANNEXURE|Annexure|EXHIBIT|Exhibit)\s+",
    ]

    # Known legal clause keyword titles
    KNOWN_CLAUSE_TITLES = [
        "DEFINITIONS", "INTERPRETATION", "SCOPE OF WORK", "SERVICES",
        "PAYMENT", "PAYMENT TERMS", "CONFIDENTIALITY", "NON-DISCLOSURE",
        "INTELLECTUAL PROPERTY", "PROPRIETARY RIGHTS", "TERMINATION",
        "INDEMNIFICATION", "INDEMNITY", "LIABILITY", "LIMITATION OF LIABILITY",
        "NON-COMPETE", "NON-SOLICITATION", "DISPUTE RESOLUTION", "ARBITRATION",
        "FORCE MAJEURE", "GOVERNING LAW", "APPLICABLE LAW", "REPRESENTATIONS",
        "WARRANTIES", "DATA PROTECTION", "PRIVACY", "INSURANCE", "AMENDMENT",
        "MODIFICATION", "ASSIGNMENT", "NOTICES", "MISCELLANEOUS", "GENERAL",
        "ENTIRE AGREEMENT", "SEVERABILITY", "WAIVER", "COUNTERPARTS",
    ]

    def __init__(self) -> None:
        """Initialize the document processor with legal-specific configurations."""
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1500,
            chunk_overlap=300,
            separators=[
                "\n\nArticle", "\n\nSection", "\n\nClause",
                "\n\n", "\n", ". ", " "
            ],
        )

    def extract_text_from_pdf(self, uploaded_file) -> dict:
        """
        Extract text from a PDF file using PyMuPDF (fitz).

        Args:
            uploaded_file: Streamlit UploadedFile or file-like object.

        Returns:
            dict with keys: full_text, pages, metadata
        """
        file_bytes = uploaded_file.read() if hasattr(uploaded_file, "read") else uploaded_file
        filename = getattr(uploaded_file, "name", "unknown.pdf")
        file_size_kb = len(file_bytes) / 1024.0

        pages_data: List[dict] = []
        full_text_parts: List[str] = []

        try:
            doc = fitz.open(stream=file_bytes, filetype="pdf")
        except Exception as exc:
            raise ValueError(f"Could not open PDF '{filename}': {exc}") from exc

        if doc.is_encrypted:
            doc.close()
            raise ValueError(
                f"The PDF '{filename}' is encrypted/password-protected. "
                "Please provide an unencrypted version."
            )

        for page_index in range(len(doc)):
            page = doc[page_index]
            page_text = page.get_text("text")

            # Detect whether this looks like a scanned (image-only) page
            has_images = len(page.get_images(full=True)) > 0
            has_tables = bool(page.find_tables().tables) if hasattr(page, "find_tables") else False

            if not page_text.strip() and has_images:
                page_text = (
                    f"[Page {page_index + 1}: Image-only / Scanned page — "
                    "OCR not supported. Text extraction skipped.]"
                )

            pages_data.append({
                "page_number": page_index + 1,
                "text": page_text,
                "has_tables": has_tables,
                "has_images": has_images,
            })
            full_text_parts.append(page_text)

        doc.close()

        full_text = "\n\n".join(full_text_parts)

        return {
            "full_text": full_text,
            "pages": pages_data,
            "metadata": {
                "filename": filename,
                "total_pages": len(pages_data),
                "file_size_kb": round(file_size_kb, 2),
                "extraction_timestamp": datetime.utcnow().isoformat() + "Z",
            },
        }

    # ------------------------------------------------------------------
    # Section / clause splitting
    # ------------------------------------------------------------------

    def split_into_sections(self, full_text: str) -> List[dict]:
        """
        Intelligently split a legal document into sections / clauses.

        Attempts pattern-based detection first; if fewer than 3 sections
        are detected, falls back to RecursiveCharacterTextSplitter.

        Args:
            full_text: The complete document text.

        Returns:
            List of section dicts with keys:
            section_id, section_title, section_text, section_type,
            page_numbers, word_count
        """
        sections = self._pattern_split(full_text)

        if len(sections) < 3:
            logger.info("Pattern split yielded < 3 sections — falling back to chunk splitter.")
            sections = self._fallback_split(full_text)

        return sections

    def _pattern_split(self, full_text: str) -> List[dict]:
        """Split text at recognised legal section boundaries."""
        lines = full_text.split("\n")
        sections: List[dict] = []
        current_title = "Preamble"
        current_lines: List[str] = []
        section_counter = 0

        compiled_patterns = [re.compile(p, re.MULTILINE) for p in self.SECTION_PATTERNS]

        def _flush(title: str, body_lines: List[str], s_id: int) -> Optional[dict]:
            body = "\n".join(body_lines).strip()
            if not body:
                return None
            return {
                "section_id": f"SEC_{s_id:03d}",
                "section_title": title.strip()[:200],
                "section_text": body,
                "section_type": self._classify_section_type(title),
                "page_numbers": [],
                "word_count": len(body.split()),
            }

        for line in lines:
            is_header = False

            # Check compiled section patterns
            for pattern in compiled_patterns:
                if pattern.match(line):
                    is_header = True
                    break

            # Check for ALL-CAPS known clause titles (short lines)
            if not is_header and line.strip().upper() in [t.upper() for t in self.KNOWN_CLAUSE_TITLES]:
                is_header = True

            if is_header:
                flushed = _flush(current_title, current_lines, section_counter)
                if flushed:
                    sections.append(flushed)
                    section_counter += 1
                current_title = line.strip()
                current_lines = []
            else:
                current_lines.append(line)

        # flush last section
        flushed = _flush(current_title, current_lines, section_counter)
        if flushed:
            sections.append(flushed)

        return sections

    def _fallback_split(self, full_text: str) -> List[dict]:
        """Chunk-based fallback when structural detection fails."""
        chunks = self.text_splitter.split_text(full_text)
        sections = []
        for i, chunk in enumerate(chunks):
            # Try to infer a title from the first non-empty line
            first_line = next(
                (ln.strip() for ln in chunk.split("\n") if ln.strip()), f"Section {i + 1}"
            )
            title = first_line[:100]
            sections.append({
                "section_id": f"CHUNK_{i:03d}",
                "section_title": title,
                "section_text": chunk,
                "section_type": "clause",
                "page_numbers": [],
                "word_count": len(chunk.split()),
            })
        return sections

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _classify_section_type(self, title: str) -> str:
        """Classify a section based on its title into a broad type."""
        title_lower = title.lower()
        if any(kw in title_lower for kw in ["whereas", "recital", "preamble", "background"]):
            return "preamble"
        if any(kw in title_lower for kw in ["schedule", "annexure", "exhibit", "appendix"]):
            return "schedule"
        if any(kw in title_lower for kw in ["definition", "interpret", "meaning"]):
            return "definition"
        return "clause"

    def create_langchain_documents(self, sections: List[dict]) -> List[Document]:
        """
        Convert section dicts to LangChain Document objects with rich metadata.

        Args:
            sections: Output from split_into_sections().

        Returns:
            List of LangChain Document objects.
        """
        docs: List[Document] = []
        for sec in sections:
            meta = {
                "section_id": sec["section_id"],
                "section_title": sec["section_title"],
                "section_type": sec["section_type"],
                "page_numbers": str(sec.get("page_numbers", [])),
                "word_count": sec["word_count"],
            }
            docs.append(Document(page_content=sec["section_text"], metadata=meta))
        return docs
