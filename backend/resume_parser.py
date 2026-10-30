import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from langchain_core.documents import Document


def load_document(
    filename: str,
    content: bytes,
    metadata: Optional[Dict[str, Any]] = None,
) -> Document:
    """Load text content from raw bytes into a LangChain Document data structure.

    Extracts text from PDF, DOCX, and plain text formats while preserving metadata.
    """
    base_meta = {"source": filename, **(metadata or {})}
    lower = filename.lower()

    if lower.endswith(".pdf"):
        page_docs = _load_pdf_pages(content, filename, base_meta)
        combined_text = "\n\n".join(d.page_content for d in page_docs if d.page_content.strip())
        return Document(
            page_content=combined_text,
            metadata={**base_meta, "file_type": "pdf", "total_pages": len(page_docs)},
        )

    if lower.endswith(".docx"):
        text = _parse_docx(content)
        return Document(
            page_content=text,
            metadata={**base_meta, "file_type": "docx"},
        )

    # Fallback: treat as plain text
    text = content.decode("utf-8", errors="ignore")
    return Document(
        page_content=text,
        metadata={**base_meta, "file_type": "txt"},
    )


def load_document_pages(
    filename: str,
    content: bytes,
    metadata: Optional[Dict[str, Any]] = None,
) -> List[Document]:
    """Load document pages as a list of LangChain Document objects.

    For PDF files, returns one LangChain Document per page with page metadata.
    For DOCX and text, returns a list containing the loaded Document.
    """
    base_meta = {"source": filename, **(metadata or {})}
    lower = filename.lower()

    if lower.endswith(".pdf"):
        return _load_pdf_pages(content, filename, base_meta)

    return [load_document(filename, content, metadata=base_meta)]


def load_text_document(
    text: str,
    metadata: Optional[Dict[str, Any]] = None,
) -> Document:
    """Create a LangChain Document from a raw text string and optional metadata."""
    meta = metadata or {}
    return Document(page_content=text, metadata=meta)


def load_file(
    file_path: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None,
) -> Document:
    """Read a local file from disk into a LangChain Document."""
    path = Path(file_path)
    content = path.read_bytes()
    return load_document(path.name, content, metadata=metadata)


def parse_resume(filename: str, content: bytes) -> str:
    """Extract raw text using the LangChain Document loader pipeline."""
    doc = load_document(filename, content)
    return doc.page_content


# Aliases for explicit semantic naming
load_resume_document = load_document
load_resume = load_document


def _load_pdf_pages(
    content: bytes,
    filename: str,
    base_meta: Dict[str, Any],
) -> List[Document]:
    """Extract each PDF page as an individual LangChain Document with page metadata."""
    import pdfplumber

    page_docs: List[Document] = []
    with pdfplumber.open(io.BytesIO(content)) as pdf:
        total = len(pdf.pages)
        for idx, page in enumerate(pdf.pages, start=1):
            text = page.extract_text() or ""
            if text.strip():
                page_docs.append(
                    Document(
                        page_content=text,
                        metadata={
                            **base_meta,
                            "file_type": "pdf",
                            "page": idx,
                            "total_pages": total,
                        },
                    )
                )
    return page_docs


def _parse_docx(content: bytes) -> str:
    """Extract non-empty paragraphs from DOCX bytes."""
    import docx

    doc = docx.Document(io.BytesIO(content))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())

