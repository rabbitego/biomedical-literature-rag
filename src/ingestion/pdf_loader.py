"""PDF and text ingestion with OCR fallback for scanned biomedical papers."""

from __future__ import annotations

import logging
import os
from pathlib import Path

import fitz  # PyMuPDF
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import Settings, load_settings

logger = logging.getLogger(__name__)


def _configure_tesseract() -> None:
    tesseract_cmd = os.getenv("TESSERACT_CMD")
    if tesseract_cmd and Path(tesseract_cmd).exists():
        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = tesseract_cmd


def extract_text_from_pdf(path: Path, use_ocr: bool = True, ocr_language: str = "eng") -> str:
    """Extract text from PDF; fall back to OCR when pages have little extractable text."""
    doc = fitz.open(path)
    pages: list[str] = []

    for page_num, page in enumerate(doc):
        text = page.get_text("text").strip()
        if len(text) < 50 and use_ocr:
            text = _ocr_page(page, ocr_language)
        pages.append(text)

    doc.close()
    return "\n\n".join(pages)


def _ocr_page(page: fitz.Page, language: str) -> str:
    """Run Tesseract OCR on a rendered PDF page."""
    try:
        _configure_tesseract()
        import pytesseract
        from PIL import Image

        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2))
        img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
        return pytesseract.image_to_string(img, lang=language)
    except Exception as exc:
        logger.warning("OCR failed for page %s: %s", page.number, exc)
        return ""


def load_document(path: Path, settings: Settings | None = None) -> list[Document]:
    """Load a single file into LangChain Document objects."""
    settings = settings or load_settings()
    suffix = path.suffix.lower()

    if suffix == ".pdf":
        text = extract_text_from_pdf(
            path,
            use_ocr=settings.ingestion.ocr_enabled,
            ocr_language=settings.ingestion.ocr_language,
        )
    elif suffix in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8", errors="replace")
    else:
        raise ValueError(f"Unsupported file type: {suffix}")

    metadata = {
        "source": str(path),
        "filename": path.name,
        "domain": settings.domain,
    }
    return [Document(page_content=text, metadata=metadata)]


def chunk_documents(
    documents: list[Document],
    settings: Settings | None = None,
) -> list[Document]:
    """Split documents into overlapping chunks tuned for scientific prose."""
    settings = settings or load_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.ingestion.chunk_size,
        chunk_overlap=settings.ingestion.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(documents)
    for i, chunk in enumerate(chunks):
        chunk.metadata["chunk_id"] = i
    return chunks


def ingest_directory(
    directory: Path | None = None,
    settings: Settings | None = None,
) -> list[Document]:
    """Ingest all supported files from a directory."""
    settings = settings or load_settings()
    directory = directory or settings.papers_dir
    extensions = set(settings.ingestion.supported_extensions)

    all_docs: list[Document] = []
    for path in sorted(directory.rglob("*")):
        if path.suffix.lower() not in extensions or not path.is_file():
            continue
        logger.info("Ingesting %s", path.name)
        docs = load_document(path, settings)
        all_docs.extend(chunk_documents(docs, settings))

    logger.info("Ingested %d chunks from %s", len(all_docs), directory)
    return all_docs
