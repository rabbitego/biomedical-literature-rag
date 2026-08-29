"""High-level pipeline orchestrating ingest → index → query → validate."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

from langchain_core.documents import Document

from src.config import Settings, load_settings
from src.generation.chain import BiomedicalRAGChain, RAGResponse
from src.indexing.faiss_index import (
    build_and_save,
    load_langchain_index,
    load_llamaindex_index,
)
from src.ingestion.pdf_loader import ingest_directory
from src.retrieval.retriever import BiomedicalRetriever
from src.validation.hallucination_detector import HallucinationDetector, ValidationResult

logger = logging.getLogger(__name__)


@dataclass
class QueryResult:
    question: str
    answer: str
    validation: ValidationResult
    sources: list[dict]
    context: str


class BiomedicalRAGPipeline:
    def __init__(self, settings: Settings | None = None):
        self.settings = settings or load_settings()
        self._chain: BiomedicalRAGChain | None = None
        self._detector = HallucinationDetector(self.settings)

    @property
    def is_indexed(self) -> bool:
        return self.settings.faiss_path.exists()

    def ingest_and_index(self, papers_dir: Path | None = None) -> int:
        documents = ingest_directory(papers_dir, self.settings)
        if not documents:
            raise FileNotFoundError(
                f"No documents found in {papers_dir or self.settings.papers_dir}. "
                "Add PDF/TXT/MD files and retry."
            )
        build_and_save(documents, self.settings)
        self._chain = None
        return len(documents)

    def _get_chain(self) -> BiomedicalRAGChain:
        if self._chain is None:
            lc_index = load_langchain_index(self.settings)
            llama_index = load_llamaindex_index(self.settings)
            retriever = BiomedicalRetriever(lc_index, llama_index, self.settings)
            self._chain = BiomedicalRAGChain(retriever, self.settings)
        return self._chain

    def query(self, question: str) -> QueryResult:
        if not self.is_indexed:
            raise RuntimeError("Index not built. Run ingest_and_index() first.")

        chain = self._get_chain()
        response: RAGResponse = chain.invoke(question)
        validation = self._detector.validate(response)

        sources = [
            {
                "index": i + 1,
                "filename": doc.metadata.get("filename", "unknown"),
                "score": score,
                "excerpt": doc.page_content[:300] + "...",
            }
            for i, (doc, score) in enumerate(
                zip(response.retrieval.documents, response.retrieval.scores)
            )
        ]

        return QueryResult(
            question=question,
            answer=response.answer,
            validation=validation,
            sources=sources,
            context=response.context,
        )
