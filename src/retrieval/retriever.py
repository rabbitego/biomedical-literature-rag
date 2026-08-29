"""Hybrid retriever combining LangChain FAISS and LlamaIndex."""

from __future__ import annotations

import logging
from dataclasses import dataclass

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from llama_index.core import VectorStoreIndex

from src.config import Settings, load_settings

logger = logging.getLogger(__name__)


@dataclass
class RetrievalResult:
    documents: list[Document]
    scores: list[float]
    query: str


class BiomedicalRetriever:
    """Retrieve relevant genomics/computational-biology literature chunks."""

    def __init__(
        self,
        lc_index: FAISS,
        llama_index: VectorStoreIndex | None = None,
        settings: Settings | None = None,
    ):
        self.lc_index = lc_index
        self.llama_index = llama_index
        self.settings = settings or load_settings()

    def retrieve(self, query: str, top_k: int | None = None) -> RetrievalResult:
        k = top_k or self.settings.indexing.top_k
        lc_docs_with_scores = self.lc_index.similarity_search_with_score(query, k=k * 2)

        threshold = self.settings.retrieval.similarity_threshold
        filtered = [
            (doc, score) for doc, score in lc_docs_with_scores if score >= threshold
        ]
        if not filtered:
            filtered = lc_docs_with_scores[:k]

        if self.settings.retrieval.rerank and self.llama_index is not None:
            filtered = self._rerank_with_llamaindex(query, filtered, k)

        docs = [doc for doc, _ in filtered[:k]]
        scores = [float(score) for _, score in filtered[:k]]
        return RetrievalResult(documents=docs, scores=scores, query=query)

    def _rerank_with_llamaindex(
        self,
        query: str,
        candidates: list[tuple[Document, float]],
        top_k: int,
    ) -> list[tuple[Document, float]]:
        """Boost chunks that LlamaIndex also ranks highly."""
        try:
            retriever = self.llama_index.as_retriever(similarity_top_k=top_k)
            llama_nodes = retriever.retrieve(query)
            llama_texts = {node.get_content() for node in llama_nodes}

            boosted: list[tuple[Document, float]] = []
            for doc, score in candidates:
                boost = 0.15 if doc.page_content in llama_texts else 0.0
                boosted.append((doc, score + boost))
            boosted.sort(key=lambda x: x[1], reverse=True)
            return boosted[:top_k]
        except Exception as exc:
            logger.warning("LlamaIndex rerank failed: %s", exc)
            return candidates[:top_k]

    def format_context(self, result: RetrievalResult) -> str:
        parts: list[str] = []
        for i, (doc, score) in enumerate(zip(result.documents, result.scores), 1):
            source = doc.metadata.get("filename", doc.metadata.get("source", "unknown"))
            parts.append(
                f"[Source {i}: {source} | relevance={score:.3f}]\n{doc.page_content}"
            )
        return "\n\n---\n\n".join(parts)
