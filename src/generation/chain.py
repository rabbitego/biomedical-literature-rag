"""LangChain RAG chain with biomedical domain prompts."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from src.config import Settings, load_settings
from src.retrieval.retriever import BiomedicalRetriever, RetrievalResult

logger = logging.getLogger(__name__)

BIOMEDICAL_SYSTEM_PROMPT = """You are an expert biomedical research assistant specializing in \
genomics and computational biology literature.

Rules:
1. Answer ONLY using the provided context from scientific papers.
2. Use precise terminology (genes, pathways, methods, statistical measures).
3. Cite sources inline as [Source N] matching the context labels.
4. If the context is insufficient, say "Insufficient evidence in the indexed literature."
5. Never invent citations, p-values, gene names, or experimental results.
"""

RAG_PROMPT = ChatPromptTemplate.from_messages(
    [
        ("system", BIOMEDICAL_SYSTEM_PROMPT),
        (
            "human",
            "Context from indexed literature:\n\n{context}\n\n"
            "Question: {question}\n\n"
            "Provide a rigorous, evidence-based answer with inline [Source N] citations.",
        ),
    ]
)


@dataclass
class RAGResponse:
    answer: str
    retrieval: RetrievalResult
    context: str


class BiomedicalRAGChain:
    def __init__(
        self,
        retriever: BiomedicalRetriever,
        settings: Settings | None = None,
    ):
        self.retriever = retriever
        self.settings = settings or load_settings()
        self._llm = self._build_llm()

    def _build_llm(self) -> ChatOpenAI:
        if not os.getenv("OPENAI_API_KEY"):
            raise EnvironmentError(
                "OPENAI_API_KEY is required for generation. "
                "Copy .env.example to .env and set your key."
            )
        return ChatOpenAI(
            model=self.settings.generation.llm_model,
            temperature=self.settings.generation.temperature,
            max_tokens=self.settings.generation.max_tokens,
        )

    def invoke(self, question: str) -> RAGResponse:
        retrieval = self.retriever.retrieve(question)
        context = self.retriever.format_context(retrieval)

        chain = RAG_PROMPT | self._llm | StrOutputParser()
        answer = chain.invoke({"context": context, "question": question})

        return RAGResponse(answer=answer, retrieval=retrieval, context=context)
