"""Hallucination detection: faithfulness scoring and citation validation."""

from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field

from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

from src.config import Settings, load_settings
from src.generation.chain import RAGResponse

logger = logging.getLogger(__name__)

FAITHFULNESS_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a biomedical fact-checker. Evaluate whether each claim in the answer "
            "is supported by the provided context. Return ONLY valid JSON.",
        ),
        (
            "human",
            "Context:\n{context}\n\n"
            "Answer:\n{answer}\n\n"
            "Return JSON with this schema:\n"
            '{{"faithfulness_score": <float 0-1>, '
            '"unsupported_claims": [<list of unsupported statements>], '
            '"supported_claims": [<list of supported statements>], '
            '"verdict": "<faithful|partially_faithful|unfaithful>"}}',
        ),
    ]
)


@dataclass
class ValidationResult:
    is_faithful: bool
    faithfulness_score: float
    verdict: str
    unsupported_claims: list[str] = field(default_factory=list)
    supported_claims: list[str] = field(default_factory=list)
    citation_errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


class HallucinationDetector:
    """Validate RAG answers against retrieved context."""

    def __init__(self, settings: Settings | None = None):
        self.settings = settings or load_settings()
        self._verifier = self._build_verifier()

    def _build_verifier(self) -> ChatOpenAI | None:
        if not os.getenv("OPENAI_API_KEY"):
            logger.warning("No OPENAI_API_KEY; using rule-based validation only.")
            return None
        return ChatOpenAI(
            model=self.settings.hallucination_detection.verification_model,
            temperature=0.0,
        )

    def validate(self, response: RAGResponse) -> ValidationResult:
        citation_errors = self._validate_citations(response)
        llm_result = self._llm_faithfulness_check(response)

        score = llm_result.get("faithfulness_score", self._heuristic_score(response))
        verdict = llm_result.get("verdict", "unknown")
        unsupported = llm_result.get("unsupported_claims", [])
        supported = llm_result.get("supported_claims", [])

        threshold = self.settings.hallucination_detection.faithfulness_threshold
        is_faithful = score >= threshold and not citation_errors

        warnings: list[str] = []
        if citation_errors:
            warnings.append(f"Citation issues: {len(citation_errors)} invalid reference(s).")
        if unsupported:
            warnings.append(f"{len(unsupported)} claim(s) may not be supported by context.")

        return ValidationResult(
            is_faithful=is_faithful,
            faithfulness_score=score,
            verdict=verdict,
            unsupported_claims=unsupported,
            supported_claims=supported,
            citation_errors=citation_errors,
            warnings=warnings,
        )

    def _validate_citations(self, response: RAGResponse) -> list[str]:
        if not self.settings.hallucination_detection.require_citations:
            return []

        cited = {int(m) for m in re.findall(r"\[Source (\d+)\]", response.answer)}
        max_source = len(response.retrieval.documents)
        errors: list[str] = []

        for ref in cited:
            if ref < 1 or ref > max_source:
                errors.append(f"[Source {ref}] does not exist (only {max_source} sources retrieved).")

        if not cited and max_source > 0:
            errors.append("Answer contains no [Source N] citations despite retrieved context.")

        return errors

    def _llm_faithfulness_check(self, response: RAGResponse) -> dict:
        if self._verifier is None:
            return {}

        try:
            chain = FAITHFULNESS_PROMPT | self._verifier
            raw = chain.invoke({"context": response.context, "answer": response.answer})
            content = raw.content if hasattr(raw, "content") else str(raw)
            return json.loads(content)
        except Exception as exc:
            logger.warning("LLM faithfulness check failed: %s", exc)
            return {}

    def _heuristic_score(self, response: RAGResponse) -> float:
        """Fallback overlap-based faithfulness when LLM verification is unavailable."""
        answer_tokens = set(response.answer.lower().split())
        context_tokens = set(response.context.lower().split())
        if not answer_tokens:
            return 0.0
        overlap = len(answer_tokens & context_tokens) / len(answer_tokens)
        citation_bonus = 0.1 if re.search(r"\[Source \d+\]", response.answer) else 0.0
        return min(1.0, overlap + citation_bonus)
