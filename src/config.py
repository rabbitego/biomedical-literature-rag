from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env")


class IngestionConfig(BaseModel):
    chunk_size: int = 1024
    chunk_overlap: int = 128
    ocr_enabled: bool = True
    ocr_language: str = "eng"
    supported_extensions: list[str] = Field(default_factory=lambda: [".pdf", ".txt", ".md"])


class IndexingConfig(BaseModel):
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    faiss_index_path: str = "storage/faiss_index"
    top_k: int = 5


class GenerationConfig(BaseModel):
    llm_model: str = "gpt-4o-mini"
    temperature: float = 0.1
    max_tokens: int = 1024


class HallucinationConfig(BaseModel):
    enabled: bool = True
    faithfulness_threshold: float = 0.75
    require_citations: bool = True
    verification_model: str = "gpt-4o-mini"


class RetrievalConfig(BaseModel):
    similarity_threshold: float = 0.3
    rerank: bool = True


class Settings(BaseModel):
    project_name: str = "Biomedical Literature RAG Assistant"
    domain: str = "genomics and computational biology"
    ingestion: IngestionConfig = Field(default_factory=IngestionConfig)
    indexing: IndexingConfig = Field(default_factory=IndexingConfig)
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    hallucination_detection: HallucinationConfig = Field(default_factory=HallucinationConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)

    @property
    def faiss_path(self) -> Path:
        return PROJECT_ROOT / self.indexing.faiss_index_path

    @property
    def papers_dir(self) -> Path:
        return PROJECT_ROOT / "data" / "papers"


def load_settings(config_path: Path | None = None) -> Settings:
    path = config_path or PROJECT_ROOT / "config" / "settings.yaml"
    raw: dict[str, Any] = {}
    if path.exists():
        with path.open(encoding="utf-8") as f:
            raw = yaml.safe_load(f) or {}

    project = raw.get("project", {})
    return Settings(
        project_name=project.get("name", Settings.model_fields["project_name"].default),
        domain=project.get("domain", Settings.model_fields["domain"].default),
        ingestion=IngestionConfig(**raw.get("ingestion", {})),
        indexing=IndexingConfig(
            embedding_model=os.getenv("EMBEDDING_MODEL", raw.get("indexing", {}).get("embedding_model", IndexingConfig().embedding_model)),
            **{k: v for k, v in raw.get("indexing", {}).items() if k != "embedding_model"},
        ),
        generation=GenerationConfig(**raw.get("generation", {})),
        hallucination_detection=HallucinationConfig(**raw.get("hallucination_detection", {})),
        retrieval=RetrievalConfig(**raw.get("retrieval", {})),
    )
