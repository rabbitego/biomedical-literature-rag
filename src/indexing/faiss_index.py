"""FAISS vector index backed by LlamaIndex and LangChain embeddings."""

from __future__ import annotations

import json
import logging
import pickle
from pathlib import Path

import faiss
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from llama_index.core import Document as LlamaDocument
from llama_index.core import Settings as LlamaSettings
from llama_index.core import StorageContext, VectorStoreIndex
from llama_index.core.node_parser import SentenceSplitter
from llama_index.embeddings.huggingface import HuggingFaceEmbedding
from llama_index.vector_stores.faiss import FaissVectorStore

from src.config import Settings, load_settings

logger = logging.getLogger(__name__)


def get_embeddings(settings: Settings | None = None) -> HuggingFaceEmbeddings:
    settings = settings or load_settings()
    return HuggingFaceEmbeddings(
        model_name=settings.indexing.embedding_model,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_langchain_index(
    documents: list[Document],
    settings: Settings | None = None,
) -> FAISS:
    """Build a LangChain FAISS index from document chunks."""
    settings = settings or load_settings()
    embeddings = get_embeddings(settings)
    return FAISS.from_documents(documents, embeddings)


def build_llamaindex_index(
    documents: list[Document],
    settings: Settings | None = None,
) -> VectorStoreIndex:
    """Build a LlamaIndex FAISS-backed index for hybrid retrieval."""
    settings = settings or load_settings()
    embed_model = HuggingFaceEmbedding(model_name=settings.indexing.embedding_model)
    LlamaSettings.embed_model = embed_model
    LlamaSettings.chunk_size = settings.ingestion.chunk_size

    llama_docs = [
        LlamaDocument(text=doc.page_content, metadata=doc.metadata)
        for doc in documents
    ]
    splitter = SentenceSplitter(
        chunk_size=settings.ingestion.chunk_size,
        chunk_overlap=settings.ingestion.chunk_overlap,
    )
    nodes = splitter.get_nodes_from_documents(llama_docs)

    dim = len(embed_model.get_text_embedding("dimension probe"))
    faiss_index = faiss.IndexFlatIP(dim)
    vector_store = FaissVectorStore(faiss_index=faiss_index)
    storage_context = StorageContext.from_defaults(vector_store=vector_store)
    return VectorStoreIndex(nodes, storage_context=storage_context)


def save_index(
    lc_index: FAISS,
    llama_index: VectorStoreIndex,
    settings: Settings | None = None,
) -> Path:
    """Persist both LangChain and LlamaIndex artifacts."""
    settings = settings or load_settings()
    out_dir = settings.faiss_path
    out_dir.mkdir(parents=True, exist_ok=True)

    lc_index.save_local(str(out_dir / "langchain"))
    with (out_dir / "llama_index.pkl").open("wb") as f:
        pickle.dump(llama_index, f)

    # Store chunk metadata for citation lookup
    meta = [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        for doc in lc_index.docstore._dict.values()
    ]
    with (out_dir / "chunks.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    logger.info("Index saved to %s", out_dir)
    return out_dir


def load_langchain_index(settings: Settings | None = None) -> FAISS:
    settings = settings or load_settings()
    embeddings = get_embeddings(settings)
    return FAISS.load_local(
        str(settings.faiss_path / "langchain"),
        embeddings,
        allow_dangerous_deserialization=True,
    )


def load_llamaindex_index(settings: Settings | None = None) -> VectorStoreIndex | None:
    settings = settings or load_settings()
    path = settings.faiss_path / "llama_index.pkl"
    if not path.exists():
        return None
    with path.open("rb") as f:
        return pickle.load(f)


def build_and_save(
    documents: list[Document],
    settings: Settings | None = None,
) -> tuple[FAISS, VectorStoreIndex]:
    settings = settings or load_settings()
    lc_index = build_langchain_index(documents, settings)
    llama_index = build_llamaindex_index(documents, settings)
    save_index(lc_index, llama_index, settings)
    return lc_index, llama_index
