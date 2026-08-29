"""Streamlit UI for the Biomedical Literature RAG Assistant."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.pipeline import BiomedicalRAGPipeline  # noqa: E402

st.set_page_config(
    page_title="Biomedical Literature RAG",
    page_icon="🧬",
    layout="wide",
)

st.title("🧬 Biomedical Literature RAG Assistant")
st.caption("Genomics & computational biology literature · LangChain · LlamaIndex · FAISS")

pipeline = BiomedicalRAGPipeline()

with st.sidebar:
    st.header("Index Management")
    if pipeline.is_indexed:
        st.success("FAISS index loaded")
    else:
        st.warning("No index found — ingest papers first")

    uploaded = st.file_uploader(
        "Upload papers (PDF/TXT/MD)",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
    )
    if uploaded and st.button("Ingest & Build Index", type="primary"):
        papers_dir = pipeline.settings.papers_dir
        papers_dir.mkdir(parents=True, exist_ok=True)
        for f in uploaded:
            (papers_dir / f.name).write_bytes(f.read())
        with st.spinner("Ingesting and indexing..."):
            count = pipeline.ingest_and_index()
        st.success(f"Indexed {count} chunks")
        st.rerun()

    st.divider()
    st.markdown("**Hallucination Detection**")
    st.markdown(
        "- LLM faithfulness scoring\n"
        "- Citation validation\n"
        "- Unsupported claim flagging"
    )

question = st.text_area(
    "Research Question",
    placeholder="e.g. What role does CRISPR-Cas9 play in gene knockout studies?",
    height=100,
)

if st.button("Ask", type="primary", disabled=not question.strip()):
    if not pipeline.is_indexed:
        st.error("Please ingest papers before querying.")
    else:
        with st.spinner("Retrieving, generating, and validating..."):
            result = pipeline.query(question)

        col1, col2, col3 = st.columns(3)
        col1.metric("Faithfulness", f"{result.validation.faithfulness_score:.0%}")
        col2.metric("Verdict", result.validation.verdict.replace("_", " ").title())
        col3.metric("Sources", len(result.sources))

        if result.validation.is_faithful:
            st.success("Answer passed hallucination checks")
        else:
            st.warning("Answer may contain unsupported claims — review carefully")

        st.markdown("### Answer")
        st.markdown(result.answer)

        if result.validation.unsupported_claims:
            with st.expander("⚠ Unsupported Claims"):
                for claim in result.validation.unsupported_claims:
                    st.markdown(f"- {claim}")

        with st.expander("📚 Retrieved Sources"):
            for src in result.sources:
                st.markdown(f"**[Source {src['index']}]** `{src['filename']}` — relevance {src['score']:.3f}")
                st.text(src["excerpt"])
