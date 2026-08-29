# AI-Powered Biomedical Literature RAG Assistant [2026]

A retrieval-augmented generation (RAG) pipeline over genomics and computational-biology literature, combining **LangChain**, **LlamaIndex**, and **FAISS** with OCR support and a hallucination-detection layer.

## Architecture

```
┌─────────────┐    ┌──────────────┐    ┌─────────────────┐
│  PDF / TXT  │───▶│  OCR + Chunk │───▶│  FAISS Index    │
│  Papers     │    │  (PyMuPDF)   │    │  (LangChain +   │
└─────────────┘    └──────────────┘    │   LlamaIndex)   │
                                        └────────┬────────┘
                                                 │
┌─────────────┐    ┌──────────────┐    ┌─────────▼────────┐
│  Validated  │◀───│  Hallucination│◀───│  LangChain RAG  │
│  Answer     │    │  Detector     │    │  Chain (GPT-4o)  │
└─────────────┘    └──────────────┘    └──────────────────┘
```

### Components

| Layer | Technology | Role |
|-------|-----------|------|
| Ingestion | PyMuPDF + Tesseract OCR | Extract text from PDFs; OCR fallback for scanned pages |
| Indexing | FAISS + HuggingFace embeddings | Dense vector search over literature chunks |
| Retrieval | LangChain + LlamaIndex hybrid | FAISS similarity search with LlamaIndex reranking |
| Generation | LangChain + OpenAI | Domain-tuned biomedical RAG prompts |
| Validation | LLM faithfulness + citation checks | Detect unsupported claims and invalid citations |

## Quick Start

### 1. Install dependencies

```bash
cd biomedical-literature-rag
pip install -r requirements.txt
```

### 2. Configure environment

```bash
copy .env.example .env
# Edit .env — set OPENAI_API_KEY (required for generation/validation)
```

For OCR on scanned PDFs, install [Tesseract](https://github.com/tesseract-ocr/tesseract) and set `TESSERACT_CMD` in `.env`.

### 3. Add papers

Place PDF, TXT, or MD files in `data/papers/` (a sample CRISPR genomics paper is included).

### 4. Build the index

```bash
python scripts/ingest.py
```

### 5. Query

```bash
python scripts/query.py "What computational methods are used for CRISPR off-target analysis?"
```

### 6. Launch the UI

```bash
streamlit run src/app/streamlit_app.py
```

## Hallucination Detection

Every answer passes through a validation layer:

1. **LLM faithfulness scoring** — compares each claim against retrieved context (0–1 score)
2. **Citation validation** — verifies `[Source N]` references map to actual retrieved chunks
3. **Unsupported claim flagging** — lists statements not grounded in context

Answers below the faithfulness threshold (default 0.75) are flagged for human review.

## Project Structure

```
biomedical-literature-rag/
├── config/settings.yaml          # Pipeline configuration
├── data/papers/                  # Literature corpus
├── scripts/
│   ├── ingest.py                 # Build FAISS index
│   └── query.py                  # CLI query interface
├── src/
│   ├── ingestion/pdf_loader.py   # PDF + OCR ingestion
│   ├── indexing/faiss_index.py   # FAISS + LlamaIndex indexing
│   ├── retrieval/retriever.py    # Hybrid retriever
│   ├── generation/chain.py       # LangChain RAG chain
│   ├── validation/hallucination_detector.py
│   ├── pipeline.py               # End-to-end orchestration
│   └── app/streamlit_app.py      # Web UI
└── storage/                      # Persisted FAISS index
```

## Configuration

Edit `config/settings.yaml` to tune chunk size, top-k retrieval, LLM model, and hallucination thresholds.

## Requirements

- Python 3.10+
- OpenAI API key (generation + faithfulness verification)
- Tesseract OCR (optional, for scanned PDFs)
