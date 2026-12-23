# DevDocs

**Local-First, Zero-Cost Advanced RAG & Developer Intelligence Platform**

DevDocs helps software developers search technical documentation, debug programming errors, explore public GitHub repositories, and obtain source-backed implementation guidance using local Ollama models and Qdrant vector storage.

## Current Milestone: Milestone 7 — Production Readiness (Complete)

Implemented across Milestones 1–7:
- **Milestone 1 (Local AI Infrastructure)**: Python 3.11 `.venv`, `backend/config.py`, `generation/llm.py` (`qwen3:1.7b`), `retrieval/embeddings.py` (`nomic-embed-text`), `retrieval/vector_search.py` (local persistent Qdrant), `backend/llm_test.py`
- **Milestone 2 (Document Ingestion)**:
  - Local file loaders (`ingestion/document_loader.py`) for PDF (`pypdf`), HTML (`beautifulsoup4`), Markdown, and text
  - Static documentation URL loader (`ingestion/url_loader.py`) with scheme/SSRF validation and size/timeout limits
  - Text cleaning, credential/secret redaction, SHA-256 duplicate detection, and SQLite document registry (`ingestion/metadata.py`)
  - Structure-aware chunking (`ingestion/chunking.py`) preserving Markdown heading hierarchy & fenced code blocks, HTML sections, and PDF page numbers
- **Milestone 3 (Basic RAG)**:
  - Grounded prompt assembly (`generation/prompts.py`) treating retrieved chunks as untrusted data within `<retrieved_context>`
  - Citation extraction & validation (`generation/citations.py`) mapping `[S#]` references to retrieved chunks
  - Answer verification & abstention (`generation/verification.py`) with `MIN_RETRIEVAL_SCORE` thresholding and uncertainty labels
  - End-to-end RAG orchestrator (`backend/rag_pipeline.py`) connecting ingestion, chunking, embedding, Qdrant, and Ollama generation
- **Milestone 4 (Advanced Retrieval & Benchmarking)**:
  - Sparse BM25 keyword retrieval (`retrieval/keyword_search.py`) with technical identifier tokenization and JSON persistence
  - Reciprocal Rank Fusion (`retrieval/rrf.py`) and hybrid dense+sparse retrieval (`retrieval/hybrid_search.py`)
  - Optional lightweight & cross-encoder reranking (`retrieval/reranker.py`)
  - Retrieval metrics (`evaluation/metrics.py`) and 4-strategy benchmark (`evaluation/benchmark.py`)
- **Milestone 5 (Developer Intelligence)**:
  - Public GitHub repository loader (`ingestion/github_loader.py`) with directory/extension filters, size/file limits, commit SHA tracking, and secret redaction
  - Python AST function/class-aware chunking and OpenAPI endpoint/auth-aware chunking (`ingestion/chunking.py`)
  - Error Intelligence (`generation/error_intelligence.py`) parsing tracebacks/HTTP errors and separating confirmed causes from hypotheses
- **Milestone 6 (Advanced Features)**:
  - Version-aware retrieval (`retrieval/version_aware.py`) with version prioritization, mismatch warnings, and evidence-backed deprecation detection
  - SQLite-backed session conversational memory (`backend/conversation.py`) with strict `session_id` isolation and selective follow-up contextualization
  - Incremental indexing (`ingestion/metadata.py`, `delete_by_document_id` in Qdrant & BM25)
  - Query decomposition & multi-hop retrieval (`retrieval/multi_hop.py`)
- **Milestone 7 (FastAPI, Streamlit UI & Evaluation)**:
  - FastAPI backend (`backend/main.py`) with `/health`, `/ingest/*`, `/ask`, `/debug`, and `/sessions/*`
  - Streamlit developer UI (`frontend/app.py`)
  - Non-LLM-judge generation evaluation (`evaluation/evaluate.py`) and security/API tests (`tests/test_milestone7.py`)

## Quick Start

See [SETUP.md](SETUP.md) for environment setup, model downloads, and verification commands.
