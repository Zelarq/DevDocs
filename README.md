# DevDocs

**Local-First, Zero-Cost Advanced RAG & Developer Intelligence Platform**

DevDocs is a modular, evidence-grounded Retrieval-Augmented Generation (RAG) platform built to help software developers search technical documentation, explore public GitHub repositories, and troubleshoot programming errors—running **100% locally** using Ollama, Qdrant, BM25, FastAPI, and Streamlit without paid APIs.

---

## Key Capabilities

- **Hybrid Retrieval + RRF**: Combines dense semantic search (`Qdrant` + `nomic-embed-text`) with sparse keyword search (`BM25Okapi` with technical identifier tokenization) using **Reciprocal Rank Fusion (RRF)** and optional reranking.
- **Structure-Aware Chunking**:
  - **Markdown**: Heading-hierarchy-aware (`H1 > H2 > ...`) without splitting fenced code blocks.
  - **HTML & Static URLs**: Section-aware extraction stripping `<script>`, `<style>`, `<nav>`, and `<footer>`, with SSRF and size protections.
  - **PDF**: Page-aware extraction preserving `page_number` metadata (`pypdf`).
  - **Python Source**: AST-based (`ast.parse`) class and function-aware chunking preserving import context.
  - **OpenAPI JSON Specs**: Endpoint-aware (`METHOD /path`) and security-scheme extraction.
- **Public GitHub Repository Explorer**: Fetches filtered source and documentation files via GitHub's REST API, tracks `commit_sha`, excludes `.git`/`venv`/`node_modules`/binaries, and enforces file/size limits without executing repository code.
- **Error Intelligence**: Parses Python tracebacks, exceptions, and HTTP errors, retrieves relevant documentation, and separates **Confirmed Causes (Evidence-Backed)** from **Possible Causes (Hypotheses)** and **Suggested Fixes**.
- **Version-Aware & Multi-Hop Retrieval**: Filters and prioritizes by `framework` and `framework_version`, surfaces version-mismatch warnings, extracts evidence-backed deprecation notices, and decomposes multi-part queries into sub-queries fused via RRF.
- **Evidence Grounding & Abstention**: Wraps retrieved chunks as untrusted `<retrieved_context>`, validates `[S#]` citations, checks token faithfulness, and abstains cleanly when sufficient evidence is unavailable.
- **Incremental Indexing & Session Memory**: SQLite-backed `DocumentRegistry` (SHA-256 deduplication and stale-chunk cleanup) and `session_id`-isolated conversational history.

---

## Architecture

```text
[PDF / HTML / MD / Static URL / GitHub Repo]
                    |
                    v
      [ingestion/] (Validate, Clean, Redact Secrets, Structure-Aware Chunking)
                    |
        +-----------+-----------+
        |                       |
        v                       v
 [Qdrant (Dense)]        [BM25Index (Sparse)]
        |                       |
        +-----------+-----------+
                    |
                    v
       [Reciprocal Rank Fusion (k=60)] ---> [Optional Reranker]
                    |
                    v
   [Evidence Threshold & Faithfulness Gate]
                    |
                    v
     [Ollama (qwen3:1.7b) + Citations]
                    |
                    v
   [FastAPI Backend] <--- HTTP ---> [Streamlit UI]
```

---

## Technology Stack

| Component | Technology |
|---|---|
| Language | Python 3.11 |
| Local LLM | Ollama (`qwen3:1.7b`, `num_ctx=2048`, `temperature=0.2`) |
| Embeddings | Ollama (`nomic-embed-text`, 768 dimensions, batched) |
| Vector Database | Qdrant (local persistent storage) |
| Sparse Retrieval | `rank-bm25` (`BM25Okapi` + technical tokenizer) |
| Backend API | FastAPI + Uvicorn |
| Frontend UI | Streamlit |
| Metadata & Sessions | SQLite |
| Document Parsing | `pypdf`, `beautifulsoup4`, `httpx`, Python `ast` |
| Testing | `pytest` (35 automated tests) |

---

## Project Structure

```text
DevDocs/
├── backend/
│   ├── config.py           # Pydantic settings & hardware-conservative defaults
│   ├── conversation.py     # SQLite-backed session memory & follow-up contextualization
│   ├── llm_test.py         # Local AI infrastructure smoke check
│   ├── main.py             # FastAPI REST API
│   └── rag_pipeline.py     # End-to-end ingestion & RAG orchestration
├── ingestion/
│   ├── chunking.py         # Markdown, HTML, PDF, Python AST & OpenAPI chunkers
│   ├── document_loader.py  # Local PDF/HTML/MD/TXT validation & extraction
│   ├── github_loader.py    # Public GitHub repo fetcher & file filter
│   ├── metadata.py         # Secret redaction, SHA-256 hashing & SQLite registry
│   └── url_loader.py       # SSRF-safe static URL loader
├── retrieval/
│   ├── embeddings.py       # Batched Ollama embedding client
│   ├── hybrid_search.py    # Dense + Sparse + RRF + optional reranking
│   ├── keyword_search.py   # BM25 index & technical identifier tokenizer
│   ├── multi_hop.py        # Query decomposition & multi-hop RRF
│   ├── reranker.py         # Lightweight token reranker & optional CrossEncoder
│   ├── rrf.py              # Reciprocal Rank Fusion
│   ├── vector_search.py    # Local persistent Qdrant store
│   └── version_aware.py    # Version filtering, mismatch warnings & deprecations
├── generation/
│   ├── citations.py        # [S#] citation extraction & validation
│   ├── error_intelligence.py # Traceback/error parsing & diagnosis
│   ├── llm.py              # Ollama chat wrapper
│   ├── prompts.py          # Untrusted-context system prompts
│   └── verification.py     # Evidence thresholding & abstention
├── evaluation/
│   ├── benchmark.py        # 4-strategy retrieval benchmark
│   ├── evaluate.py         # Non-LLM-judge faithfulness & relevance metrics
│   └── metrics.py          # Recall@K, Precision@K, MRR, NDCG@K
├── frontend/
│   └── app.py              # 5-page Streamlit developer UI
├── data/evaluation/        # Curated retrieval benchmark dataset
└── tests/                  # Milestone 1–7 test suite (35 tests)
```

---

## Quick Start (Windows 11)

### 1. Prerequisites
- Python 3.11
- [Ollama](https://ollama.com/) installed and running locally on `http://localhost:11434`

### 2. Environment & Dependencies

```powershell
conda create -p .\.venv python=3.11 -y
conda activate .\.venv
pip install -r requirements.txt
```

### 3. Pull Local Ollama Models

```powershell
ollama pull qwen3:1.7b
ollama pull nomic-embed-text
```

### 4. Configure Environment

```powershell
Copy-Item .env.example .env
```

### 5. Run the Application

Start the **FastAPI backend** (Terminal 1):

```powershell
.\.venv\Scripts\uvicorn.exe backend.main:app --host 127.0.0.1 --port 8000
```

Start the **Streamlit UI** (Terminal 2):

```powershell
.\.venv\Scripts\streamlit.exe run frontend/app.py
```

Open **http://localhost:8501** in your browser (FastAPI OpenAPI docs are at **http://127.0.0.1:8000/docs**).

---

## Verification & Benchmarks

### Run Tests & Smoke Checks

```powershell
# Infrastructure smoke check (Ollama + Qdrant)
.\.venv\python.exe -m backend.llm_test

# Full automated test suite (35 tests across Milestones 1–7)
.\.venv\Scripts\pytest.exe -v --tb=short

# 4-strategy retrieval benchmark
.\.venv\python.exe -m evaluation.benchmark
```

### Measured Retrieval Benchmark (`k=3`, `data/evaluation/m4_retrieval_benchmark.json`)

| Strategy | Recall@3 | Precision@3 | MRR | NDCG@3 | Avg Latency (ms) |
|---|---:|---:|---:|---:|---:|
| `dense_only` | `1.0000` | `0.3333` | `1.0000` | `1.0000` | `18.5` |
| `bm25_only` | `1.0000` | `0.5208` | `1.0000` | `1.0000` | `0.1` |
| `hybrid_rrf` | `1.0000` | `0.3333` | `1.0000` | `1.0000` | `18.7` |
| `hybrid_rrf_rerank` | `1.0000` | `0.3333` | `1.0000` | `1.0000` | `19.6` |

---

## Security & Hardware Design

- **Prompt Injection Defense**: Retrieved text is isolated inside `<retrieved_context>` tags and treated strictly as untrusted reference data.
- **Secret Redaction**: Private keys, AWS keys, GitHub tokens, `sk-` API keys, Bearer tokens, and `key=value` credentials are redacted before indexing.
- **Safe Ingestion**: Enforces file-size limits (`MAX_FILE_SIZE_MB=15`), extension validation, path-traversal checks, SSRF host blocking, and zero execution of repository code.
- **8 GB RAM Optimization**: Conservative `2048`-token context window, batched embeddings (`8` chunks/batch), and optional reranking disabled by default.

---

## Documentation

- [ARCHITECTURE.md](ARCHITECTURE.md) — System design and milestone decisions
- [SETUP.md](SETUP.md) — Detailed setup and run instructions
- [API_DOCUMENTATION.md](API_DOCUMENTATION.md) — FastAPI endpoint reference
- [TESTING.md](TESTING.md) — Test suite coverage by milestone
- [EVALUATION.md](EVALUATION.md) — Retrieval and generation metrics
- [CHANGELOG.md](CHANGELOG.md) — Milestone history
