# DevDocs Testing Guide

## Running the Test Suite

```powershell
# Run all tests across Milestones 1-7 (requires local Ollama running)
D:\collage\DevDoc\.venv\Scripts\pytest.exe -v --tb=short
```

## Test Coverage by Milestone

| File | Scope |
|---|---|
| `tests/test_milestone1.py` | Config defaults, deterministic UUID5, Ollama LLM & embedding validation, Qdrant local storage, live semantic retrieval |
| `tests/test_milestone2.py` | Secret redaction, path traversal/size/type validation, Markdown/HTML/PDF loaders, SQLite deduplication, static URL loader |
| `tests/test_milestone3.py` | Prompt injection delimiting, citation validation, answer verification & abstention, end-to-end Basic RAG |
| `tests/test_milestone4.py` | Technical tokenizer, BM25 persistence & filtering, RRF math, rerankers, Recall@K/Precision@K/MRR/NDCG@K, live retrieval benchmark |
| `tests/test_milestone5.py` | GitHub URL/file filtering, Python AST & OpenAPI endpoint chunking, error parsing, mocked repo + Error & API Intelligence |
| `tests/test_milestone6.py` | Session isolation, query decomposition, deprecation evidence checks, incremental indexing, version mismatch, multi-hop |
| `tests/test_milestone7.py` | FastAPI `TestClient` endpoints, upload validation, secret redaction & prompt injection security, generation evaluation metrics |
