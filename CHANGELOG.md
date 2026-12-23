# Changelog

## v1.0.0 — Milestones 1–7 Complete

- **Milestone 1**: Python 3.11 environment, `backend/config.py`, `OllamaLLM` (`qwen3:1.7b`), `OllamaEmbedder` (`nomic-embed-text`), `QdrantVectorStore`, `backend/llm_test.py`.
- **Milestone 2**: Local PDF/HTML/Markdown/text loaders, static URL loader with SSRF checks, secret redaction, SQLite `DocumentRegistry`, `StructureAwareChunker`.
- **Milestone 3**: Grounded prompt assembly, `[S#]` citation validation, answer verification & abstention, `BasicRAGPipeline`.
- **Milestone 4**: `BM25Index` with technical identifier tokenization, `reciprocal_rank_fusion`, `HybridRetriever`, `LightweightTokenReranker` / `CrossEncoderReranker`, retrieval benchmark & metrics.
- **Milestone 5**: `GitHubRepoLoader` (public repos, commit SHA, file/size limits), Python AST & OpenAPI endpoint chunking, `ErrorIntelligenceEngine`, `APIIntelligenceEngine`.
- **Milestone 6**: `VersionAwareRetriever` (mismatch warnings, evidence-backed deprecations), `ConversationManager` (SQLite session isolation), incremental indexing, `MultiHopRetriever`.
- **Milestone 7**: FastAPI backend (`backend/main.py`), Streamlit UI (`frontend/app.py`), generation evaluation (`evaluation/evaluate.py`), API/security tests, and project documentation.
