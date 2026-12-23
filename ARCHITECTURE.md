# DevDocs Architecture

## Milestone 1: Local AI Infrastructure

Milestone 1 establishes the local-first, zero-cost foundation without external API dependencies:

```text
[backend/config.py] (Settings via .env)
        |
        +---> [retrieval/embeddings.py] (OllamaEmbedder -> nomic-embed-text, dim=768, batched)
        |
        +---> [retrieval/vector_search.py] (QdrantVectorStore -> local persistent ./data/qdrant)
        |
        +---> [generation/llm.py] (OllamaLLM -> qwen3:1.7b, num_ctx=2048, temp=0.2)
```

### Key Design Decisions

1. **Deterministic Point IDs (`uuid5`)**: Every chunk ID is hashed deterministically to a UUID5 so re-indexing the same chunk updates in place rather than creating duplicates.
2. **Dimension Validation**: Both `OllamaEmbedder` and `QdrantVectorStore` enforce `EMBEDDING_DIMENSION=768` to prevent mixing vectors from incompatible embedding models.
3. **Hardware-Conservative Defaults (8 GB RAM)**:
   - `qwen3:1.7b` with `num_ctx=2048` and `think=False` for fast, low-memory local inference.
   - `EMBEDDING_BATCH_SIZE=8` to bound memory usage during batch embedding.
   - CPU inference as the reliable baseline (no mandatory GPU/ROCm dependency).
4. **Local Persistent Qdrant**: Uses `QdrantClient(path="./data/qdrant")` without requiring a separate Docker container or server process in Milestone 1.

## Milestone 2: Document Ingestion

```text
[File (PDF/HTML/MD/TXT)] ---> [ingestion/document_loader.py] --+
                                                                |---> [ingestion/metadata.py] (clean, redact secrets, SHA-256, SQLite registry)
[Static URL] ---------------> [ingestion/url_loader.py] -------+            |
                                                                            v
                                                               [ingestion/chunking.py] (StructureAwareChunker)
```

### Key Design Decisions (Milestone 2)

1. **Security-First Ingestion**: File-size limits (`MAX_FILE_SIZE_MB=10`), path traversal rejection, URL scheme/private-IP SSRF checks, and regex-based secret redaction (`[REDACTED_*]`) run before any chunk is emitted.
2. **Structure-Aware Chunking**: Markdown preserves heading hierarchy (`H1 > H2 > ...`) and never splits fenced code blocks unless a single block exceeds `CHUNK_SIZE`; HTML preserves heading hierarchy while stripping `<script>`, `<style>`, `<nav>`, and `<footer>`; PDF preserves `page_number`.
3. **Deduplication**: Normalized SHA-256 `content_hash` is stored in SQLite (`data/devdocs_metadata.db`) via `DocumentRegistry`.

## Milestone 3: Basic RAG

```text
[Question] -> [OllamaEmbedder] -> [QdrantVectorStore] -> [Evidence Threshold Check]
                                                                 |
              +---(below MIN_RETRIEVAL_SCORE)--------------------+---(sufficient)---> [prompts.py] -> [OllamaLLM]
              v                                                                                            |
      [Abstention Response]                                                                      [citations.py + verification.py]
```

### Key Design Decisions (Milestone 3)

1. **Prompt Injection Defense**: Retrieved chunks are wrapped in `<retrieved_context>` tags, and `RAG_SYSTEM_PROMPT` explicitly instructs the model to treat them as untrusted reference data.
2. **Pre-Generation Abstention**: If no retrieved hit meets `MIN_RETRIEVAL_SCORE` (default `0.30`), `BasicRAGPipeline.ask()` abstains immediately without invoking the LLM, saving latency and preventing hallucination.
3. **Citation Validation**: `validate_citations()` checks every `[S#]` marker against the retrieved `SearchHit` list and flags fabricated citations (`invalid_citations`).

## Milestone 4: Advanced Retrieval

```text
[Query] --+--> [OllamaEmbedder -> QdrantVectorStore] (Dense) --+
          |                                                     |---> [RRF (k=60)] ---> [Optional Reranker]
          +--> [BM25Index (technical tokenizer)]     (Sparse) --+
```

### Key Design Decisions (Milestone 4)

1. **Technical Identifier Tokenization**: `tokenize_technical_text()` indexes both full identifiers (e.g. `APIRouter.include_router`, `query_points`) and split camelCase/snake_case sub-tokens.
2. **Tiny-Corpus BM25 Fallback**: When `N <= 2` documents cause `BM25Okapi` IDF to evaluate to `0.0`, `BM25Index.search()` falls back to token-overlap scoring so exact matches still rank.
3. **Hardware-Safe Optional Reranking**: `ENABLE_RERANKING=false` by default; `LightweightTokenReranker` requires zero extra RAM/dependencies, while `CrossEncoderReranker` lazy-loads `sentence-transformers` only when explicitly installed and enabled.

## Milestone 5: Developer Intelligence

```text
[GitHub Repo URL] -> [github_loader.py] (API tree, commit SHA, filter dirs/exts, size limits)
                          |
                          v
[Python AST / OpenAPI] -> [chunking.py] -> [Qdrant + BM25]
                                                 |
         +---------------------------------------+---------------------------------------+
         v                                                                               v
[error_intelligence.py] (parse traceback/HTTP error -> confirmed vs hypotheses) [api_intelligence.py] (endpoints/auth/examples)
```

## Milestone 6: Advanced Features

1. **Version-Aware Retrieval (`retrieval/version_aware.py`)**: Prioritizes `framework` + `framework_version` matches, falls back to available versions with explicit mismatch warnings, and extracts deprecation notices only when evidenced in retrieved chunks.
2. **Session Memory (`backend/conversation.py`)**: Stores turns in SQLite keyed by `session_id` and expands only referential/short follow-ups so unrelated history never contaminates standalone queries.
3. **Incremental Indexing**: `DocumentRegistry.upsert_record()` detects `unchanged` vs `updated` vs `inserted` documents and deletes stale chunks from both Qdrant and BM25 before re-indexing.
4. **Multi-Hop Retrieval (`retrieval/multi_hop.py`)**: `decompose_query()` splits multi-part questions into up to 3 sub-queries and fuses per-hop hybrid results with RRF.
