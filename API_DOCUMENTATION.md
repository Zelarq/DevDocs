# DevDocs API Documentation

Base URL (local): `http://127.0.0.1:8000`  
Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

## Endpoints

### `GET /health`
Returns Ollama connectivity, available models, Qdrant vector count, BM25 chunk count, model configuration, and current system RAM usage.

### `POST /ingest/file`
Multipart form upload (`file`, optional `framework`, `framework_version`).
- Validates extension (`.pdf`, `.html`, `.htm`, `.md`, `.markdown`, `.txt`), file size (`MAX_FILE_SIZE_MB`), and filename.
- Redacts secrets before indexing and performs incremental update/deduplication.

### `POST /ingest/url`
JSON body: `{"url": "https://...", "framework": "...", "framework_version": "..."}`
- Fetches a static documentation page (SSRF-protected, size-limited).

### `POST /ingest/github`
JSON body: `{"repo_url": "https://github.com/owner/repo", "framework": "...", "framework_version": "..."}`
- Indexes supported files (`.py`, `.md`, `.rst`, `.json`, `.yaml`, `.yml`, `.toml`) from a public GitHub repo with commit SHA tracking and directory exclusions.

### `POST /ask`
JSON body: `{"question": "...", "session_id": "...", "framework": "...", "framework_version": "...", "multi_hop": false, "top_k": 5}`
- Runs hybrid retrieval (or version-aware / multi-hop), generates a grounded answer with `[S#]` citations, and returns verification status and timings.

### `POST /debug`
JSON body: `{"error_text": "...", "framework": "...", "top_k": 5}`
- Parses tracebacks/exceptions/HTTP errors and returns `parsed_error` + evidence-backed `analysis` (Confirmed Causes vs. Possible Causes + Suggested Fixes).

### `GET /sessions`, `GET /sessions/{session_id}`, `DELETE /sessions/{session_id}`
- List, inspect, or clear SQLite-backed conversational sessions.
