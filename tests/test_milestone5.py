"""Milestone 5 tests: GitHub repo loader, code/API chunking, Error & API Intelligence."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from backend.config import Settings
from backend.rag_pipeline import BasicRAGPipeline
from generation.error_intelligence import ErrorIntelligenceEngine, parse_error_input
from ingestion.chunking import StructureAwareChunker
from ingestion.github_loader import (
    GitHubLoadError,
    GitHubRepoLoader,
    is_supported_repo_file,
    parse_github_url,
)
from ingestion.metadata import LoadedDocument, compute_content_hash


def test_github_url_and_file_filtering() -> None:
    """Validate GitHub URL parsing and directory/extension filtering."""
    assert parse_github_url("https://github.com/tiangolo/fastapi") == ("tiangolo", "fastapi")
    assert parse_github_url("https://github.com/tiangolo/fastapi.git/") == ("tiangolo", "fastapi")

    with pytest.raises(GitHubLoadError):
        parse_github_url("http://github.com/tiangolo/fastapi")
    with pytest.raises(GitHubLoadError):
        parse_github_url("https://gitlab.com/user/repo")
    with pytest.raises(GitHubLoadError):
        parse_github_url("https://github.com/onlyowner")

    assert is_supported_repo_file("src/app.py") is True
    assert is_supported_repo_file("docs/openapi.json") is True
    assert is_supported_repo_file(".venv/lib/site.py") is False
    assert is_supported_repo_file("node_modules/pkg/index.js") is False
    assert is_supported_repo_file("assets/logo.png") is False
    assert is_supported_repo_file("package-lock.json") is False


def test_python_ast_and_openapi_chunking() -> None:
    """Python AST chunking preserves classes/functions; OpenAPI splits by endpoint."""
    py_code = (
        "from fastapi import APIRouter\n\n"
        "class ItemService:\n"
        "    def list_items(self) -> list[str]:\n"
        "        return ['a', 'b']\n\n"
        "def health_check() -> dict[str, str]:\n"
        "    return {'status': 'ok'}\n"
    )
    py_doc = LoadedDocument(
        document_id="py1",
        source_type="python",
        document_title="app.py",
        content=py_code,
        content_hash=compute_content_hash(py_code),
        file_path="src/app.py",
        repository_name="acme/demo",
        repository_commit="abc123",
    )
    chunker = StructureAwareChunker(chunk_size=800, chunk_overlap=0)
    py_chunks = chunker.chunk(py_doc)
    headings = [c.metadata["section_heading"] for c in py_chunks]
    assert "class ItemService" in headings
    assert "def health_check" in headings

    spec = {
        "openapi": "3.1.0",
        "components": {
            "securitySchemes": {"BearerAuth": {"type": "http", "scheme": "bearer"}}
        },
        "paths": {
            "/items": {
                "get": {
                    "summary": "List all items",
                    "responses": {"200": {"description": "OK"}},
                },
                "post": {
                    "summary": "Create an item",
                    "responses": {"201": {"description": "Created"}},
                },
            }
        },
    }
    spec_text = json.dumps(spec)
    spec_doc = LoadedDocument(
        document_id="api1",
        source_type="api_spec",
        document_title="openapi.json",
        content=spec_text,
        content_hash=compute_content_hash(spec_text),
    )
    api_chunks = chunker.chunk(spec_doc)
    api_headings = [c.metadata["section_heading"] for c in api_chunks]
    assert api_headings == ["Authentication", "GET /items", "POST /items"]


def test_parse_error_input() -> None:
    """Error parser extracts traceback frames, exception type, and keywords."""
    tb = (
        'Traceback (most recent call last):\n'
        '  File "app/main.py", line 42, in create_item\n'
        '    ItemModel(**payload)\n'
        'pydantic.ValidationError: 1 validation error for ItemModel: price must be > 0\n'
    )
    parsed = parse_error_input(tb)
    assert parsed.error_type == "pydantic.ValidationError"
    assert "price must be > 0" in parsed.error_message
    assert parsed.frames == ["app/main.py:42 (create_item)"]
    assert "ItemModel" in parsed.keywords

    http_err = parse_error_input("HTTP 422 Unprocessable Entity on POST /items")
    assert http_err.error_type == "HTTP_422"

    with pytest.raises(ValueError):
        parse_error_input("   ")


def test_github_loader_and_developer_intelligence_end_to_end(tmp_path: Path) -> None:
    """End-to-end Milestone 5: mocked GitHub repo -> index -> Error & API Intelligence."""
    sample_py = (
        "def validate_token(token: str) -> bool:\n"
        "    '''Raises ValueError if token does not start with dev_.'''\n"
        "    if not token.startswith('dev_'):\n"
        "        raise ValueError('Invalid token prefix: expected dev_')\n"
        "    return True\n"
    )
    sample_openapi = json.dumps(
        {
            "openapi": "3.1.0",
            "components": {
                "securitySchemes": {
                    "ApiKeyHeader": {"type": "apiKey", "in": "header", "name": "X-API-Key"}
                }
            },
            "paths": {
                "/v1/tokens": {
                    "post": {
                        "summary": "Validate a developer token",
                        "responses": {"200": {"description": "Token valid"}},
                    }
                }
            },
        }
    )

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if url == "https://api.github.com/repos/acme/devapi":
            return httpx.Response(200, json={"default_branch": "main"})
        if url == "https://api.github.com/repos/acme/devapi/commits/main":
            return httpx.Response(200, json={"sha": "deadbeef12345678"})
        if url.startswith("https://api.github.com/repos/acme/devapi/git/trees/"):
            return httpx.Response(
                200,
                json={
                    "tree": [
                        {"type": "blob", "path": "src/auth.py", "size": len(sample_py)},
                        {"type": "blob", "path": "openapi.json", "size": len(sample_openapi)},
                        {"type": "blob", "path": ".venv/ignored.py", "size": 50},
                    ]
                },
            )
        if url.endswith("/src/auth.py"):
            return httpx.Response(200, text=sample_py)
        if url.endswith("/openapi.json"):
            return httpx.Response(200, text=sample_openapi)
        return httpx.Response(404)

    settings = Settings(
        _env_file=None,
        qdrant_path=tmp_path / "qdrant",
        qdrant_collection_name="test_m5_dev",
        metadata_db_path=tmp_path / "meta.db",
        bm25_index_path=tmp_path / "bm25.json",
        min_retrieval_score=0.35,
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        gh_loader = GitHubRepoLoader(settings=settings, client=client)
        pipeline = BasicRAGPipeline(settings=settings, github_loader=gh_loader)
        try:
            summaries = pipeline.ingest_repository(
                "https://github.com/acme/devapi",
                framework="devapi",
            )
            assert len(summaries) == 2
            assert sum(s.chunks_indexed for s in summaries) >= 3

            err_engine = ErrorIntelligenceEngine(pipeline)
            err_res = err_engine.analyze(
                "ValueError: Invalid token prefix: expected dev_",
                framework="devapi",
            )
            assert err_res.parsed_error.error_type == "ValueError"
            assert err_res.rag_response.retrieved_hits
            assert "dev_" in err_res.rag_response.answer

            api_res = pipeline.ask(
                "What authentication header and endpoint are used to validate a token?",
                filters={"framework": "devapi"},
            )
            assert api_res.retrieved_hits
            assert "X-API-Key" in api_res.answer or "/v1/tokens" in api_res.answer
        finally:
            pipeline.close()
