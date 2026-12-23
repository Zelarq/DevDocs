"""FastAPI backend service for DevDocs."""

from __future__ import annotations

import shutil
import tempfile
from contextlib import asynccontextmanager
from dataclasses import asdict
from pathlib import Path
from typing import Any

import psutil
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, Field

from backend.config import get_settings
from backend.rag_pipeline import BasicRAGPipeline, RAGResponse
from generation.error_intelligence import ErrorIntelligenceEngine
from generation.llm import LLMError
from ingestion.document_loader import DocumentLoadError


class URLIngestRequest(BaseModel):
    url: str = Field(..., min_length=1)
    framework: str | None = None
    framework_version: str | None = None


class GitHubIngestRequest(BaseModel):
    repo_url: str = Field(..., min_length=1)
    framework: str | None = None
    framework_version: str | None = None


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    session_id: str | None = None
    framework: str | None = None
    framework_version: str | None = None
    multi_hop: bool = False
    top_k: int | None = Field(default=None, ge=1, le=20)


class DebugRequest(BaseModel):
    error_text: str = Field(..., min_length=1)
    framework: str | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)


def _serialize_rag_response(resp: RAGResponse) -> dict[str, Any]:
    return {
        "question": resp.question,
        "answer": resp.answer,
        "uncertainty_label": resp.verification.uncertainty_label,
        "is_grounded": resp.verification.is_grounded,
        "warnings": resp.verification.warnings,
        "citations": [asdict(c) for c in resp.citations],
        "retrieved_hits": [
            {
                "chunk_id": h.chunk_id,
                "score": h.score,
                "text": h.text,
                "metadata": h.metadata,
            }
            for h in resp.retrieved_hits
        ],
        "timings": {
            "retrieval_seconds": round(resp.retrieval_seconds, 4),
            "generation_seconds": round(resp.generation_seconds, 4),
            "total_seconds": round(resp.total_seconds, 4),
        },
    }


def create_app(pipeline: BasicRAGPipeline | None = None) -> FastAPI:
    """Create and configure the FastAPI application."""
    state: dict[str, Any] = {"pipeline": pipeline}

    def get_pipeline() -> BasicRAGPipeline:
        if state["pipeline"] is None:
            state["pipeline"] = BasicRAGPipeline(get_settings())
        return state["pipeline"]

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        yield
        if state["pipeline"] is not None and pipeline is None:
            state["pipeline"].close()

    app = FastAPI(
        title="DevDocs API",
        version="1.0.0",
        description="Local-first Advanced RAG & Developer Intelligence Platform",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health() -> dict[str, Any]:
        pipe = get_pipeline()
        ollama_ok = False
        models: list[str] = []
        try:
            models = pipe.llm.list_available_models()
            ollama_ok = True
        except LLMError:
            ollama_ok = False

        mem = psutil.virtual_memory()
        return {
            "status": "ok",
            "ollama_connected": ollama_ok,
            "available_models": models,
            "llm_model": pipe.settings.ollama_llm_model,
            "embed_model": pipe.settings.ollama_embed_model,
            "context_window": pipe.settings.llm_context_window,
            "temperature": pipe.settings.llm_temperature,
            "qdrant_vectors": pipe.vector_store.count(),
            "bm25_chunks": pipe.bm25_index.count(),
            "system_ram_percent": mem.percent,
            "system_ram_used_gb": round(mem.used / (1024**3), 2),
            "system_ram_total_gb": round(mem.total / (1024**3), 2),
        }

    @app.post("/ingest/file")
    def ingest_file(
        file: UploadFile = File(...),
        framework: str | None = Form(default=None),
        framework_version: str | None = Form(default=None),
    ) -> dict[str, Any]:
        pipe = get_pipeline()
        safe_name = Path(file.filename or "upload.txt").name
        if not safe_name or safe_name in (".", ".."):
            raise HTTPException(status_code=400, detail="Invalid filename.")

        with tempfile.TemporaryDirectory() as tmpdir:
            dest = Path(tmpdir) / safe_name
            with dest.open("wb") as out:
                shutil.copyfileobj(file.file, out)
            try:
                summary = pipe.ingest_file(
                    dest,
                    framework=framework,
                    framework_version=framework_version,
                )
            except DocumentLoadError as exc:
                raise HTTPException(status_code=400, detail=str(exc)) from exc
        return asdict(summary)

    @app.post("/ingest/url")
    def ingest_url(req: URLIngestRequest) -> dict[str, Any]:
        pipe = get_pipeline()
        try:
            summary = pipe.ingest_url(
                req.url,
                framework=req.framework,
                framework_version=req.framework_version,
            )
            return asdict(summary)
        except DocumentLoadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/ingest/github")
    def ingest_github(req: GitHubIngestRequest) -> dict[str, Any]:
        pipe = get_pipeline()
        try:
            summaries = pipe.ingest_repository(
                req.repo_url,
                framework=req.framework,
                framework_version=req.framework_version,
            )
            return {
                "files_processed": len(summaries),
                "total_chunks_indexed": sum(s.chunks_indexed for s in summaries),
                "summaries": [asdict(s) for s in summaries],
            }
        except DocumentLoadError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/ask")
    def ask(req: AskRequest) -> dict[str, Any]:
        pipe = get_pipeline()
        try:
            resp = pipe.ask_advanced(
                question=req.question,
                session_id=req.session_id,
                framework=req.framework,
                framework_version=req.framework_version,
                multi_hop=req.multi_hop,
                top_k=req.top_k,
            )
            return _serialize_rag_response(resp)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/debug")
    def debug_error(req: DebugRequest) -> dict[str, Any]:
        pipe = get_pipeline()
        engine = ErrorIntelligenceEngine(pipe)
        try:
            res = engine.analyze(
                raw_error=req.error_text,
                framework=req.framework,
                top_k=req.top_k,
            )
            return {
                "parsed_error": asdict(res.parsed_error),
                "analysis": _serialize_rag_response(res.rag_response),
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/sessions")
    def list_sessions() -> dict[str, Any]:
        pipe = get_pipeline()
        return {"sessions": pipe.conversations.list_sessions()}

    @app.get("/sessions/{session_id}")
    def get_session(session_id: str) -> dict[str, Any]:
        pipe = get_pipeline()
        turns = pipe.conversations.get_history(session_id, limit=50)
        return {"session_id": session_id, "turns": [asdict(t) for t in turns]}

    @app.delete("/sessions/{session_id}")
    def delete_session(session_id: str) -> dict[str, str]:
        pipe = get_pipeline()
        pipe.conversations.clear_session(session_id)
        return {"status": "deleted", "session_id": session_id}

    return app


app = create_app()
