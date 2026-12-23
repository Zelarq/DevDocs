"""Milestone 6 tests: version awareness, session memory, incremental indexing, multi-hop."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.config import Settings
from backend.conversation import ConversationManager
from backend.rag_pipeline import BasicRAGPipeline
from retrieval.multi_hop import decompose_query
from retrieval.vector_search import SearchHit
from retrieval.version_aware import detect_deprecations


def test_conversation_manager_isolation_and_contextualization(tmp_path: Path) -> None:
    """Sessions are strictly isolated and standalone queries are not contaminated."""
    cm = ConversationManager(tmp_path / "conv.db")
    cm.add_turn("sess_a", "user", "How does Qdrant local storage work?")
    cm.add_turn("sess_a", "assistant", "QdrantClient(path=...) persists locally.")
    cm.add_turn("sess_b", "user", "How does FastAPI APIRouter work?")

    assert cm.list_sessions() == ["sess_a", "sess_b"]
    assert len(cm.get_history("sess_a")) == 2
    assert len(cm.get_history("sess_b")) == 1

    # Referential follow-up gets contextualized
    followup = cm.contextualize_query("sess_a", "Does it support metadata filters?")
    assert "Qdrant local storage" in followup

    # Standalone detailed question is NOT contaminated
    standalone = cm.contextualize_query(
        "sess_a", "Explain how Pydantic BaseSettings loads environment variables from .env"
    )
    assert "Qdrant" not in standalone

    cm.clear_session("sess_a")
    assert cm.get_history("sess_a") == []


def test_decompose_query() -> None:
    """Multi-part questions decompose cleanly while simple queries stay intact."""
    parts = decompose_query(
        "How does FastAPI APIRouter work and how does Qdrant store vectors?"
    )
    assert len(parts) == 2
    assert "FastAPI APIRouter" in parts[0]
    assert "Qdrant" in parts[1]

    single = decompose_query("What is Qdrant?")
    assert single == ["What is Qdrant?"]


def test_detect_deprecations_only_with_evidence() -> None:
    """Deprecation notices are extracted only when explicitly stated in retrieved text."""
    hits = [
        SearchHit(
            chunk_id="c1",
            score=0.9,
            text="client.search() is deprecated in qdrant-client 1.10; use client.query_points() instead.",
            metadata={"framework": "qdrant", "framework_version": "1.10"},
        ),
        SearchHit(
            chunk_id="c2",
            score=0.8,
            text="FastAPI uses Pydantic v2 for validation.",
            metadata={"framework": "fastapi", "framework_version": "0.115"},
        ),
    ]
    notices = detect_deprecations(hits)
    assert len(notices) == 1
    assert notices[0].chunk_id == "c1"
    assert "deprecated" in notices[0].excerpt.lower()


def test_incremental_indexing_version_awareness_and_multihop_e2e(tmp_path: Path) -> None:
    """End-to-end Milestone 6: incremental update, version mismatch, session follow-up, multi-hop."""
    doc_file = tmp_path / "qdrant_notes.md"
    doc_file.write_text(
        "# Qdrant Guide\n\nUse client.search() for vector queries.",
        encoding="utf-8",
    )
    fastapi_file = tmp_path / "fastapi_notes.md"
    fastapi_file.write_text(
        "# FastAPI Guide\n\nAPIRouter organizes modular route endpoints.",
        encoding="utf-8",
    )

    settings = Settings(
        _env_file=None,
        qdrant_path=tmp_path / "qdrant",
        qdrant_collection_name="test_m6_adv",
        metadata_db_path=tmp_path / "meta.db",
        bm25_index_path=tmp_path / "bm25.json",
        min_retrieval_score=0.35,
    )
    pipeline = BasicRAGPipeline(settings=settings)
    try:
        s1 = pipeline.ingest_file(doc_file, framework="qdrant", framework_version="1.9")
        assert s1.chunks_indexed == 1
        assert pipeline.vector_store.count() == 1

        # Update the same file -> old chunk deleted, new chunk indexed (count stays 1)
        doc_file.write_text(
            "# Qdrant Guide\n\nUse client.query_points() for vector queries in 1.13.",
            encoding="utf-8",
        )
        s2 = pipeline.ingest_file(doc_file, framework="qdrant", framework_version="1.13")
        assert s2.skipped_duplicate is False
        assert pipeline.vector_store.count() == 1
        assert pipeline.bm25_index.count() == 1

        pipeline.ingest_file(fastapi_file, framework="fastapi", framework_version="0.115")

        # Version mismatch check: ask for qdrant 1.0 when only 1.13 is indexed
        va_res = pipeline.version_retriever.search(
            "query_points vector queries",
            framework="qdrant",
            framework_version="1.0",
        )
        assert va_res.version_mismatch is True
        assert "1.13" in va_res.available_versions

        # Conversational follow-up
        r1 = pipeline.ask_advanced(
            "What method does Qdrant use for vector queries?",
            session_id="dev_sess_1",
            framework="qdrant",
            framework_version="1.13",
        )
        assert "query_points" in r1.answer

        r2 = pipeline.ask_advanced(
            "Which version is it for?",
            session_id="dev_sess_1",
            framework="qdrant",
        )
        assert r2.retrieved_hits

        # Multi-hop retrieval across both docs
        mh_resp = pipeline.ask_advanced(
            "How does Qdrant run vector queries and how does FastAPI organize endpoints?",
            multi_hop=True,
        )
        retrieved_frameworks = {
            h.metadata.get("framework") for h in mh_resp.retrieved_hits
        }
        assert {"qdrant", "fastapi"}.issubset(retrieved_frameworks)
    finally:
        pipeline.close()
