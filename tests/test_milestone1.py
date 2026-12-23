"""Milestone 1 tests: config, embeddings, Qdrant local storage, and Ollama LLM."""

from __future__ import annotations

from pathlib import Path
import pytest

from backend.config import Settings
from generation.llm import LLMError, OllamaLLM
from retrieval.embeddings import EmbeddingError, OllamaEmbedder
from retrieval.vector_search import (
    QdrantVectorStore,
    VectorDocument,
    VectorStoreError,
    deterministic_point_id,
)


def test_settings_defaults() -> None:
    """Verify hardware-conservative defaults from PRD."""
    settings = Settings(_env_file=None)
    assert settings.ollama_llm_model == "qwen3:1.7b"
    assert settings.ollama_embed_model == "nomic-embed-text"
    assert settings.embedding_dimension == 768
    assert settings.llm_context_window == 2048
    assert settings.llm_temperature == 0.2


def test_deterministic_point_id_is_stable() -> None:
    """Same chunk_id always maps to the same UUID5."""
    id1 = deterministic_point_id("doc1::chunk0")
    id2 = deterministic_point_id("doc1::chunk0")
    id3 = deterministic_point_id("doc1::chunk1")
    assert id1 == id2
    assert id1 != id3


def test_embedder_rejects_empty_inputs() -> None:
    """Embedder must reject empty query or empty document list."""
    embedder = OllamaEmbedder(Settings(_env_file=None))
    with pytest.raises(EmbeddingError):
        embedder.embed_query("   ")
    with pytest.raises(EmbeddingError):
        embedder.embed_documents([])
    with pytest.raises(EmbeddingError):
        embedder.embed_documents(["valid", "   "])


def test_llm_rejects_empty_prompt() -> None:
    """LLM wrapper must reject empty prompts."""
    llm = OllamaLLM(Settings(_env_file=None))
    with pytest.raises(LLMError):
        llm.generate("   ")


def test_llm_connection_error_on_bad_host() -> None:
    """Unreachable Ollama host raises LLMError cleanly."""
    bad_settings = Settings(
        _env_file=None,
        ollama_base_url="http://127.0.0.1:59999",
        llm_request_timeout=5,
    )
    llm = OllamaLLM(bad_settings)
    with pytest.raises(LLMError):
        llm.list_available_models()


def test_qdrant_local_upsert_dedup_filter_and_dimension_check(tmp_path: Path) -> None:
    """Verify local Qdrant upsert, deduplication, filtering, and dim checks."""
    settings = Settings(_env_file=None, embedding_dimension=4, qdrant_path=tmp_path)
    store = QdrantVectorStore(
        settings=settings,
        collection_name="test_collection",
        path=tmp_path,
    )
    try:
        docs = [
            VectorDocument(
                chunk_id="chunk_a",
                text="FastAPI routing guide",
                vector=[1.0, 0.0, 0.0, 0.0],
                metadata={"framework": "fastapi", "version": "0.115"},
            ),
            VectorDocument(
                chunk_id="chunk_b",
                text="Qdrant local vector storage",
                vector=[0.0, 1.0, 0.0, 0.0],
                metadata={"framework": "qdrant", "version": "1.13"},
            ),
        ]
        assert store.upsert_documents(docs) == 2
        # Upserting same chunk_id again must not create duplicates
        assert store.upsert_documents([docs[0]]) == 1
        assert store.count() == 2

        hits = store.search(query_vector=[0.9, 0.1, 0.0, 0.0], limit=2)
        assert len(hits) == 2
        assert hits[0].chunk_id == "chunk_a"

        filtered = store.search(
            query_vector=[0.9, 0.1, 0.0, 0.0],
            limit=2,
            filters={"framework": "qdrant"},
        )
        assert len(filtered) == 1
        assert filtered[0].chunk_id == "chunk_b"

        with pytest.raises(VectorStoreError):
            store.search(query_vector=[1.0, 0.0], limit=1)
    finally:
        store.close()


def test_live_ollama_and_qdrant_semantic_retrieval(tmp_path: Path) -> None:
    """Integration test: verify live Ollama models, embeddings, Qdrant, and retrieval."""
    settings = Settings(_env_file=None, qdrant_path=tmp_path)
    llm = OllamaLLM(settings)
    assert llm.verify_model("qwen3:1.7b"), "qwen3:1.7b not found in Ollama"
    assert llm.verify_model("nomic-embed-text"), "nomic-embed-text not found in Ollama"

    resp = llm.generate("Say 'OK' and nothing else.")
    assert resp.content

    embedder = OllamaEmbedder(settings)
    texts = [
        "Python asyncio event loops manage concurrent coroutines.",
        "Qdrant is a vector similarity search engine with local persistence.",
    ]
    embed_result = embedder.embed_documents(texts)
    assert len(embed_result.vectors) == 2
    assert embed_result.dimension == 768

    store = QdrantVectorStore(
        settings=settings,
        collection_name="test_live_m1",
        path=tmp_path,
    )
    try:
        store.upsert_documents(
            [
                VectorDocument("c1", texts[0], embed_result.vectors[0], {"topic": "python"}),
                VectorDocument("c2", texts[1], embed_result.vectors[1], {"topic": "qdrant"}),
            ]
        )
        qvec = embedder.embed_query("vector similarity search engine")
        hits = store.search(qvec, limit=1)
        assert len(hits) == 1
        assert hits[0].chunk_id == "c2"
    finally:
        store.close()
