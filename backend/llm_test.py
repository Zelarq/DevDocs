"""Milestone 1 end-to-end verification script for DevDocs local AI infrastructure."""

from __future__ import annotations

import platform
import sys
import tempfile
from pathlib import Path

import psutil

from backend.config import get_settings
from generation.llm import OllamaLLM
from retrieval.embeddings import OllamaEmbedder
from retrieval.vector_search import QdrantVectorStore, VectorDocument


def main() -> int:
    """Verify Python, Ollama, Qwen3, Nomic embeddings, Qdrant, and semantic retrieval."""
    settings = get_settings()
    process = psutil.Process()
    mem_before_mb = process.memory_info().rss / (1024 * 1024)

    print("=== DevDocs Milestone 1: Local AI Infrastructure Check ===")
    print(f"Python: {sys.version.split()[0]} ({platform.platform()})")
    print(f"Ollama URL: {settings.ollama_base_url}")
    print(f"LLM Model: {settings.ollama_llm_model}")
    print(f"Embedding Model: {settings.ollama_embed_model}")
    print(f"Qdrant Path: {settings.qdrant_path}")

    # 1. Verify Ollama connection & models
    llm = OllamaLLM(settings=settings)
    available = llm.list_available_models()
    print(f"\n[1/5] Ollama connected. Available models: {available}")
    if not llm.verify_model(settings.ollama_llm_model):
        print(f"ERROR: LLM model '{settings.ollama_llm_model}' is missing.")
        return 1
    if not llm.verify_model(settings.ollama_embed_model):
        print(f"ERROR: Embedding model '{settings.ollama_embed_model}' is missing.")
        return 1

    # 2. Verify Qwen3 generation
    llm_resp = llm.generate(
        prompt="Reply in one short sentence: What is Reciprocal Rank Fusion in RAG?",
        system_prompt="You are a concise technical assistant.",
    )
    print(
        f"\n[2/5] LLM ({llm_resp.model}) responded in {llm_resp.elapsed_seconds:.2f}s:\n"
        f"  {llm_resp.content}"
    )

    # 3. Verify Nomic embeddings
    embedder = OllamaEmbedder(settings=settings)
    sample_docs = [
        (
            "m1_doc_rrf",
            "Reciprocal Rank Fusion (RRF) combines ranked lists from dense vector "
            "search and sparse BM25 search using 1 / (k + rank).",
            {"framework": "devdocs", "topic": "retrieval"},
        ),
        (
            "m1_doc_qdrant",
            "Qdrant stores dense vector embeddings with JSON payloads and supports "
            "local persistent storage without a separate server.",
            {"framework": "qdrant", "topic": "database"},
        ),
        (
            "m1_doc_fastapi",
            "FastAPI uses Pydantic models for request validation and generates "
            "OpenAPI schemas automatically.",
            {"framework": "fastapi", "topic": "backend"},
        ),
    ]
    embed_res = embedder.embed_documents([d[1] for d in sample_docs])
    print(
        f"\n[3/5] Embedded {len(embed_res.vectors)} docs "
        f"(dim={embed_res.dimension}) in {embed_res.elapsed_seconds:.2f}s."
    )

    # 4. Verify Qdrant local persistent storage (isolated temp dir avoids lock conflicts)
    with tempfile.TemporaryDirectory() as tmpdir:
        store_path = Path(tmpdir) / "qdrant_smoke"
        store = QdrantVectorStore(
            settings=settings,
            collection_name="devdocs_m1_smoke",
            path=store_path,
        )
        try:
            vdocs = [
                VectorDocument(
                    chunk_id=chunk_id,
                    text=text,
                    vector=vec,
                    metadata=meta,
                )
                for (chunk_id, text, meta), vec in zip(sample_docs, embed_res.vectors)
            ]
            inserted = store.upsert_documents(vdocs)
            total = store.count()
            print(
                f"\n[4/5] Qdrant upserted {inserted} points "
                f"(collection count={total})."
            )

            # 5. Verify semantic retrieval
            query_vec = embedder.embed_query("How does Qdrant store vectors locally?")
            hits = store.search(query_vector=query_vec, limit=2)
            print("\n[5/5] Top semantic retrieval results:")
            for idx, hit in enumerate(hits, start=1):
                print(f"  {idx}. [{hit.chunk_id}] score={hit.score:.4f} -> {hit.text}")

            if not hits or hits[0].chunk_id != "m1_doc_qdrant":
                print("WARNING: Expected 'm1_doc_qdrant' as top hit.")
                return 1
        finally:
            store.close()

    mem_after_mb = process.memory_info().rss / (1024 * 1024)
    sys_mem = psutil.virtual_memory()
    print(
        f"\n=== Resource Summary ===\n"
        f"Python process RSS: {mem_before_mb:.1f} MB -> {mem_after_mb:.1f} MB\n"
        f"System RAM used: {sys_mem.percent}% "
        f"({sys_mem.used / (1024**3):.2f} / {sys_mem.total / (1024**3):.2f} GB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
