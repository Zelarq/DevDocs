"""Milestone 4 tests: BM25, RRF, hybrid retrieval, reranking, and evaluation metrics."""

from __future__ import annotations

from pathlib import Path

import pytest

from backend.config import Settings
from evaluation.benchmark import run_retrieval_benchmark
from evaluation.metrics import ndcg_at_k, precision_at_k, recall_at_k, reciprocal_rank
from retrieval.keyword_search import BM25Index, tokenize_technical_text
from retrieval.reranker import CrossEncoderReranker, LightweightTokenReranker
from retrieval.rrf import reciprocal_rank_fusion
from retrieval.vector_search import SearchHit


def test_technical_tokenizer_preserves_identifiers_and_subtokens() -> None:
    """Tokenizer emits both full identifiers and split sub-tokens."""
    tokens = tokenize_technical_text("Use APIRouter.include_router with query_points")
    assert "apirouter.include_router" in tokens
    assert "api" in tokens
    assert "router" in tokens
    assert "query_points" in tokens
    assert "points" in tokens


def test_bm25_index_upsert_persist_filter_and_search(tmp_path: Path) -> None:
    """BM25Index supports persistence, metadata filters, and keyword ranking."""
    index_path = tmp_path / "bm25.json"
    settings = Settings(_env_file=None, bm25_index_path=index_path)
    idx = BM25Index(settings=settings, index_path=index_path)

    idx.upsert_chunks(
        [
            (
                "c1",
                "QdrantClient.query_points replaces deprecated search() in qdrant-client.",
                {"framework": "qdrant", "framework_version": "1.13"},
            ),
            (
                "c2",
                "FastAPI APIRouter groups modular route handlers.",
                {"framework": "fastapi", "framework_version": "0.115"},
            ),
        ]
    )
    assert idx.count() == 2

    # Reload from disk to verify persistence
    reloaded = BM25Index(settings=settings, index_path=index_path)
    assert reloaded.count() == 2

    hits = reloaded.search("query_points qdrant", limit=2)
    assert hits and hits[0].chunk_id == "c1"

    filtered = reloaded.search("query_points", limit=2, filters={"framework": "fastapi"})
    assert filtered == []

    assert reloaded.search("   ", limit=2) == []


def test_reciprocal_rank_fusion_math_and_dedup() -> None:
    """RRF fuses rankings accurately and deduplicates repeated chunk_ids."""
    dense = [
        SearchHit("a", 0.9, "A text", {}),
        SearchHit("b", 0.8, "B text", {}),
    ]
    sparse = [
        SearchHit("b", 5.0, "B text", {}),
        SearchHit("c", 3.0, "C text", {}),
    ]
    fused = reciprocal_rank_fusion([dense, sparse], k=60)
    ids = [h.chunk_id for h in fused]
    # 'b' appears in both lists (rank 2 + rank 1) so it must rank first
    assert ids[0] == "b"
    assert set(ids) == {"a", "b", "c"}
    assert fused[0].score == pytest.approx((1 / 62) + (1 / 61))

    with pytest.raises(ValueError):
        reciprocal_rank_fusion([dense], k=0)


def test_rerankers() -> None:
    """LightweightTokenReranker boosts exact technical matches; CrossEncoder fails cleanly if absent."""
    hits = [
        SearchHit("c1", 0.50, "General HTTP client overview.", {}),
        SearchHit("c2", 0.45, "Use httpx.MockTransport for deterministic HTTP testing.", {}),
    ]
    reranker = LightweightTokenReranker()
    reranked = reranker.rerank("httpx.MockTransport testing", hits, top_k=2)
    assert reranked[0].chunk_id == "c2"

    ce = CrossEncoderReranker()
    with pytest.raises(RuntimeError, match="sentence-transformers"):
        ce.rerank("test", hits)


def test_retrieval_metrics() -> None:
    """Verify Recall@K, Precision@K, MRR, and NDCG@K calculations."""
    retrieved = ["d1", "d2", "d3", "d4"]
    relevant = {"d2", "d4"}
    assert recall_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert precision_at_k(retrieved, relevant, k=2) == pytest.approx(0.5)
    assert reciprocal_rank(retrieved, relevant) == pytest.approx(0.5)
    assert 0.0 < ndcg_at_k(retrieved, relevant, k=4) < 1.0
    assert ndcg_at_k(["d2", "d4"], relevant, k=2) == pytest.approx(1.0)


def test_live_retrieval_benchmark() -> None:
    """Run the 4-strategy retrieval benchmark on the curated dataset."""
    summaries = run_retrieval_benchmark(
        dataset_path=Path("data/evaluation/m4_retrieval_benchmark.json"),
        k=3,
    )
    assert len(summaries) == 4
    by_name = {s.strategy: s for s in summaries}
    assert by_name["hybrid_rrf"].recall_at_k >= 0.85
    assert by_name["hybrid_rrf"].mrr >= 0.75
    assert by_name["hybrid_rrf_rerank"].recall_at_k >= 0.85
