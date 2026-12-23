"""Retrieval benchmark comparing Dense, BM25, Hybrid RRF, and Hybrid + Rerank."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path
from typing import Callable

from backend.config import Settings
from evaluation.metrics import (
    RetrievalBenchmarkSummary,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from retrieval.embeddings import OllamaEmbedder
from retrieval.hybrid_search import HybridRetriever
from retrieval.keyword_search import BM25Index
from retrieval.reranker import LightweightTokenReranker
from retrieval.vector_search import QdrantVectorStore, SearchHit, VectorDocument


def run_retrieval_benchmark(
    dataset_path: Path = Path("data/evaluation/m4_retrieval_benchmark.json"),
    k: int = 3,
) -> list[RetrievalBenchmarkSummary]:
    """Run all 4 retrieval strategies on the benchmark dataset and return metrics."""
    payload = json.loads(dataset_path.read_text(encoding="utf-8"))
    corpus = payload["corpus"]
    queries = payload["queries"]

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        settings = Settings(
            _env_file=None,
            qdrant_path=tmp / "qdrant",
            qdrant_collection_name="m4_benchmark",
            bm25_index_path=tmp / "bm25.json",
        )
        embedder = OllamaEmbedder(settings)
        store = QdrantVectorStore(settings, collection_name="m4_benchmark", path=tmp / "qdrant")
        bm25 = BM25Index(settings, index_path=tmp / "bm25.json")
        reranker = LightweightTokenReranker()
        retriever = HybridRetriever(
            embedder=embedder,
            vector_store=store,
            bm25_index=bm25,
            settings=settings,
            reranker=reranker,
        )

        try:
            texts = [item["text"] for item in corpus]
            embed_res = embedder.embed_documents(texts)
            vdocs = [
                VectorDocument(
                    chunk_id=item["chunk_id"],
                    text=item["text"],
                    vector=vec,
                    metadata=item["metadata"],
                )
                for item, vec in zip(corpus, embed_res.vectors)
            ]
            store.upsert_documents(vdocs)
            bm25.upsert_chunks(
                [(item["chunk_id"], item["text"], item["metadata"]) for item in corpus],
                persist=False,
            )

            strategies: list[tuple[str, Callable[[str], list[SearchHit]]]] = [
                ("dense_only", lambda q: retriever.search_dense(q, limit=k)),
                ("bm25_only", lambda q: retriever.search_sparse(q, limit=k)),
                (
                    "hybrid_rrf",
                    lambda q: retriever.search_hybrid(
                        q, limit=k, candidate_k=8, use_reranker=False
                    ).hits,
                ),
                (
                    "hybrid_rrf_rerank",
                    lambda q: retriever.search_hybrid(
                        q, limit=k, candidate_k=8, use_reranker=True
                    ).hits,
                ),
            ]

            summaries: list[RetrievalBenchmarkSummary] = []
            for name, fn in strategies:
                recalls: list[float] = []
                precisions: list[float] = []
                mrrs: list[float] = []
                ndcgs: list[float] = []
                latencies_ms: list[float] = []

                for q_item in queries:
                    q_text = q_item["query"]
                    relevant = set(q_item["relevant_ids"])
                    t0 = time.perf_counter()
                    hits = fn(q_text)
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                    ids = [h.chunk_id for h in hits]

                    recalls.append(recall_at_k(ids, relevant, k))
                    precisions.append(precision_at_k(ids, relevant, k))
                    mrrs.append(reciprocal_rank(ids, relevant))
                    ndcgs.append(ndcg_at_k(ids, relevant, k))

                n = len(queries)
                summaries.append(
                    RetrievalBenchmarkSummary(
                        strategy=name,
                        num_queries=n,
                        k=k,
                        recall_at_k=sum(recalls) / n,
                        precision_at_k=sum(precisions) / n,
                        mrr=sum(mrrs) / n,
                        ndcg_at_k=sum(ndcgs) / n,
                        avg_latency_ms=sum(latencies_ms) / n,
                    )
                )
            return summaries
        finally:
            store.close()


def main() -> int:
    summaries = run_retrieval_benchmark(k=3)
    print("=== DevDocs Milestone 4: Retrieval Benchmark (k=3) ===")
    print(
        f"{'Strategy':<20} {'Recall@3':>9} {'Prec@3':>8} {'MRR':>8} {'NDCG@3':>8} {'Avg(ms)':>9}"
    )
    print("-" * 66)
    for s in summaries:
        print(
            f"{s.strategy:<20} {s.recall_at_k:>9.4f} {s.precision_at_k:>8.4f} "
            f"{s.mrr:>8.4f} {s.ndcg_at_k:>8.4f} {s.avg_latency_ms:>9.1f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
