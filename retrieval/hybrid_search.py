"""Hybrid retrieval combining dense Qdrant search, sparse BM25, RRF, and reranking."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from backend.config import Settings, get_settings
from retrieval.embeddings import OllamaEmbedder
from retrieval.keyword_search import BM25Index
from retrieval.reranker import BaseReranker
from retrieval.rrf import reciprocal_rank_fusion
from retrieval.vector_search import QdrantVectorStore, SearchHit


@dataclass(frozen=True)
class HybridSearchResult:
    """Detailed output from hybrid retrieval with component timings."""

    hits: list[SearchHit]
    dense_hits: list[SearchHit]
    sparse_hits: list[SearchHit]
    fused_hits: list[SearchHit]
    reranked: bool
    elapsed_seconds: float


class HybridRetriever:
    """Provides dense, sparse, and RRF-fused hybrid retrieval with optional reranking."""

    def __init__(
        self,
        embedder: OllamaEmbedder,
        vector_store: QdrantVectorStore,
        bm25_index: BM25Index,
        settings: Settings | None = None,
        reranker: BaseReranker | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder
        self.vector_store = vector_store
        self.bm25_index = bm25_index
        self.reranker = reranker

    def search_dense(
        self,
        query: str,
        limit: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Run dense semantic vector search through Qdrant."""
        query_vec = self.embedder.embed_query(query)
        return self.vector_store.search(
            query_vector=query_vec,
            limit=limit or self.settings.retrieval_top_k,
            filters=filters,
        )

    def search_sparse(
        self,
        query: str,
        limit: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Run sparse keyword search through BM25."""
        return self.bm25_index.search(
            query=query,
            limit=limit or self.settings.retrieval_top_k,
            filters=filters,
        )

    def search_hybrid(
        self,
        query: str,
        limit: int | None = None,
        candidate_k: int | None = None,
        rrf_k: int | None = None,
        filters: dict[str, Any] | None = None,
        use_reranker: bool | None = None,
    ) -> HybridSearchResult:
        """Run dense + sparse retrieval, fuse via RRF, and optionally rerank."""
        start = time.perf_counter()
        top_k = limit or self.settings.retrieval_top_k
        cand_k = candidate_k or max(top_k, self.settings.hybrid_candidate_k)
        k_param = rrf_k or self.settings.rrf_k

        dense_hits = self.search_dense(query=query, limit=cand_k, filters=filters)
        sparse_hits = self.search_sparse(query=query, limit=cand_k, filters=filters)

        fused_hits = reciprocal_rank_fusion(
            [dense_hits, sparse_hits],
            k=k_param,
            limit=cand_k,
        )

        should_rerank = (
            self.settings.enable_reranking if use_reranker is None else use_reranker
        )
        if should_rerank and self.reranker is not None and fused_hits:
            final_hits = self.reranker.rerank(query=query, hits=fused_hits, top_k=top_k)
            reranked = True
        else:
            final_hits = fused_hits[:top_k]
            reranked = False

        return HybridSearchResult(
            hits=final_hits,
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            fused_hits=fused_hits,
            reranked=reranked,
            elapsed_seconds=time.perf_counter() - start,
        )
