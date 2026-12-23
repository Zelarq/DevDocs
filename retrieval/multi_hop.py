"""Query decomposition and multi-hop retrieval for multi-part questions."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from retrieval.hybrid_search import HybridRetriever
from retrieval.rrf import reciprocal_rank_fusion
from retrieval.vector_search import SearchHit

_SPLIT_RE = re.compile(
    r"\s*(?:;|\band\s+also\b|\bcompared\s+to\b|\bversus\b|\bvs\.?\b)\s*",
    re.IGNORECASE,
)


def decompose_query(query: str, max_subqueries: int = 3) -> list[str]:
    """Decompose a multi-part technical question into focused sub-queries."""
    cleaned = query.strip()
    if not cleaned:
        return []

    parts = [p.strip(" ?.") for p in _SPLIT_RE.split(cleaned) if p.strip(" ?.")]
    if len(parts) == 1 and " and " in cleaned.lower():
        and_parts = [
            p.strip(" ?.")
            for p in re.split(r"\s+\band\b\s+", cleaned, flags=re.IGNORECASE)
            if p.strip(" ?.")
        ]
        if len(and_parts) > 1 and all(len(p.split()) >= 3 for p in and_parts):
            parts = and_parts

    if len(parts) <= 1:
        return [cleaned]

    unique: list[str] = []
    seen: set[str] = set()
    for part in parts:
        low = part.lower()
        if low not in seen:
            seen.add(low)
            unique.append(part)
        if len(unique) >= max_subqueries:
            break

    return unique or [cleaned]


@dataclass(frozen=True)
class MultiHopResult:
    """Output of multi-hop retrieval across decomposed sub-queries."""

    subqueries: list[str]
    hits: list[SearchHit]
    dense_hits: list[SearchHit]
    sparse_hits: list[SearchHit]


class MultiHopRetriever:
    """Executes hybrid retrieval per decomposed sub-query and fuses via RRF."""

    def __init__(self, hybrid_retriever: HybridRetriever) -> None:
        self.hybrid_retriever = hybrid_retriever

    def search(
        self,
        query: str,
        limit: int = 5,
        filters: dict[str, Any] | None = None,
        max_subqueries: int = 3,
    ) -> MultiHopResult:
        """Decompose query, retrieve per hop, and fuse results with RRF."""
        subqueries = decompose_query(query, max_subqueries=max_subqueries)
        if len(subqueries) <= 1:
            res = self.hybrid_retriever.search_hybrid(
                query=query,
                limit=limit,
                filters=filters,
            )
            return MultiHopResult(
                subqueries=subqueries,
                hits=res.hits,
                dense_hits=res.dense_hits,
                sparse_hits=res.sparse_hits,
            )

        hop_lists: list[list[SearchHit]] = []
        all_dense: list[SearchHit] = []
        all_sparse: list[SearchHit] = []

        for sq in subqueries:
            res = self.hybrid_retriever.search_hybrid(
                query=sq,
                limit=limit,
                filters=filters,
            )
            hop_lists.append(res.hits)
            all_dense.extend(res.dense_hits)
            all_sparse.extend(res.sparse_hits)

        fused = reciprocal_rank_fusion(
            hop_lists,
            k=self.hybrid_retriever.settings.rrf_k,
            limit=limit,
        )
        return MultiHopResult(
            subqueries=subqueries,
            hits=fused,
            dense_hits=all_dense,
            sparse_hits=all_sparse,
        )
