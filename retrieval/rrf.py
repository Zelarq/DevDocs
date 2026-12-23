"""Reciprocal Rank Fusion (RRF) for combining ranked retrieval lists."""

from __future__ import annotations

from typing import Sequence

from retrieval.vector_search import SearchHit


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[SearchHit]],
    k: int = 60,
    limit: int | None = None,
) -> list[SearchHit]:
    """Fuse multiple ranked SearchHit lists using Reciprocal Rank Fusion.

    RRF score for document d across lists L is: sum(1 / (k + rank_i(d))),
    where rank_i(d) is 1-based. Deduplicates by chunk_id.
    """
    if k <= 0:
        raise ValueError("RRF parameter k must be positive.")

    fused_scores: dict[str, float] = {}
    best_hit: dict[str, SearchHit] = {}

    for results in ranked_lists:
        seen_in_list: set[str] = set()
        for rank, hit in enumerate(results, start=1):
            if hit.chunk_id in seen_in_list:
                continue
            seen_in_list.add(hit.chunk_id)
            fused_scores[hit.chunk_id] = fused_scores.get(hit.chunk_id, 0.0) + (
                1.0 / (k + rank)
            )
            if hit.chunk_id not in best_hit:
                best_hit[hit.chunk_id] = hit

    ordered_ids = sorted(
        fused_scores.keys(),
        key=lambda cid: fused_scores[cid],
        reverse=True,
    )
    if limit is not None:
        ordered_ids = ordered_ids[:limit]

    return [
        SearchHit(
            chunk_id=cid,
            score=fused_scores[cid],
            text=best_hit[cid].text,
            metadata=best_hit[cid].metadata,
        )
        for cid in ordered_ids
    ]
