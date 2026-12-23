"""Optional reranking stage for retrieved candidates."""

from __future__ import annotations

from typing import Protocol, Sequence

from retrieval.keyword_search import tokenize_technical_text
from retrieval.vector_search import SearchHit


class BaseReranker(Protocol):
    """Protocol for candidate rerankers."""

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        top_k: int | None = None,
    ) -> list[SearchHit]:
        """Reorder hits by relevance to query."""


class LightweightTokenReranker:
    """Zero-dependency, low-RAM reranker combining lexical coverage and RRF score."""

    def __init__(self, lexical_weight: float = 0.65) -> None:
        self.lexical_weight = lexical_weight

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        top_k: int | None = None,
    ) -> list[SearchHit]:
        if not hits:
            return []

        q_tokens = set(tokenize_technical_text(query))
        q_lower = query.lower().strip()
        max_base = max((h.score for h in hits), default=1.0) or 1.0

        rescored: list[SearchHit] = []
        for hit in hits:
            doc_tokens = set(tokenize_technical_text(hit.text))
            coverage = (
                len(q_tokens & doc_tokens) / len(q_tokens) if q_tokens else 0.0
            )
            phrase_bonus = 0.15 if q_lower and q_lower in hit.text.lower() else 0.0
            norm_base = hit.score / max_base
            combined = (
                self.lexical_weight * min(1.0, coverage + phrase_bonus)
                + (1.0 - self.lexical_weight) * norm_base
            )
            rescored.append(
                SearchHit(
                    chunk_id=hit.chunk_id,
                    score=float(combined),
                    text=hit.text,
                    metadata=hit.metadata,
                )
            )

        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored[:top_k] if top_k is not None else rescored


class CrossEncoderReranker:
    """Optional lazy-loaded cross-encoder reranker (requires sentence-transformers)."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 8,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self._model = None

    def _load_model(self) -> None:
        if self._model is not None:
            return
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "CrossEncoderReranker requires 'sentence-transformers' to be installed."
            ) from exc
        self._model = CrossEncoder(self.model_name)

    def rerank(
        self,
        query: str,
        hits: Sequence[SearchHit],
        top_k: int | None = None,
    ) -> list[SearchHit]:
        if not hits:
            return []
        self._load_model()
        pairs = [(query, h.text) for h in hits]
        scores = self._model.predict(pairs, batch_size=self.batch_size)
        rescored = [
            SearchHit(
                chunk_id=hit.chunk_id,
                score=float(score),
                text=hit.text,
                metadata=hit.metadata,
            )
            for hit, score in zip(hits, scores)
        ]
        rescored.sort(key=lambda h: h.score, reverse=True)
        return rescored[:top_k] if top_k is not None else rescored
