"""Sparse keyword retrieval using BM25 with technical identifier tokenization."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Sequence

from rank_bm25 import BM25Okapi

from backend.config import Settings, get_settings
from retrieval.vector_search import SearchHit

_TOKEN_RE = re.compile(r"[A-Za-z0-9_.:/\-]+")
_CAMEL_SPLIT_RE = re.compile(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])")


def tokenize_technical_text(text: str) -> list[str]:
    """Tokenize text while preserving technical identifiers and adding sub-tokens.

    For example, 'APIRouter.include_router' emits 'apirouter.include_router'
    as well as 'api', 'router', 'include', 'router'.
    """
    tokens: list[str] = []
    for raw in _TOKEN_RE.findall(text):
        lowered = raw.lower().strip(".:/-")
        if not lowered:
            continue
        tokens.append(lowered)

        # Split on punctuation (., :, /, -, _) and camelCase boundaries
        parts = re.split(r"[._:/\-]+", raw)
        if len(parts) > 1 or any(c.isupper() for c in raw):
            for part in parts:
                if not part:
                    continue
                for sub in _CAMEL_SPLIT_RE.split(part):
                    sub_lower = sub.lower()
                    if sub_lower and sub_lower != lowered:
                        tokens.append(sub_lower)
    return tokens


class BM25Index:
    """In-memory and JSON-persisted BM25 keyword search index."""

    def __init__(
        self,
        settings: Settings | None = None,
        index_path: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.index_path = Path(index_path or self.settings.bm25_index_path)
        self._docs: dict[str, dict[str, Any]] = {}
        self._ordered_ids: list[str] = []
        self._bm25: BM25Okapi | None = None
        self._load_if_exists()

    def _load_if_exists(self) -> None:
        if not self.index_path.exists():
            return
        try:
            raw = json.loads(self.index_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                self._docs = raw
                self._rebuild_index()
        except Exception:
            self._docs = {}
            self._ordered_ids = []
            self._bm25 = None

    def save(self) -> None:
        """Persist the BM25 corpus to disk."""
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.index_path.write_text(
            json.dumps(self._docs, ensure_ascii=False),
            encoding="utf-8",
        )

    def _rebuild_index(self) -> None:
        self._ordered_ids = list(self._docs.keys())
        if not self._ordered_ids:
            self._bm25 = None
            return
        corpus_tokens = [
            tokenize_technical_text(self._docs[cid]["text"])
            for cid in self._ordered_ids
        ]
        self._bm25 = BM25Okapi(corpus_tokens)

    def upsert_chunks(
        self,
        chunks: Sequence[tuple[str, str, dict[str, Any]]],
        persist: bool = True,
    ) -> int:
        """Insert or update (chunk_id, text, metadata) entries in the BM25 index."""
        if not chunks:
            return 0
        for chunk_id, text, metadata in chunks:
            self._docs[chunk_id] = {
                "text": text,
                "metadata": metadata,
            }
        self._rebuild_index()
        if persist:
            self.save()
        return len(chunks)

    def count(self) -> int:
        """Return the number of indexed chunks."""
        return len(self._docs)

    def delete_by_document_id(self, document_id: str, persist: bool = True) -> int:
        """Remove all chunks belonging to document_id and rebuild the BM25 index."""
        to_remove = [
            cid
            for cid, entry in self._docs.items()
            if entry.get("metadata", {}).get("document_id") == document_id
        ]
        if not to_remove:
            return 0
        for cid in to_remove:
            del self._docs[cid]
        self._rebuild_index()
        if persist:
            self.save()
        return len(to_remove)

    def search(
        self,
        query: str,
        limit: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Search the BM25 index with optional exact-match metadata filters."""
        if self._bm25 is None or not self._ordered_ids:
            return []
        query_tokens = tokenize_technical_text(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        # On tiny corpora (e.g. <= 2 docs), BM25Okapi IDF can be 0 for all terms;
        # fall back to token-overlap counts so exact keyword matches still rank.
        if max((float(s) for s in scores), default=0.0) <= 0.0:
            q_set = set(query_tokens)
            scores = [
                float(len(q_set & set(tokenize_technical_text(self._docs[cid]["text"]))))
                for cid in self._ordered_ids
            ]

        scored_indices = sorted(
            range(len(self._ordered_ids)),
            key=lambda idx: float(scores[idx]),
            reverse=True,
        )

        hits: list[SearchHit] = []
        for idx in scored_indices:
            score = float(scores[idx])
            if score <= 0.0:
                break
            chunk_id = self._ordered_ids[idx]
            entry = self._docs[chunk_id]
            meta = entry.get("metadata", {})
            if filters and any(
                meta.get(k) != v for k, v in filters.items() if v is not None
            ):
                continue
            hits.append(
                SearchHit(
                    chunk_id=chunk_id,
                    score=score,
                    text=entry["text"],
                    metadata=dict(meta),
                )
            )
            if len(hits) >= limit:
                break

        return hits
