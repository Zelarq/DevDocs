"""Local persistent vector storage and semantic search via Qdrant."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    FieldCondition,
    Filter,
    MatchValue,
    PointStruct,
    VectorParams,
)

from backend.config import Settings, get_settings

DEVDOCS_UUID_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")


class VectorStoreError(RuntimeError):
    """Raised when Qdrant storage or retrieval operations fail."""


@dataclass(frozen=True)
class VectorDocument:
    """A document chunk with text, vector, and metadata."""

    chunk_id: str
    text: str
    vector: list[float]
    metadata: dict[str, Any]


@dataclass(frozen=True)
class SearchHit:
    """A retrieved document chunk with similarity score."""

    chunk_id: str
    score: float
    text: str
    metadata: dict[str, Any]


def deterministic_point_id(key: str) -> str:
    """Return a stable UUID string for a chunk key to prevent duplicates."""
    return str(uuid.uuid5(DEVDOCS_UUID_NAMESPACE, key))


class QdrantVectorStore:
    """Local persistent Qdrant vector store."""

    def __init__(
        self,
        settings: Settings | None = None,
        collection_name: str | None = None,
        path: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.collection_name = collection_name or self.settings.qdrant_collection_name
        self.path = Path(path or self.settings.qdrant_path)
        self.dimension = self.settings.embedding_dimension
        self.path.mkdir(parents=True, exist_ok=True)
        self._client = QdrantClient(path=str(self.path))

    def close(self) -> None:
        """Close the local Qdrant client cleanly."""
        self._client.close()

    def ensure_collection(self) -> None:
        """Create the collection if it does not exist, or validate its dimension."""
        try:
            if not self._client.collection_exists(self.collection_name):
                self._client.create_collection(
                    collection_name=self.collection_name,
                    vectors_config=VectorParams(
                        size=self.dimension,
                        distance=Distance.COSINE,
                    ),
                )
                return

            info = self._client.get_collection(self.collection_name)
            vectors_cfg = info.config.params.vectors
            existing_size = getattr(vectors_cfg, "size", None)
            if existing_size is not None and existing_size != self.dimension:
                raise VectorStoreError(
                    f"Collection '{self.collection_name}' has dimension "
                    f"{existing_size}, expected {self.dimension}."
                )
        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialize Qdrant collection '{self.collection_name}': {exc}"
            ) from exc

    def upsert_documents(self, documents: Sequence[VectorDocument]) -> int:
        """Insert or update document vectors in Qdrant."""
        if not documents:
            return 0

        self.ensure_collection()
        points: list[PointStruct] = []
        for doc in documents:
            if len(doc.vector) != self.dimension:
                raise VectorStoreError(
                    f"Vector dimension mismatch for chunk '{doc.chunk_id}': "
                    f"expected {self.dimension}, got {len(doc.vector)}."
                )
            payload = {
                "chunk_id": doc.chunk_id,
                "text": doc.text,
                "embedding_model": self.settings.ollama_embed_model,
                **doc.metadata,
            }
            points.append(
                PointStruct(
                    id=deterministic_point_id(doc.chunk_id),
                    vector=doc.vector,
                    payload=payload,
                )
            )

        try:
            self._client.upsert(
                collection_name=self.collection_name,
                points=points,
                wait=True,
            )
            return len(points)
        except Exception as exc:
            raise VectorStoreError(f"Failed to upsert documents: {exc}") from exc

    def search(
        self,
        query_vector: Sequence[float],
        limit: int = 5,
        filters: dict[str, Any] | None = None,
    ) -> list[SearchHit]:
        """Search Qdrant for the most similar chunks."""
        if len(query_vector) != self.dimension:
            raise VectorStoreError(
                f"Query vector dimension mismatch: "
                f"expected {self.dimension}, got {len(query_vector)}."
            )

        self.ensure_collection()
        qdrant_filter = None
        if filters:
            conditions = [
                FieldCondition(key=k, match=MatchValue(value=v))
                for k, v in filters.items()
                if v is not None
            ]
            if conditions:
                qdrant_filter = Filter(must=conditions)

        try:
            response = self._client.query_points(
                collection_name=self.collection_name,
                query=list(query_vector),
                query_filter=qdrant_filter,
                limit=limit,
                with_payload=True,
            )
        except Exception as exc:
            raise VectorStoreError(f"Vector search failed: {exc}") from exc

        hits: list[SearchHit] = []
        for point in response.points:
            payload = dict(point.payload or {})
            text = str(payload.pop("text", ""))
            chunk_id = str(payload.pop("chunk_id", point.id))
            hits.append(
                SearchHit(
                    chunk_id=chunk_id,
                    score=float(point.score),
                    text=text,
                    metadata=payload,
                )
            )
        return hits

    def count(self) -> int:
        """Return the number of points stored in the collection."""
        self.ensure_collection()
        result = self._client.count(collection_name=self.collection_name, exact=True)
        return int(result.count)

    def delete_by_document_id(self, document_id: str) -> None:
        """Delete all vector points belonging to a given document_id."""
        self.ensure_collection()
        try:
            self._client.delete(
                collection_name=self.collection_name,
                points_selector=Filter(
                    must=[
                        FieldCondition(
                            key="document_id",
                            match=MatchValue(value=document_id),
                        )
                    ]
                ),
                wait=True,
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to delete points for document_id '{document_id}': {exc}"
            ) from exc
