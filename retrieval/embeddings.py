"""Local embedding generation using Ollama (Nomic Embed Text)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Sequence

import ollama

from backend.config import Settings, get_settings


class EmbeddingError(RuntimeError):
    """Raised when embedding generation or validation fails."""


@dataclass(frozen=True)
class EmbeddingResult:
    """Container for generated embeddings and metadata."""

    vectors: list[list[float]]
    model: str
    dimension: int
    elapsed_seconds: float


class OllamaEmbedder:
    """Wrapper around Ollama's embedding API with batching and validation."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.model = self.settings.ollama_embed_model
        self.expected_dimension = self.settings.embedding_dimension
        self.batch_size = self.settings.embedding_batch_size
        self._client = ollama.Client(
            host=self.settings.ollama_base_url,
            timeout=self.settings.llm_request_timeout,
        )

    def embed_query(self, query: str) -> list[float]:
        """Generate and validate an embedding vector for a single query."""
        cleaned = query.strip()
        if not cleaned:
            raise EmbeddingError("Query text must not be empty.")
        result = self.embed_documents([cleaned])
        return result.vectors[0]

    def embed_documents(self, texts: Sequence[str]) -> EmbeddingResult:
        """Generate embeddings in batches with dimension validation."""
        if not texts:
            raise EmbeddingError("Input texts must not be empty.")

        cleaned_texts = [t.strip() for t in texts]
        if any(not t for t in cleaned_texts):
            raise EmbeddingError("All input texts must be non-empty.")

        all_vectors: list[list[float]] = []
        start = time.perf_counter()

        try:
            for i in range(0, len(cleaned_texts), self.batch_size):
                batch = cleaned_texts[i : i + self.batch_size]
                response = self._client.embed(model=self.model, input=batch)
                embeddings = response.get("embeddings")
                if not embeddings or len(embeddings) != len(batch):
                    raise EmbeddingError(
                        f"Unexpected embedding count from model '{self.model}'."
                    )
                for vec in embeddings:
                    if len(vec) != self.expected_dimension:
                        raise EmbeddingError(
                            f"Dimension mismatch for '{self.model}': "
                            f"expected {self.expected_dimension}, got {len(vec)}."
                        )
                    all_vectors.append([float(x) for x in vec])
        except EmbeddingError:
            raise
        except Exception as exc:
            raise EmbeddingError(
                f"Failed to generate embeddings with '{self.model}': {exc}"
            ) from exc

        elapsed = time.perf_counter() - start
        return EmbeddingResult(
            vectors=all_vectors,
            model=self.model,
            dimension=self.expected_dimension,
            elapsed_seconds=elapsed,
        )
