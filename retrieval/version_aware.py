"""Version-aware retrieval, mismatch detection, and evidence-backed deprecation checks."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence

from retrieval.hybrid_search import HybridRetriever
from retrieval.vector_search import SearchHit

_DEPRECATION_RE = re.compile(
    r"([^\n]*\b(?:deprecated|removed in|replaced by|use\s+[A-Za-z0-9_.()]+\s+instead)\b[^\n]*)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DeprecationNotice:
    """An evidence-backed deprecation statement extracted from a retrieved chunk."""

    chunk_id: str
    excerpt: str
    framework: str | None = None
    framework_version: str | None = None


@dataclass(frozen=True)
class VersionAwareResult:
    """Result of version-aware retrieval with mismatch and deprecation diagnostics."""

    hits: list[SearchHit]
    dense_hits: list[SearchHit]
    sparse_hits: list[SearchHit]
    requested_framework: str | None
    requested_version: str | None
    version_matched: bool
    version_mismatch: bool
    available_versions: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    deprecations: list[DeprecationNotice] = field(default_factory=list)


def detect_deprecations(hits: Sequence[SearchHit]) -> list[DeprecationNotice]:
    """Extract explicit deprecation notices only when evidenced in retrieved chunks."""
    notices: list[DeprecationNotice] = []
    seen: set[str] = set()
    for hit in hits:
        for match in _DEPRECATION_RE.finditer(hit.text):
            excerpt = match.group(1).strip()
            key = f"{hit.chunk_id}::{excerpt.lower()}"
            if key in seen:
                continue
            seen.add(key)
            notices.append(
                DeprecationNotice(
                    chunk_id=hit.chunk_id,
                    excerpt=excerpt,
                    framework=hit.metadata.get("framework"),
                    framework_version=hit.metadata.get("framework_version"),
                )
            )
    return notices


class VersionAwareRetriever:
    """Prioritizes version-matched sources and flags version mismatches."""

    def __init__(self, hybrid_retriever: HybridRetriever) -> None:
        self.hybrid_retriever = hybrid_retriever

    def search(
        self,
        query: str,
        framework: str | None = None,
        framework_version: str | None = None,
        limit: int = 5,
        extra_filters: dict[str, Any] | None = None,
    ) -> VersionAwareResult:
        """Retrieve chunks with version prioritization and mismatch detection."""
        base_filters: dict[str, Any] = dict(extra_filters or {})
        if framework:
            base_filters["framework"] = framework

        exact_filters = dict(base_filters)
        if framework_version:
            exact_filters["framework_version"] = framework_version

        primary = self.hybrid_retriever.search_hybrid(
            query=query,
            limit=limit,
            filters=exact_filters or None,
        )

        warnings: list[str] = []
        version_matched = bool(framework_version and primary.hits)
        version_mismatch = False
        final_hits = primary.hits
        dense_hits = primary.dense_hits
        sparse_hits = primary.sparse_hits

        if framework_version and not primary.hits:
            # Fall back to framework-only (or unfiltered) to check if other versions exist
            fallback = self.hybrid_retriever.search_hybrid(
                query=query,
                limit=limit,
                filters=base_filters or None,
            )
            final_hits = fallback.hits
            dense_hits = fallback.dense_hits
            sparse_hits = fallback.sparse_hits
            if final_hits:
                version_mismatch = True
                found_versions = sorted(
                    {
                        str(h.metadata["framework_version"])
                        for h in final_hits
                        if h.metadata.get("framework_version")
                    }
                )
                warnings.append(
                    f"No exact match for version '{framework_version}'. "
                    f"Showing results from available version(s): {found_versions or ['unspecified']}."
                )
        else:
            found_versions = sorted(
                {
                    str(h.metadata["framework_version"])
                    for h in final_hits
                    if h.metadata.get("framework_version")
                }
            )
            if framework_version and found_versions and framework_version not in found_versions:
                version_mismatch = True
                warnings.append(
                    f"Requested version '{framework_version}', found {found_versions}."
                )

        if not framework_version:
            found_versions = sorted(
                {
                    str(h.metadata["framework_version"])
                    for h in final_hits
                    if h.metadata.get("framework_version")
                }
            )

        deprecations = detect_deprecations(final_hits)
        return VersionAwareResult(
            hits=final_hits,
            dense_hits=dense_hits,
            sparse_hits=sparse_hits,
            requested_framework=framework,
            requested_version=framework_version,
            version_matched=version_matched,
            version_mismatch=version_mismatch,
            available_versions=found_versions,
            warnings=warnings,
            deprecations=deprecations,
        )
