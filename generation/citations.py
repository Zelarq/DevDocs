"""Citation extraction, formatting, and validation against retrieved chunks."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Sequence

from retrieval.vector_search import SearchHit

_CITATION_RE = re.compile(r"\[S(\d+)\]")


@dataclass(frozen=True)
class Citation:
    """A validated source citation backed by a retrieved SearchHit."""

    citation_id: str
    chunk_id: str
    document_title: str
    score: float
    source_url: str | None = None
    file_path: str | None = None
    section_heading: str | None = None
    page_number: int | None = None
    framework: str | None = None
    framework_version: str | None = None


@dataclass(frozen=True)
class CitationCheckResult:
    """Outcome of validating citations in a generated answer."""

    cited_ids: list[str]
    valid_citations: list[Citation]
    invalid_ids: list[str]


def build_citation_map(hits: Sequence[SearchHit]) -> dict[str, Citation]:
    """Map [S1], [S2], ... labels to structured Citation records."""
    mapping: dict[str, Citation] = {}
    for idx, hit in enumerate(hits, start=1):
        cid = f"S{idx}"
        meta = hit.metadata
        mapping[cid] = Citation(
            citation_id=cid,
            chunk_id=hit.chunk_id,
            document_title=str(meta.get("document_title") or "Untitled Document"),
            score=hit.score,
            source_url=meta.get("source_url"),
            file_path=meta.get("file_path"),
            section_heading=meta.get("section_heading"),
            page_number=meta.get("page_number"),
            framework=meta.get("framework"),
            framework_version=meta.get("framework_version"),
        )
    return mapping


def validate_citations(
    answer_text: str,
    hits: Sequence[SearchHit],
) -> CitationCheckResult:
    """Extract [S#] citations from an answer and validate them against retrieved hits."""
    citation_map = build_citation_map(hits)
    raw_nums = _CITATION_RE.findall(answer_text)

    seen: set[str] = set()
    cited_ids: list[str] = []
    valid_citations: list[Citation] = []
    invalid_ids: list[str] = []

    for num in raw_nums:
        cid = f"S{num}"
        if cid in seen:
            continue
        seen.add(cid)
        cited_ids.append(cid)
        if cid in citation_map:
            valid_citations.append(citation_map[cid])
        else:
            invalid_ids.append(cid)

    return CitationCheckResult(
        cited_ids=cited_ids,
        valid_citations=valid_citations,
        invalid_ids=invalid_ids,
    )
