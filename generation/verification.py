"""Answer verification, missing-evidence detection, and uncertainty labeling."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from generation.citations import CitationCheckResult, validate_citations
from retrieval.vector_search import SearchHit

UncertaintyLabel = Literal[
    "grounded",
    "ungrounded_no_citations",
    "invalid_citations",
    "insufficient_evidence",
]

ABSTENTION_RESPONSE = (
    "Insufficient evidence in the indexed documentation to answer this question."
)


@dataclass(frozen=True)
class VerificationResult:
    """Verification status and diagnostics for a generated RAG answer."""

    is_grounded: bool
    uncertainty_label: UncertaintyLabel
    citation_check: CitationCheckResult
    warnings: list[str]


def has_sufficient_evidence(
    hits: Sequence[SearchHit],
    min_score: float,
) -> bool:
    """Return True if at least one retrieved hit meets the minimum similarity score."""
    return any(hit.score >= min_score for hit in hits)


def verify_answer(
    answer_text: str,
    hits: Sequence[SearchHit],
    min_score: float,
) -> VerificationResult:
    """Verify that the generated answer is backed by retrieved evidence and valid citations."""
    citation_check = validate_citations(answer_text, hits)
    warnings: list[str] = []

    if not hits or not has_sufficient_evidence(hits, min_score=min_score):
        warnings.append("No retrieved chunks met the minimum similarity threshold.")
        return VerificationResult(
            is_grounded=False,
            uncertainty_label="insufficient_evidence",
            citation_check=citation_check,
            warnings=warnings,
        )

    lowered = answer_text.lower()
    if "insufficient evidence" in lowered:
        warnings.append("Model abstained due to insufficient evidence in context.")
        return VerificationResult(
            is_grounded=False,
            uncertainty_label="insufficient_evidence",
            citation_check=citation_check,
            warnings=warnings,
        )

    if citation_check.invalid_ids:
        warnings.append(
            f"Answer referenced non-existent source IDs: {citation_check.invalid_ids}."
        )
        return VerificationResult(
            is_grounded=False,
            uncertainty_label="invalid_citations",
            citation_check=citation_check,
            warnings=warnings,
        )

    if not citation_check.valid_citations:
        warnings.append("Answer did not include any [S#] source citations.")
        return VerificationResult(
            is_grounded=False,
            uncertainty_label="ungrounded_no_citations",
            citation_check=citation_check,
            warnings=warnings,
        )

    return VerificationResult(
        is_grounded=True,
        uncertainty_label="grounded",
        citation_check=citation_check,
        warnings=warnings,
    )
