"""Non-LLM-judge generation & RAG evaluation metrics (faithfulness, relevance, citations)."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

from retrieval.keyword_search import tokenize_technical_text

if TYPE_CHECKING:
    from backend.rag_pipeline import RAGResponse

_STOPWORDS = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "to", "of",
        "in", "on", "for", "with", "and", "or", "by", "as", "at", "from", "that",
        "this", "it", "how", "what", "when", "where", "which", "does", "do", "can",
        "use", "used", "using",
    }
)


def _content_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in tokenize_technical_text(text)
        if tok not in _STOPWORDS and len(tok) > 1
    }


def compute_token_faithfulness(answer: str, context_texts: Sequence[str]) -> float:
    """Fraction of answer content tokens supported by the retrieved context."""
    cleaned_answer = re.sub(r"\[S\d+\]", "", answer)
    ans_tokens = _content_tokens(cleaned_answer)
    if not ans_tokens:
        return 0.0
    ctx_tokens: set[str] = set()
    for ctx in context_texts:
        ctx_tokens.update(_content_tokens(ctx))
    if not ctx_tokens:
        return 0.0
    return len(ans_tokens & ctx_tokens) / len(ans_tokens)


def compute_answer_relevance(question: str, answer: str) -> float:
    """Fraction of question content tokens addressed in the generated answer."""
    q_tokens = _content_tokens(question)
    if not q_tokens:
        return 0.0
    a_tokens = _content_tokens(answer)
    return len(q_tokens & a_tokens) / len(q_tokens)


def compute_context_relevance(question: str, context_texts: Sequence[str]) -> float:
    """Fraction of question content tokens covered by the retrieved context."""
    q_tokens = _content_tokens(question)
    if not q_tokens:
        return 0.0
    ctx_tokens: set[str] = set()
    for ctx in context_texts:
        ctx_tokens.update(_content_tokens(ctx))
    return len(q_tokens & ctx_tokens) / len(q_tokens)


@dataclass(frozen=True)
class GenerationEvalResult:
    """Evaluation scores for a single RAGResponse."""

    token_faithfulness: float
    answer_relevance: float
    context_relevance: float
    citation_correctness: float
    total_seconds: float


def evaluate_rag_response(resp: RAGResponse) -> GenerationEvalResult:
    """Compute reproducible generation quality metrics for a RAGResponse."""
    ctx_texts = [h.text for h in resp.retrieved_hits]
    faith = compute_token_faithfulness(resp.answer, ctx_texts)
    ans_rel = compute_answer_relevance(resp.question, resp.answer)
    ctx_rel = compute_context_relevance(resp.question, ctx_texts)

    check = resp.verification.citation_check
    if check.invalid_ids:
        cite_score = 0.0
    elif check.valid_citations:
        cite_score = 1.0
    else:
        cite_score = 0.5 if resp.citations else 0.0

    return GenerationEvalResult(
        token_faithfulness=round(faith, 4),
        answer_relevance=round(ans_rel, 4),
        context_relevance=round(ctx_rel, 4),
        citation_correctness=cite_score,
        total_seconds=round(resp.total_seconds, 4),
    )
