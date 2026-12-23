"""End-to-end Basic RAG pipeline connecting ingestion, embeddings, Qdrant, and Ollama."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from backend.config import Settings, get_settings
from backend.conversation import ConversationManager
from evaluation.evaluate import compute_token_faithfulness
from generation.citations import Citation, build_citation_map
from generation.llm import OllamaLLM
from generation.prompts import RAG_SYSTEM_PROMPT, build_rag_prompt
from generation.verification import (
    ABSTENTION_RESPONSE,
    VerificationResult,
    has_sufficient_evidence,
    verify_answer,
)
from ingestion.chunking import StructureAwareChunker
from ingestion.document_loader import DocumentLoader
from ingestion.github_loader import GitHubRepoLoader
from ingestion.metadata import DocumentRegistry, LoadedDocument
from ingestion.url_loader import StaticURLLoader
from retrieval.embeddings import OllamaEmbedder
from retrieval.hybrid_search import HybridRetriever
from retrieval.keyword_search import BM25Index
from retrieval.multi_hop import MultiHopRetriever
from retrieval.reranker import LightweightTokenReranker
from retrieval.vector_search import QdrantVectorStore, SearchHit, VectorDocument
from retrieval.version_aware import VersionAwareRetriever


@dataclass(frozen=True)
class IngestionSummary:
    """Result of ingesting and indexing a single document."""

    document_id: str
    document_title: str
    source_type: str
    skipped_duplicate: bool
    chunks_indexed: int
    secrets_redacted: int
    elapsed_seconds: float


@dataclass(frozen=True)
class RAGResponse:
    """Structured response from the DevDocs RAG pipeline."""

    question: str
    answer: str
    citations: list[Citation]
    verification: VerificationResult
    retrieved_hits: list[SearchHit]
    retrieval_seconds: float
    generation_seconds: float
    total_seconds: float


class BasicRAGPipeline:
    """Coordinates document indexing and grounded question answering."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: OllamaEmbedder | None = None,
        vector_store: QdrantVectorStore | None = None,
        bm25_index: BM25Index | None = None,
        llm: OllamaLLM | None = None,
        registry: DocumentRegistry | None = None,
        chunker: StructureAwareChunker | None = None,
        document_loader: DocumentLoader | None = None,
        url_loader: StaticURLLoader | None = None,
        github_loader: GitHubRepoLoader | None = None,
        use_hybrid: bool = True,
    ) -> None:
        self.settings = settings or get_settings()
        self.embedder = embedder or OllamaEmbedder(self.settings)
        self.vector_store = vector_store or QdrantVectorStore(self.settings)
        self.bm25_index = bm25_index or BM25Index(self.settings)
        self.llm = llm or OllamaLLM(self.settings)
        self.registry = registry or DocumentRegistry(self.settings.metadata_db_path)
        self.chunker = chunker or StructureAwareChunker(self.settings)
        self.document_loader = document_loader or DocumentLoader(self.settings)
        self.url_loader = url_loader or StaticURLLoader(self.settings)
        self.github_loader = github_loader or GitHubRepoLoader(self.settings)
        self.use_hybrid = use_hybrid
        self.reranker = (
            LightweightTokenReranker() if self.settings.enable_reranking else None
        )
        self.hybrid_retriever = HybridRetriever(
            embedder=self.embedder,
            vector_store=self.vector_store,
            bm25_index=self.bm25_index,
            settings=self.settings,
            reranker=self.reranker,
        )
        self.version_retriever = VersionAwareRetriever(self.hybrid_retriever)
        self.multi_hop_retriever = MultiHopRetriever(self.hybrid_retriever)
        self.conversations = ConversationManager(self.settings.metadata_db_path)

    def close(self) -> None:
        """Release underlying vector store resources."""
        self.vector_store.close()

    def ingest_document(
        self,
        doc: LoadedDocument,
        incremental: bool = True,
    ) -> IngestionSummary:
        """Chunk, embed, and index a LoadedDocument with incremental update support."""
        start = time.perf_counter()
        if incremental:
            state = self.registry.upsert_record(doc)
            if state == "unchanged":
                return IngestionSummary(
                    document_id=doc.document_id,
                    document_title=doc.document_title,
                    source_type=doc.source_type,
                    skipped_duplicate=True,
                    chunks_indexed=0,
                    secrets_redacted=doc.secrets_redacted,
                    elapsed_seconds=time.perf_counter() - start,
                )
            if state == "updated":
                self.vector_store.delete_by_document_id(doc.document_id)
                self.bm25_index.delete_by_document_id(doc.document_id)
        elif self.registry.is_duplicate(doc.content_hash):
            return IngestionSummary(
                document_id=doc.document_id,
                document_title=doc.document_title,
                source_type=doc.source_type,
                skipped_duplicate=True,
                chunks_indexed=0,
                secrets_redacted=doc.secrets_redacted,
                elapsed_seconds=time.perf_counter() - start,
            )

        chunks = self.chunker.chunk(doc)
        if not chunks:
            return IngestionSummary(
                document_id=doc.document_id,
                document_title=doc.document_title,
                source_type=doc.source_type,
                skipped_duplicate=False,
                chunks_indexed=0,
                secrets_redacted=doc.secrets_redacted,
                elapsed_seconds=time.perf_counter() - start,
            )

        embed_result = self.embedder.embed_documents([c.text for c in chunks])
        vdocs = [
            VectorDocument(
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                vector=vec,
                metadata=chunk.metadata,
            )
            for chunk, vec in zip(chunks, embed_result.vectors)
        ]
        indexed = self.vector_store.upsert_documents(vdocs)
        self.bm25_index.upsert_chunks(
            [(chunk.chunk_id, chunk.text, chunk.metadata) for chunk in chunks]
        )
        if not incremental:
            self.registry.register(doc)

        return IngestionSummary(
            document_id=doc.document_id,
            document_title=doc.document_title,
            source_type=doc.source_type,
            skipped_duplicate=False,
            chunks_indexed=indexed,
            secrets_redacted=doc.secrets_redacted,
            elapsed_seconds=time.perf_counter() - start,
        )

    def ingest_file(
        self,
        file_path: str | Path,
        framework: str | None = None,
        framework_version: str | None = None,
    ) -> IngestionSummary:
        """Load and index a local PDF, HTML, Markdown, or text file."""
        doc = self.document_loader.load(
            file_path,
            framework=framework,
            framework_version=framework_version,
        )
        return self.ingest_document(doc)

    def ingest_url(
        self,
        url: str,
        framework: str | None = None,
        framework_version: str | None = None,
    ) -> IngestionSummary:
        """Fetch and index a static documentation URL."""
        doc = self.url_loader.load(
            url,
            framework=framework,
            framework_version=framework_version,
        )
        return self.ingest_document(doc)

    def ingest_repository(
        self,
        repo_url: str,
        framework: str | None = None,
        framework_version: str | None = None,
    ) -> list[IngestionSummary]:
        """Fetch and index supported files from a public GitHub repository."""
        repo_res = self.github_loader.load_repository(
            repo_url=repo_url,
            framework=framework,
            framework_version=framework_version,
        )
        return [self.ingest_document(doc) for doc in repo_res.documents]

    def ask(
        self,
        question: str,
        top_k: int | None = None,
        filters: dict[str, Any] | None = None,
    ) -> RAGResponse:
        """Retrieve relevant chunks and generate a citation-backed answer."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question must not be empty.")

        total_start = time.perf_counter()
        ret_start = time.perf_counter()
        limit = top_k or self.settings.retrieval_top_k
        if self.use_hybrid:
            hybrid_res = self.hybrid_retriever.search_hybrid(
                query=cleaned_question,
                limit=limit,
                filters=filters,
            )
            hits = hybrid_res.hits
            threshold_hits = hybrid_res.dense_hits
        else:
            query_vector = self.embedder.embed_query(cleaned_question)
            hits = self.vector_store.search(
                query_vector=query_vector,
                limit=limit,
                filters=filters,
            )
            threshold_hits = hits
        retrieval_seconds = time.perf_counter() - ret_start

        min_score = self.settings.min_retrieval_score
        if not has_sufficient_evidence(threshold_hits, min_score=min_score):
            verification = verify_answer(
                ABSTENTION_RESPONSE,
                hits=threshold_hits,
                min_score=min_score,
            )
            return RAGResponse(
                question=cleaned_question,
                answer=ABSTENTION_RESPONSE,
                citations=[],
                verification=verification,
                retrieved_hits=hits,
                retrieval_seconds=retrieval_seconds,
                generation_seconds=0.0,
                total_seconds=time.perf_counter() - total_start,
            )

        prompt = build_rag_prompt(
            question=cleaned_question,
            hits=hits,
            max_context_chars=self.settings.max_context_chars,
        )
        gen_start = time.perf_counter()
        llm_resp = self.llm.generate(
            prompt=prompt,
            system_prompt=RAG_SYSTEM_PROMPT,
        )
        generation_seconds = time.perf_counter() - gen_start

        verification = verify_answer(
            llm_resp.content,
            hits=hits,
            min_score=0.0,
        )
        citations = verification.citation_check.valid_citations
        if not citations and verification.uncertainty_label == "ungrounded_no_citations":
            # Surface retrieved sources as reference candidates even if the small model omitted [S#]
            citations = list(build_citation_map(hits).values())

        return RAGResponse(
            question=cleaned_question,
            answer=llm_resp.content,
            citations=citations,
            verification=verification,
            retrieved_hits=hits,
            retrieval_seconds=retrieval_seconds,
            generation_seconds=generation_seconds,
            total_seconds=time.perf_counter() - total_start,
        )

    def ask_advanced(
        self,
        question: str,
        session_id: str | None = None,
        framework: str | None = None,
        framework_version: str | None = None,
        multi_hop: bool = False,
        top_k: int | None = None,
    ) -> RAGResponse:
        """Answer a question with optional session context, version awareness, and multi-hop."""
        cleaned_question = question.strip()
        if not cleaned_question:
            raise ValueError("Question must not be empty.")

        retrieval_query = (
            self.conversations.contextualize_query(session_id, cleaned_question)
            if session_id
            else cleaned_question
        )

        total_start = time.perf_counter()
        ret_start = time.perf_counter()
        limit = top_k or self.settings.retrieval_top_k
        extra_warnings: list[str] = []

        if multi_hop and not framework_version:
            filters = {"framework": framework} if framework else None
            mh_res = self.multi_hop_retriever.search(
                query=retrieval_query,
                limit=limit,
                filters=filters,
            )
            hits = mh_res.hits
            threshold_hits = mh_res.dense_hits
        elif framework or framework_version:
            va_res = self.version_retriever.search(
                query=retrieval_query,
                framework=framework,
                framework_version=framework_version,
                limit=limit,
            )
            hits = va_res.hits
            threshold_hits = va_res.dense_hits
            extra_warnings.extend(va_res.warnings)
        else:
            hybrid_res = self.hybrid_retriever.search_hybrid(
                query=retrieval_query,
                limit=limit,
            )
            hits = hybrid_res.hits
            threshold_hits = hybrid_res.dense_hits

        retrieval_seconds = time.perf_counter() - ret_start
        min_score = self.settings.min_retrieval_score

        if not has_sufficient_evidence(threshold_hits, min_score=min_score):
            verification = verify_answer(
                ABSTENTION_RESPONSE,
                hits=threshold_hits,
                min_score=min_score,
            )
            if session_id:
                self.conversations.add_turn(session_id, "user", cleaned_question)
                self.conversations.add_turn(session_id, "assistant", ABSTENTION_RESPONSE)
            return RAGResponse(
                question=cleaned_question,
                answer=ABSTENTION_RESPONSE,
                citations=[],
                verification=verification,
                retrieved_hits=hits,
                retrieval_seconds=retrieval_seconds,
                generation_seconds=0.0,
                total_seconds=time.perf_counter() - total_start,
            )

        prompt = build_rag_prompt(
            question=cleaned_question,
            hits=hits,
            max_context_chars=self.settings.max_context_chars,
        )
        gen_start = time.perf_counter()
        llm_resp = self.llm.generate(
            prompt=prompt,
            system_prompt=RAG_SYSTEM_PROMPT,
        )
        generation_seconds = time.perf_counter() - gen_start

        answer_text = llm_resp.content
        if extra_warnings:
            answer_text = f"Note: {' '.join(extra_warnings)}\n\n{answer_text}"

        faithfulness = compute_token_faithfulness(
            answer_text, [h.text for h in hits]
        )
        if faithfulness < 0.25 and "insufficient evidence" not in answer_text.lower():
            answer_text = ABSTENTION_RESPONSE

        verification = verify_answer(
            answer_text,
            hits=hits,
            min_score=0.0,
        )
        citations = verification.citation_check.valid_citations
        if not citations and verification.uncertainty_label == "ungrounded_no_citations":
            citations = list(build_citation_map(hits).values())

        if session_id:
            self.conversations.add_turn(session_id, "user", cleaned_question)
            self.conversations.add_turn(session_id, "assistant", answer_text)

        return RAGResponse(
            question=cleaned_question,
            answer=answer_text,
            citations=citations,
            verification=verification,
            retrieved_hits=hits,
            retrieval_seconds=retrieval_seconds,
            generation_seconds=generation_seconds,
            total_seconds=time.perf_counter() - total_start,
        )
