"""Metadata models, text cleaning, secret redaction, and duplicate detection."""

from __future__ import annotations

import hashlib
import re
import sqlite3
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

# Common credential and secret patterns to redact before indexing or logging.
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Private key blocks
    (
        re.compile(
            r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----",
            re.MULTILINE,
        ),
        "[REDACTED_PRIVATE_KEY]",
    ),
    # AWS Access Key ID
    (re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    # GitHub tokens (classic & fine-grained)
    (re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{20,}\b"), "[REDACTED_GITHUB_TOKEN]"),
    (re.compile(r"\bgithub_pat_[A-Za-z0-9_]{20,}\b"), "[REDACTED_GITHUB_TOKEN]"),
    # OpenAI / Anthropic / generic sk- keys
    (re.compile(r"\bsk-(?:proj-|ant-)?[A-Za-z0-9_-]{20,}\b"), "[REDACTED_API_KEY]"),
    # Bearer tokens
    (
        re.compile(r"(?i)\bBearer\s+[A-Za-z0-9\-._~+/]+=*"),
        "Bearer [REDACTED_TOKEN]",
    ),
    # Key=Value style secrets (api_key, secret, password, token)
    (
        re.compile(
            r"(?i)\b(api_key|apikey|secret_key|access_token|auth_token|password|passwd)"
            r"(\s*[:=]\s*['\"]?)([^\s'\"]{8,})(['\"]?)"
        ),
        r"\1\2[REDACTED_SECRET]\4",
    ),
)


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def compute_content_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hex digest for normalized text."""
    normalized = re.sub(r"\s+", " ", text).strip()
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def redact_secrets(text: str) -> tuple[str, int]:
    """Redact common credentials/secrets from text before indexing.

    Returns the redacted text and the number of redactions applied.
    """
    redacted = text
    total_count = 0
    for pattern, replacement in _SECRET_PATTERNS:
        redacted, count = pattern.subn(replacement, redacted)
        total_count += count
    return redacted, total_count


def clean_text(text: str) -> str:
    """Normalize line endings, strip control chars, and collapse excess whitespace."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    # Remove null bytes and non-printable control chars except newline and tab
    normalized = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", normalized)
    # Trim trailing spaces on each line
    lines = [line.rstrip() for line in normalized.split("\n")]
    cleaned = "\n".join(lines)
    # Collapse 3+ consecutive newlines to 2
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


@dataclass(frozen=True)
class DocumentSection:
    """A logical section extracted from a document (e.g. PDF page, HTML/MD block)."""

    text: str
    section_heading: str | None = None
    page_number: int | None = None


@dataclass(frozen=True)
class LoadedDocument:
    """Normalized document output from a loader before chunking."""

    document_id: str
    source_type: str
    document_title: str
    content: str
    content_hash: str
    sections: list[DocumentSection] = field(default_factory=list)
    source_url: str | None = None
    file_path: str | None = None
    framework: str | None = None
    framework_version: str | None = None
    repository_name: str | None = None
    repository_commit: str | None = None
    secrets_redacted: int = 0
    created_at: str = field(default_factory=utc_now_iso)


@dataclass(frozen=True)
class DocumentChunk:
    """A structure-aware chunk ready for embedding and indexing."""

    chunk_id: str
    document_id: str
    text: str
    metadata: dict[str, Any]


class DocumentRegistry:
    """SQLite-backed registry for tracking ingested documents and duplicates."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ingested_documents (
                    content_hash TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    document_title TEXT NOT NULL,
                    source_url TEXT,
                    file_path TEXT,
                    framework TEXT,
                    framework_version TEXT,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.commit()

    def is_duplicate(self, content_hash: str) -> bool:
        """Return True if a document with this content_hash is already registered."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT 1 FROM ingested_documents WHERE content_hash = ? LIMIT 1",
                (content_hash,),
            ).fetchone()
        return row is not None

    def register(self, doc: LoadedDocument) -> bool:
        """Register a document. Returns False if duplicate, True if newly inserted."""
        if self.is_duplicate(doc.content_hash):
            return False
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO ingested_documents (
                    content_hash, document_id, source_type, document_title,
                    source_url, file_path, framework, framework_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.content_hash,
                    doc.document_id,
                    doc.source_type,
                    doc.document_title,
                    doc.source_url,
                    doc.file_path,
                    doc.framework,
                    doc.framework_version,
                    doc.created_at,
                ),
            )
            conn.commit()
        return True

    def get_document_hash(self, document_id: str) -> str | None:
        """Return the stored content_hash for a document_id, or None if not indexed."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT content_hash FROM ingested_documents WHERE document_id = ? LIMIT 1",
                (document_id,),
            ).fetchone()
        return str(row[0]) if row else None

    def upsert_record(self, doc: LoadedDocument) -> str:
        """Track incremental document state: returns 'unchanged', 'updated', or 'inserted'."""
        existing_hash = self.get_document_hash(doc.document_id)
        if existing_hash == doc.content_hash or self.is_duplicate(doc.content_hash):
            return "unchanged"
        with self._connect() as conn:
            if existing_hash is not None:
                conn.execute(
                    "DELETE FROM ingested_documents WHERE document_id = ?",
                    (doc.document_id,),
                )
            conn.execute(
                """
                INSERT INTO ingested_documents (
                    content_hash, document_id, source_type, document_title,
                    source_url, file_path, framework, framework_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    doc.content_hash,
                    doc.document_id,
                    doc.source_type,
                    doc.document_title,
                    doc.source_url,
                    doc.file_path,
                    doc.framework,
                    doc.framework_version,
                    doc.created_at,
                ),
            )
            conn.commit()
        return "updated" if existing_hash is not None else "inserted"
