"""Local document loaders for PDF, HTML, and Markdown files."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from bs4 import BeautifulSoup, Tag
from pypdf import PdfReader

from backend.config import Settings, get_settings
from ingestion.metadata import (
    DocumentSection,
    LoadedDocument,
    clean_text,
    compute_content_hash,
    redact_secrets,
)

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".pdf", ".html", ".htm", ".md", ".markdown", ".txt"}
)


class DocumentLoadError(RuntimeError):
    """Raised when a document fails validation or extraction."""


def _make_document_id(source_key: str) -> str:
    return str(uuid.uuid5(uuid.NAMESPACE_URL, source_key))


def extract_html_sections(html: str, fallback_title: str) -> tuple[str, list[DocumentSection]]:
    """Extract document title and heading-aware sections from HTML."""
    soup = BeautifulSoup(html, "html.parser")

    for tag in soup(["script", "style", "noscript", "svg", "nav", "footer"]):
        tag.decompose()

    title_tag = soup.find("title")
    title = clean_text(title_tag.get_text()) if title_tag else ""
    if not title:
        h1 = soup.find("h1")
        title = clean_text(h1.get_text()) if h1 else fallback_title

    root = soup.find("main") or soup.find("article") or soup.body or soup
    sections: list[DocumentSection] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []

    def _current_heading() -> str | None:
        if not heading_stack:
            return None
        return " > ".join(h for _, h in heading_stack)

    def _flush() -> None:
        text = clean_text("\n".join(current_lines))
        current_lines.clear()
        if text:
            sections.append(
                DocumentSection(text=text, section_heading=_current_heading())
            )

    block_tags = ("h1", "h2", "h3", "h4", "p", "pre", "li", "blockquote", "td", "th")
    for elem in root.find_all(block_tags):
        if not isinstance(elem, Tag):
            continue
        # Skip nested blocks whose text is already captured by a parent block
        if elem.find_parent(block_tags) is not None and elem.name not in ("h1", "h2", "h3", "h4"):
            continue

        if elem.name in ("h1", "h2", "h3", "h4"):
            _flush()
            level = int(elem.name[1])
            heading_text = clean_text(elem.get_text(" ", strip=True))
            if heading_text:
                heading_stack = [(lvl, txt) for lvl, txt in heading_stack if lvl < level]
                heading_stack.append((level, heading_text))
        elif elem.name == "pre":
            code_text = elem.get_text().strip("\n")
            if code_text:
                current_lines.append(f"```\n{code_text}\n```")
        else:
            line = clean_text(elem.get_text(" ", strip=True))
            if line:
                current_lines.append(line)

    _flush()

    if not sections:
        raw_text = clean_text(root.get_text("\n", strip=True))
        if raw_text:
            sections.append(DocumentSection(text=raw_text, section_heading=None))

    return title or fallback_title, sections


def build_loaded_document(
    *,
    source_key: str,
    source_type: str,
    document_title: str,
    sections: list[DocumentSection],
    source_url: str | None = None,
    file_path: str | None = None,
    framework: str | None = None,
    framework_version: str | None = None,
    repository_name: str | None = None,
    repository_commit: str | None = None,
) -> LoadedDocument:
    """Clean, redact secrets, hash, and assemble a LoadedDocument."""
    redacted_sections: list[DocumentSection] = []
    total_redactions = 0

    for sec in sections:
        cleaned = clean_text(sec.text)
        if not cleaned:
            continue
        redacted, count = redact_secrets(cleaned)
        total_redactions += count
        redacted_sections.append(
            DocumentSection(
                text=redacted,
                section_heading=sec.section_heading,
                page_number=sec.page_number,
            )
        )

    full_content = "\n\n".join(sec.text for sec in redacted_sections).strip()
    if not full_content:
        raise DocumentLoadError(f"No extractable text found in '{source_key}'.")

    doc_id = _make_document_id(source_key)
    content_hash = compute_content_hash(full_content)

    if total_redactions > 0:
        logger.warning(
            "Redacted %d potential secret(s) during ingestion of %s (%s).",
            total_redactions,
            doc_id,
            source_type,
        )
    logger.info(
        "Loaded document id=%s type=%s sections=%d hash=%s",
        doc_id,
        source_type,
        len(redacted_sections),
        content_hash[:12],
    )

    return LoadedDocument(
        document_id=doc_id,
        source_type=source_type,
        document_title=document_title,
        content=full_content,
        content_hash=content_hash,
        sections=redacted_sections,
        source_url=source_url,
        file_path=file_path,
        framework=framework,
        framework_version=framework_version,
        repository_name=repository_name,
        repository_commit=repository_commit,
        secrets_redacted=total_redactions,
    )


class DocumentLoader:
    """Validates and extracts text + metadata from local documentation files."""

    def __init__(
        self,
        settings: Settings | None = None,
        allowed_root: Path | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.max_bytes = self.settings.max_file_size_mb * 1024 * 1024
        self.allowed_root = allowed_root.resolve() if allowed_root else None

    def _validate_path(self, file_path: Path) -> Path:
        if ".." in file_path.parts:
            raise DocumentLoadError(f"Path traversal is not allowed: '{file_path}'.")

        resolved = file_path.resolve()
        if self.allowed_root is not None:
            try:
                resolved.relative_to(self.allowed_root)
            except ValueError as exc:
                raise DocumentLoadError(
                    f"File '{resolved}' is outside allowed root '{self.allowed_root}'."
                ) from exc

        if not resolved.exists() or not resolved.is_file():
            raise DocumentLoadError(f"File does not exist: '{resolved}'.")

        suffix = resolved.suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise DocumentLoadError(
                f"Unsupported file type '{suffix}'. "
                f"Supported: {sorted(SUPPORTED_EXTENSIONS)}"
            )

        size = resolved.stat().st_size
        if size == 0:
            raise DocumentLoadError(f"File is empty: '{resolved}'.")
        if size > self.max_bytes:
            raise DocumentLoadError(
                f"File '{resolved.name}' ({size} bytes) exceeds limit "
                f"of {self.max_bytes} bytes."
            )
        return resolved

    def load(
        self,
        file_path: str | Path,
        framework: str | None = None,
        framework_version: str | None = None,
    ) -> LoadedDocument:
        """Load and normalize a local PDF, HTML, Markdown, or text file."""
        resolved = self._validate_path(Path(file_path))
        suffix = resolved.suffix.lower()
        source_key = f"file://{resolved.as_posix()}"

        if suffix == ".pdf":
            sections, title = self._extract_pdf(resolved)
            source_type = "pdf"
        elif suffix in (".html", ".htm"):
            raw = resolved.read_text(encoding="utf-8", errors="replace")
            title, sections = extract_html_sections(raw, fallback_title=resolved.stem)
            source_type = "html"
        else:
            raw = resolved.read_text(encoding="utf-8", errors="replace")
            title = self._extract_markdown_title(raw, fallback=resolved.stem)
            sections = [DocumentSection(text=raw)]
            source_type = "markdown" if suffix in (".md", ".markdown") else "text"

        return build_loaded_document(
            source_key=source_key,
            source_type=source_type,
            document_title=title,
            sections=sections,
            file_path=str(resolved),
            framework=framework,
            framework_version=framework_version,
        )

    @staticmethod
    def _extract_pdf(path: Path) -> tuple[list[DocumentSection], str]:
        try:
            reader = PdfReader(str(path))
        except Exception as exc:
            raise DocumentLoadError(f"Failed to open PDF '{path.name}': {exc}") from exc

        sections: list[DocumentSection] = []
        for idx, page in enumerate(reader.pages, start=1):
            try:
                text = page.extract_text() or ""
            except Exception as exc:
                logger.warning("Failed to extract page %d of %s: %s", idx, path.name, exc)
                continue
            cleaned = clean_text(text)
            if cleaned:
                sections.append(DocumentSection(text=cleaned, page_number=idx))

        meta_title = ""
        if reader.metadata and getattr(reader.metadata, "title", None):
            meta_title = clean_text(str(reader.metadata.title))
        return sections, meta_title or path.stem

    @staticmethod
    def _extract_markdown_title(text: str, fallback: str) -> str:
        for line in text.splitlines():
            stripped = line.strip()
            if stripped.startswith("# "):
                candidate = clean_text(stripped[2:])
                if candidate:
                    return candidate
        return fallback
