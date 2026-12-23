"""Structure-aware chunking for Markdown, HTML, PDF, and plain text documents."""

from __future__ import annotations

import ast
import json
import re
from dataclasses import dataclass

from backend.config import Settings, get_settings
from ingestion.metadata import DocumentChunk, DocumentSection, LoadedDocument

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_FENCE_RE = re.compile(r"^(`{3,}|~{3,})")


@dataclass(frozen=True)
class _SectionBlock:
    text: str
    section_heading: str | None = None
    page_number: int | None = None


def _split_markdown_sections(content: str) -> list[_SectionBlock]:
    """Split Markdown into heading-aware sections without breaking fenced code blocks."""
    sections: list[_SectionBlock] = []
    heading_stack: list[tuple[int, str]] = []
    current_lines: list[str] = []
    active_fence: str | None = None

    def _current_heading() -> str | None:
        return " > ".join(h for _, h in heading_stack) if heading_stack else None

    def _flush() -> None:
        text = "\n".join(current_lines).strip()
        current_lines.clear()
        if text:
            sections.append(
                _SectionBlock(text=text, section_heading=_current_heading())
            )

    for line in content.splitlines():
        fence_match = _FENCE_RE.match(line.strip())
        if fence_match:
            marker = fence_match.group(1)[0]
            if active_fence is None:
                active_fence = marker
            elif active_fence == marker:
                active_fence = None
            current_lines.append(line)
            continue

        if active_fence is None:
            heading_match = _MD_HEADING_RE.match(line)
            if heading_match:
                _flush()
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                heading_stack = [(lvl, txt) for lvl, txt in heading_stack if lvl < level]
                heading_stack.append((level, title))
                current_lines.append(line)
                continue

        current_lines.append(line)

    _flush()
    return sections


def _split_python_sections(content: str) -> list[_SectionBlock]:
    """Split Python source into import context and function/class-aware blocks."""
    try:
        tree = ast.parse(content)
    except SyntaxError:
        return [_SectionBlock(text=content)]

    lines = content.splitlines()
    import_lines: list[str] = []
    sections: list[_SectionBlock] = []

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            start = node.lineno - 1
            end = (node.end_lineno or node.lineno)
            import_lines.extend(lines[start:end])

    import_header = "\n".join(import_lines).strip()
    if import_header:
        sections.append(
            _SectionBlock(text=import_header, section_heading="module_imports")
        )

    for node in tree.body:
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            start = node.lineno - 1
            if getattr(node, "decorator_list", None):
                dec_starts = [d.lineno - 1 for d in node.decorator_list]
                start = min([start, *dec_starts])
            end = node.end_lineno or node.lineno
            snippet = "\n".join(lines[start:end]).strip()
            if not snippet:
                continue
            kind = "class" if isinstance(node, ast.ClassDef) else "def"
            heading = f"{kind} {node.name}"
            if import_header and len(import_header) + len(snippet) < 1200:
                snippet = f"{import_header}\n\n{snippet}"
            sections.append(_SectionBlock(text=snippet, section_heading=heading))

    if not sections:
        return [_SectionBlock(text=content)]
    return sections


def _split_api_spec_sections(content: str) -> list[_SectionBlock]:
    """Split JSON OpenAPI/Swagger specs into auth and endpoint-aware blocks."""
    try:
        spec = json.loads(content)
    except json.JSONDecodeError:
        return [_SectionBlock(text=content)]

    if not isinstance(spec, dict) or "paths" not in spec:
        return [_SectionBlock(text=content)]

    sections: list[_SectionBlock] = []
    components = spec.get("components", {})
    security_schemes = (
        components.get("securitySchemes")
        if isinstance(components, dict)
        else None
    ) or spec.get("securityDefinitions")
    if security_schemes:
        sections.append(
            _SectionBlock(
                text=f"Authentication & Security Schemes:\n{json.dumps(security_schemes, indent=2)}",
                section_heading="Authentication",
            )
        )

    paths = spec.get("paths", {})
    http_methods = {"get", "post", "put", "patch", "delete", "options", "head"}
    if isinstance(paths, dict):
        for path, path_item in paths.items():
            if not isinstance(path_item, dict):
                continue
            for method, op in path_item.items():
                if method.lower() not in http_methods or not isinstance(op, dict):
                    continue
                heading = f"{method.upper()} {path}"
                summary = op.get("summary") or op.get("description") or ""
                endpoint_payload = {
                    "method": method.upper(),
                    "path": path,
                    "summary": summary,
                    "parameters": op.get("parameters", []),
                    "requestBody": op.get("requestBody"),
                    "responses": op.get("responses", {}),
                    "security": op.get("security"),
                }
                cleaned_payload = {
                    k: v for k, v in endpoint_payload.items() if v not in (None, [], {})
                }
                sections.append(
                    _SectionBlock(
                        text=f"Endpoint {heading}\n{json.dumps(cleaned_payload, indent=2)}",
                        section_heading=heading,
                    )
                )

    return sections or [_SectionBlock(text=content)]


def _split_into_units(text: str) -> list[str]:
    """Split text into paragraphs while keeping fenced code blocks intact."""
    units: list[str] = []
    buffer: list[str] = []
    active_fence: str | None = None

    def _flush_buffer() -> None:
        joined = "\n".join(buffer).strip()
        buffer.clear()
        if joined:
            units.append(joined)

    for line in text.splitlines():
        fence_match = _FENCE_RE.match(line.strip())
        if fence_match:
            marker = fence_match.group(1)[0]
            if active_fence is None:
                _flush_buffer()
                active_fence = marker
                buffer.append(line)
            elif active_fence == marker:
                buffer.append(line)
                _flush_buffer()
                active_fence = None
            else:
                buffer.append(line)
            continue

        if active_fence is not None:
            buffer.append(line)
            continue

        if not line.strip():
            _flush_buffer()
        else:
            buffer.append(line)

    _flush_buffer()
    return units


def _pack_units(
    units: list[str],
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Pack logical units into bounded chunks with optional paragraph overlap."""
    if not units:
        return []

    chunks: list[str] = []
    current_units: list[str] = []
    current_len = 0

    for unit in units:
        unit_len = len(unit)
        sep_len = 2 if current_units else 0

        if current_units and current_len + sep_len + unit_len > chunk_size:
            chunks.append("\n\n".join(current_units))
            # Keep trailing units up to chunk_overlap for context continuity
            overlap_units: list[str] = []
            overlap_len = 0
            if chunk_overlap > 0:
                for prev in reversed(current_units):
                    added = len(prev) + (2 if overlap_units else 0)
                    if overlap_len + added > chunk_overlap:
                        break
                    overlap_units.insert(0, prev)
                    overlap_len += added
            current_units = overlap_units
            current_len = overlap_len

        if unit_len > chunk_size and not current_units:
            # Single oversized unit (e.g., very long paragraph or code block):
            # hard-split by line boundaries if possible, else character slices.
            if "\n" in unit:
                sub_lines = unit.splitlines()
                buf: list[str] = []
                buf_len = 0
                for sl in sub_lines:
                    add = len(sl) + (1 if buf else 0)
                    if buf and buf_len + add > chunk_size:
                        chunks.append("\n".join(buf))
                        buf = [sl]
                        buf_len = len(sl)
                    else:
                        buf.append(sl)
                        buf_len += add
                if buf:
                    chunks.append("\n".join(buf))
            else:
                step = max(1, chunk_size - chunk_overlap)
                for start in range(0, unit_len, step):
                    chunks.append(unit[start : start + chunk_size])
            current_units = []
            current_len = 0
            continue

        current_units.append(unit)
        current_len += (2 if len(current_units) > 1 else 0) + unit_len

    if current_units:
        chunks.append("\n\n".join(current_units))

    return chunks


class StructureAwareChunker:
    """Chunks LoadedDocuments according to their source_type while preserving metadata."""

    def __init__(
        self,
        settings: Settings | None = None,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.chunk_size = chunk_size or self.settings.chunk_size
        self.chunk_overlap = (
            self.settings.chunk_overlap if chunk_overlap is None else chunk_overlap
        )

    def chunk(self, document: LoadedDocument) -> list[DocumentChunk]:
        """Split a LoadedDocument into structure-aware DocumentChunks."""
        if document.source_type in ("markdown", "markdown_url"):
            blocks = _split_markdown_sections(document.content)
        elif document.source_type == "python":
            blocks = _split_python_sections(document.content)
        elif document.source_type == "api_spec":
            blocks = _split_api_spec_sections(document.content)
        elif document.sections:
            blocks = [
                _SectionBlock(
                    text=sec.text,
                    section_heading=sec.section_heading,
                    page_number=sec.page_number,
                )
                for sec in document.sections
                if sec.text.strip()
            ]
        else:
            blocks = [_SectionBlock(text=document.content)]

        chunks: list[DocumentChunk] = []
        chunk_idx = 0

        for block in blocks:
            units = _split_into_units(block.text)
            packed = _pack_units(
                units,
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
            )
            for text in packed:
                chunk_id = f"{document.document_id}::chunk_{chunk_idx:04d}"
                metadata = {
                    "document_id": document.document_id,
                    "source_url": document.source_url,
                    "source_type": document.source_type,
                    "document_title": document.document_title,
                    "section_heading": block.section_heading,
                    "page_number": block.page_number,
                    "file_path": document.file_path,
                    "framework": document.framework,
                    "framework_version": document.framework_version,
                    "repository_name": document.repository_name,
                    "repository_commit": document.repository_commit,
                    "content_hash": document.content_hash,
                    "created_at": document.created_at,
                    "chunk_index": chunk_idx,
                }
                chunks.append(
                    DocumentChunk(
                        chunk_id=chunk_id,
                        document_id=document.document_id,
                        text=text,
                        metadata=metadata,
                    )
                )
                chunk_idx += 1

        return chunks
