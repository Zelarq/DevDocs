"""Milestone 2 tests: document loaders, URL loader, cleaning, redaction, and chunking."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest

from backend.config import Settings
from ingestion.chunking import StructureAwareChunker
from ingestion.document_loader import DocumentLoadError, DocumentLoader
from ingestion.metadata import DocumentRegistry, redact_secrets
from ingestion.url_loader import StaticURLLoader, URLLoadError, validate_documentation_url


def _build_minimal_two_page_pdf(page1_text: str, page2_text: str) -> bytes:
    """Create a minimal valid 2-page PDF with Helvetica text for pypdf testing."""
    objects: list[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    stream1 = f"BT /F1 12 Tf 72 720 Td ({page1_text}) Tj ET".encode("latin-1")
    content1_id = add_obj(
        f"<< /Length {len(stream1)} >>\nstream\n".encode("latin-1")
        + stream1
        + b"\nendstream"
    )
    stream2 = f"BT /F1 12 Tf 72 720 Td ({page2_text}) Tj ET".encode("latin-1")
    content2_id = add_obj(
        f"<< /Length {len(stream2)} >>\nstream\n".encode("latin-1")
        + stream2
        + b"\nendstream"
    )
    page1_id = add_obj(
        f"<< /Type /Page /Parent 6 0 R /MediaBox [0 0 612 792] "
        f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content1_id} 0 R >>".encode(
            "latin-1"
        )
    )
    page2_id = add_obj(
        f"<< /Type /Page /Parent 6 0 R /MediaBox [0 0 612 792] "
        f"/Resources << /Font << /F1 {font_id} 0 R >> >> /Contents {content2_id} 0 R >>".encode(
            "latin-1"
        )
    )
    pages_id = add_obj(
        f"<< /Type /Pages /Kids [{page1_id} 0 R {page2_id} 0 R] /Count 2 >>".encode(
            "latin-1"
        )
    )
    catalog_id = add_obj(f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("latin-1"))

    pdf = bytearray(b"%PDF-1.4\n")
    offsets: list[int] = [0]
    for idx, body in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{idx} 0 obj\n".encode("latin-1"))
        pdf.extend(body)
        pdf.extend(b"\nendobj\n")

    xref_pos = len(pdf)
    pdf.extend(f"xref\n0 {len(objects) + 1}\n".encode("latin-1"))
    pdf.extend(b"0000000000 65535 f \n")
    for off in offsets[1:]:
        pdf.extend(f"{off:010d} 00000 n \n".encode("latin-1"))
    pdf.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("latin-1")
    )
    return bytes(pdf)


def test_secret_redaction() -> None:
    """Common API keys, tokens, and credentials are redacted."""
    sample = (
        "OPENAI_API_KEY=sk-proj-1234567890abcdefghij123456\n"
        "GITHUB=ghp_1234567890abcdefghijklmnopqrstuv\n"
        "Authorization: Bearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.abc.def\n"
        "AWS=AKIAIOSFODNN7EXAMPLE\n"
    )
    redacted, count = redact_secrets(sample)
    assert count >= 4
    assert "sk-proj-" not in redacted
    assert "ghp_" not in redacted
    assert "eyJhbGciOi" not in redacted
    assert "AKIAIOSFODNN7EXAMPLE" not in redacted


def test_document_loader_validation_errors(tmp_path: Path) -> None:
    """Reject empty, unsupported, oversized, and path-traversal inputs."""
    settings = Settings(_env_file=None, max_file_size_mb=1)
    loader = DocumentLoader(settings=settings, allowed_root=tmp_path)

    empty_md = tmp_path / "empty.md"
    empty_md.write_text("", encoding="utf-8")
    with pytest.raises(DocumentLoadError, match="empty"):
        loader.load(empty_md)

    bad_ext = tmp_path / "archive.exe"
    bad_ext.write_bytes(b"binary")
    with pytest.raises(DocumentLoadError, match="Unsupported"):
        loader.load(bad_ext)

    oversized = tmp_path / "big.txt"
    oversized.write_bytes(b"a" * (1024 * 1024 + 10))
    with pytest.raises(DocumentLoadError, match="exceeds limit"):
        loader.load(oversized)

    with pytest.raises(DocumentLoadError, match="Path traversal"):
        loader.load(tmp_path / ".." / "escape.md")


def test_markdown_loading_and_heading_codeblock_chunking(tmp_path: Path) -> None:
    """Markdown headings build hierarchy and '#' inside code blocks does not split."""
    md_file = tmp_path / "guide.md"
    md_file.write_text(
        "# FastAPI Guide\n\n"
        "Intro paragraph.\n\n"
        "## Routing\n\n"
        "```python\n"
        "# This comment must not be treated as a heading\n"
        "@app.get('/items')\n"
        "def read_items():\n"
        "    return []\n"
        "```\n\n"
        "End of routing.\n",
        encoding="utf-8",
    )

    loader = DocumentLoader(Settings(_env_file=None))
    doc = loader.load(md_file, framework="fastapi", framework_version="0.115")
    assert doc.document_title == "FastAPI Guide"
    assert doc.framework == "fastapi"
    assert doc.framework_version == "0.115"

    chunker = StructureAwareChunker(chunk_size=500, chunk_overlap=0)
    chunks = chunker.chunk(doc)
    assert len(chunks) == 2
    assert chunks[0].metadata["section_heading"] == "FastAPI Guide"
    assert chunks[1].metadata["section_heading"] == "FastAPI Guide > Routing"
    assert "# This comment must not be treated as a heading" in chunks[1].text


def test_html_loading_and_section_chunking(tmp_path: Path) -> None:
    """HTML loader strips scripts/nav and preserves heading hierarchy."""
    html_file = tmp_path / "docs.html"
    html_file.write_text(
        "<html><head><title>Qdrant Docs</title>"
        "<script>alert('bad')</script></head>"
        "<body><nav>Menu</nav><main>"
        "<h1>Collections</h1><p>Create a collection.</p>"
        "<h2>Vectors</h2><p>Cosine distance is supported.</p>"
        "</main></body></html>",
        encoding="utf-8",
    )

    loader = DocumentLoader(Settings(_env_file=None))
    doc = loader.load(html_file, framework="qdrant")
    assert doc.document_title == "Qdrant Docs"
    assert "alert('bad')" not in doc.content
    assert "Menu" not in doc.content

    chunks = StructureAwareChunker(chunk_size=500, chunk_overlap=0).chunk(doc)
    assert len(chunks) == 2
    assert chunks[0].metadata["section_heading"] == "Collections"
    assert chunks[1].metadata["section_heading"] == "Collections > Vectors"


def test_pdf_loading_and_page_metadata(tmp_path: Path) -> None:
    """PDF loader extracts text per page and chunker preserves page_number."""
    pdf_file = tmp_path / "sample.pdf"
    pdf_file.write_bytes(
        _build_minimal_two_page_pdf(
            "Qdrant local storage guide.",
            "BM25 keyword retrieval details.",
        )
    )

    loader = DocumentLoader(Settings(_env_file=None))
    doc = loader.load(pdf_file)
    assert doc.source_type == "pdf"
    assert len(doc.sections) == 2

    chunks = StructureAwareChunker(chunk_size=500, chunk_overlap=0).chunk(doc)
    assert len(chunks) == 2
    assert chunks[0].metadata["page_number"] == 1
    assert chunks[1].metadata["page_number"] == 2
    assert "Qdrant local storage" in chunks[0].text
    assert "BM25 keyword retrieval" in chunks[1].text


def test_duplicate_detection_registry(tmp_path: Path) -> None:
    """SQLite DocumentRegistry detects duplicate content hashes across files."""
    f1 = tmp_path / "a.md"
    f2 = tmp_path / "b.md"
    content = "# Title\n\nIdentical documentation content."
    f1.write_text(content, encoding="utf-8")
    f2.write_text(content, encoding="utf-8")

    loader = DocumentLoader(Settings(_env_file=None))
    doc1 = loader.load(f1)
    doc2 = loader.load(f2)

    registry = DocumentRegistry(tmp_path / "meta.db")
    assert registry.register(doc1) is True
    assert registry.is_duplicate(doc2.content_hash) is True
    assert registry.register(doc2) is False


def test_url_validation_and_static_url_loader() -> None:
    """Validate URL safety checks and static HTML/Markdown fetching."""
    with pytest.raises(URLLoadError):
        validate_documentation_url("ftp://example.com/doc.html")
    with pytest.raises(URLLoadError):
        validate_documentation_url("http://127.0.0.1:8000/secret")
    with pytest.raises(URLLoadError):
        validate_documentation_url("http://localhost:11434/api/tags")

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/empty":
            return httpx.Response(200, content=b"", headers={"content-type": "text/html"})
        return httpx.Response(
            200,
            text="<html><title>Python Docs</title><body><h1>Asyncio</h1><p>Event loop.</p></body></html>",
            headers={"content-type": "text/html; charset=utf-8"},
        )

    transport = httpx.MockTransport(handler)
    with httpx.Client(transport=transport) as client:
        loader = StaticURLLoader(Settings(_env_file=None), client=client)
        doc = loader.load("https://docs.python.org/3/library/asyncio.html", framework="python")
        assert doc.document_title == "Python Docs"
        assert doc.source_url == "https://docs.python.org/3/library/asyncio.html"
        assert "Event loop." in doc.content

        with pytest.raises(URLLoadError, match="empty"):
            loader.load("https://docs.python.org/empty")


def test_large_document_chunking(tmp_path: Path) -> None:
    """Large documents split cleanly within chunk_size bounds."""
    large_md = tmp_path / "large.md"
    paragraphs = [f"Paragraph {i}: " + ("word " * 40) for i in range(30)]
    large_md.write_text("# Large Doc\n\n" + "\n\n".join(paragraphs), encoding="utf-8")

    doc = DocumentLoader(Settings(_env_file=None)).load(large_md)
    chunks = StructureAwareChunker(chunk_size=400, chunk_overlap=50).chunk(doc)
    assert len(chunks) > 10
    assert all(len(c.text) <= 450 for c in chunks)
