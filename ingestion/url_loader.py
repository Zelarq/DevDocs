"""Static technical documentation URL loader with validation and size limits."""

from __future__ import annotations

import ipaddress
import logging
from urllib.parse import urlparse

import httpx

from backend.config import Settings, get_settings
from ingestion.document_loader import (
    DocumentLoadError,
    build_loaded_document,
    extract_html_sections,
)
from ingestion.metadata import DocumentSection, LoadedDocument

logger = logging.getLogger(__name__)


class URLLoadError(DocumentLoadError):
    """Raised when a documentation URL is invalid, unsafe, or unreachable."""


def validate_documentation_url(url: str, allow_private_hosts: bool = False) -> str:
    """Validate URL scheme and host, blocking unsafe targets by default."""
    cleaned = url.strip()
    if not cleaned:
        raise URLLoadError("URL must not be empty.")

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() not in ("http", "https"):
        raise URLLoadError(
            f"Unsupported URL scheme '{parsed.scheme}'. Only http/https are allowed."
        )
    if not parsed.netloc or not parsed.hostname:
        raise URLLoadError(f"Invalid URL '{cleaned}'.")

    if not allow_private_hosts:
        host = parsed.hostname.lower()
        if host in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
            raise URLLoadError(f"Localhost URLs are not allowed: '{host}'.")
        try:
            ip = ipaddress.ip_address(host)
            if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
                raise URLLoadError(f"Private or reserved IP URLs are not allowed: '{host}'.")
        except ValueError:
            pass  # Hostname is a domain name, not a literal IP

    return cleaned


class StaticURLLoader:
    """Fetches and normalizes a single static documentation page (no crawling)."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
        allow_private_hosts: bool = False,
    ) -> None:
        self.settings = settings or get_settings()
        self.max_bytes = self.settings.max_url_size_mb * 1024 * 1024
        self.timeout = self.settings.http_timeout_seconds
        self.allow_private_hosts = allow_private_hosts
        self._external_client = client

    def load(
        self,
        url: str,
        framework: str | None = None,
        framework_version: str | None = None,
    ) -> LoadedDocument:
        """Fetch a static documentation URL and extract normalized sections."""
        valid_url = validate_documentation_url(
            url, allow_private_hosts=self.allow_private_hosts
        )

        try:
            if self._external_client is not None:
                response = self._external_client.get(
                    valid_url, timeout=self.timeout, follow_redirects=True
                )
            else:
                with httpx.Client(
                    timeout=self.timeout,
                    follow_redirects=True,
                    headers={"User-Agent": "DevDocs/0.1 (Local Documentation Indexer)"},
                ) as client:
                    response = client.get(valid_url)
            response.raise_for_status()
        except httpx.HTTPError as exc:
            raise URLLoadError(f"Failed to fetch URL '{valid_url}': {exc}") from exc

        raw_bytes = response.content
        if not raw_bytes:
            raise URLLoadError(f"URL returned empty content: '{valid_url}'.")
        if len(raw_bytes) > self.max_bytes:
            raise URLLoadError(
                f"Response from '{valid_url}' ({len(raw_bytes)} bytes) exceeds "
                f"limit of {self.max_bytes} bytes."
            )

        content_type = response.headers.get("content-type", "").lower()
        text = raw_bytes.decode(response.encoding or "utf-8", errors="replace")
        fallback_title = urlparse(valid_url).path.rsplit("/", 1)[-1] or valid_url

        if "html" in content_type or "<html" in text[:500].lower():
            title, sections = extract_html_sections(text, fallback_title=fallback_title)
            source_type = "html_url"
        elif "markdown" in content_type or valid_url.lower().endswith((".md", ".markdown")):
            title = fallback_title
            sections = [DocumentSection(text=text)]
            source_type = "markdown_url"
        else:
            title = fallback_title
            sections = [DocumentSection(text=text)]
            source_type = "text_url"

        logger.info("Fetched static URL %s (%d bytes, type=%s)", valid_url, len(raw_bytes), source_type)

        return build_loaded_document(
            source_key=valid_url,
            source_type=source_type,
            document_title=title,
            sections=sections,
            source_url=valid_url,
            framework=framework,
            framework_version=framework_version,
        )
