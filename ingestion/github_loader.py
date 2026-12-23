"""Public GitHub repository loader with file filtering, size limits, and commit tracking."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import PurePosixPath
from urllib.parse import urlparse

import httpx

from backend.config import Settings, get_settings
from ingestion.document_loader import DocumentLoadError, build_loaded_document
from ingestion.metadata import DocumentSection, LoadedDocument

logger = logging.getLogger(__name__)

REPO_SUPPORTED_EXTENSIONS: frozenset[str] = frozenset(
    {".py", ".md", ".markdown", ".rst", ".json", ".yaml", ".yml", ".toml"}
)

EXCLUDED_DIRS: frozenset[str] = frozenset(
    {
        ".git",
        ".github",
        "venv",
        ".venv",
        "env",
        ".env",
        "node_modules",
        "__pycache__",
        "dist",
        "build",
        ".pytest_cache",
        ".mypy_cache",
        ".tox",
        ".eggs",
    }
)

EXCLUDED_FILENAMES: frozenset[str] = frozenset(
    {"package-lock.json", "yarn.lock", "pnpm-lock.yaml", "poetry.lock"}
)


class GitHubLoadError(DocumentLoadError):
    """Raised when a GitHub repository URL or API fetch fails."""


@dataclass(frozen=True)
class RepoLoadResult:
    """Loaded documents and metadata for a public GitHub repository."""

    repository_name: str
    commit_sha: str
    default_branch: str
    documents: list[LoadedDocument]
    skipped_files: int


def parse_github_url(url: str) -> tuple[str, str]:
    """Validate a public GitHub repository URL and return (owner, repo)."""
    cleaned = url.strip().rstrip("/")
    if not cleaned:
        raise GitHubLoadError("GitHub repository URL must not be empty.")

    parsed = urlparse(cleaned)
    if parsed.scheme.lower() != "https" or parsed.netloc.lower() != "github.com":
        raise GitHubLoadError(
            f"Only https://github.com/<owner>/<repo> URLs are supported: '{url}'."
        )

    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        raise GitHubLoadError(f"Missing owner or repository name in URL: '{url}'.")

    owner, repo = parts[0], parts[1]
    if repo.endswith(".git"):
        repo = repo[:-4]
    if not owner or not repo or ".." in owner or ".." in repo:
        raise GitHubLoadError(f"Invalid GitHub owner/repo in URL: '{url}'.")
    return owner, repo


def is_supported_repo_file(rel_path: str) -> bool:
    """Return True if a repository relative path passes directory and extension filters."""
    posix = PurePosixPath(rel_path)
    if any(part in EXCLUDED_DIRS or part.endswith(".egg-info") for part in posix.parts[:-1]):
        return False
    if posix.name in EXCLUDED_FILENAMES:
        return False
    return posix.suffix.lower() in REPO_SUPPORTED_EXTENSIONS


def _infer_source_type(rel_path: str, text: str) -> str:
    suffix = PurePosixPath(rel_path).suffix.lower()
    if suffix == ".py":
        return "python"
    if suffix in (".md", ".markdown"):
        return "markdown"
    if suffix == ".json":
        try:
            parsed = json.loads(text)
            if isinstance(parsed, dict) and (
                ("openapi" in parsed or "swagger" in parsed) and "paths" in parsed
            ):
                return "api_spec"
        except json.JSONDecodeError:
            pass
        return "json"
    return suffix.lstrip(".") or "text"


class GitHubRepoLoader:
    """Fetches filtered source and documentation files from public GitHub repos."""

    def __init__(
        self,
        settings: Settings | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.max_files = self.settings.max_repo_files
        self.max_file_bytes = self.settings.max_repo_file_kb * 1024
        self.max_total_bytes = self.settings.max_repo_total_mb * 1024 * 1024
        self.timeout = self.settings.http_timeout_seconds
        self._external_client = client

    def _get(self, client: httpx.Client, url: str) -> httpx.Response:
        resp = client.get(url, timeout=self.timeout, follow_redirects=True)
        resp.raise_for_status()
        return resp

    def load_repository(
        self,
        repo_url: str,
        framework: str | None = None,
        framework_version: str | None = None,
    ) -> RepoLoadResult:
        """Fetch repository metadata, commit SHA, and supported files safely."""
        owner, repo = parse_github_url(repo_url)
        repo_name = f"{owner}/{repo}"
        api_base = f"https://api.github.com/repos/{owner}/{repo}"

        owns_client = self._external_client is None
        client = self._external_client or httpx.Client(
            timeout=self.timeout,
            follow_redirects=True,
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": "DevDocs/0.1 (Public Repo Indexer)",
            },
        )

        try:
            try:
                repo_meta = self._get(client, api_base).json()
                default_branch = str(repo_meta.get("default_branch") or "main")
                commit_data = self._get(
                    client, f"{api_base}/commits/{default_branch}"
                ).json()
                commit_sha = str(commit_data.get("sha") or default_branch)
                tree_data = self._get(
                    client, f"{api_base}/git/trees/{commit_sha}?recursive=1"
                ).json()
            except httpx.HTTPError as exc:
                raise GitHubLoadError(
                    f"Failed to fetch GitHub metadata for '{repo_name}': {exc}"
                ) from exc

            entries = tree_data.get("tree", [])
            documents: list[LoadedDocument] = []
            skipped = 0
            total_bytes = 0

            for item in entries:
                if item.get("type") != "blob":
                    continue
                rel_path = str(item.get("path") or "")
                size = int(item.get("size") or 0)

                if not is_supported_repo_file(rel_path) or size <= 0 or size > self.max_file_bytes:
                    skipped += 1
                    continue
                if len(documents) >= self.max_files or total_bytes + size > self.max_total_bytes:
                    skipped += 1
                    continue

                raw_url = (
                    f"https://raw.githubusercontent.com/{owner}/{repo}/{commit_sha}/{rel_path}"
                )
                try:
                    file_resp = self._get(client, raw_url)
                except httpx.HTTPError:
                    skipped += 1
                    continue

                raw_bytes = file_resp.content
                if not raw_bytes or len(raw_bytes) > self.max_file_bytes:
                    skipped += 1
                    continue

                total_bytes += len(raw_bytes)
                text = raw_bytes.decode("utf-8", errors="replace")
                source_type = _infer_source_type(rel_path, text)
                blob_url = f"https://github.com/{owner}/{repo}/blob/{commit_sha}/{rel_path}"

                try:
                    loaded = build_loaded_document(
                        source_key=blob_url,
                        source_type=source_type,
                        document_title=f"{repo_name}:{rel_path}",
                        sections=[DocumentSection(text=text)],
                        source_url=blob_url,
                        file_path=rel_path,
                        framework=framework or repo,
                        framework_version=framework_version,
                        repository_name=repo_name,
                        repository_commit=commit_sha,
                    )
                    documents.append(loaded)
                except DocumentLoadError:
                    skipped += 1

            logger.info(
                "Loaded repo=%s sha=%s docs=%d skipped=%d",
                repo_name,
                commit_sha[:12],
                len(documents),
                skipped,
            )
            return RepoLoadResult(
                repository_name=repo_name,
                commit_sha=commit_sha,
                default_branch=default_branch,
                documents=documents,
                skipped_files=skipped,
            )
        finally:
            if owns_client:
                client.close()
