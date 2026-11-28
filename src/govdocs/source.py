"""Fetch GOV.UK motoring documents from GitHub at runtime."""

from __future__ import annotations

import io
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterator

from govdocs.config import AppConfig


class SourceError(Exception):
    """Raised when the document source cannot be fetched or read."""


def _tarball_url(config: AppConfig) -> str:
    """Build the GitHub tarball URL for the configured repo and ref."""
    parsed = urllib.parse.urlparse(config.docs_repo)
    parts = parsed.path.strip("/").split("/")
    if len(parts) < 2:
        raise SourceError(f"docs_repo must be owner/repo, got: {config.docs_repo}")
    owner, repo = parts[0], parts[1]
    return f"https://api.github.com/repos/{owner}/{repo}/tarball/{config.docs_ref}"


def _allowed_host(host: str | None) -> bool:
    return host in ("api.github.com", "codeload.github.com")


def fetch_tarball(config: AppConfig) -> bytes:
    """Download the GitHub tarball into memory and return raw bytes."""
    url = _tarball_url(config)
    req = urllib.request.Request(url, headers={"User-Agent": "dft-ai-engineer"})
    try:
        with urllib.request.urlopen(
            req, timeout=config.request_timeout_seconds
        ) as response:
            final_host = urllib.parse.urlparse(response.geturl()).hostname
            if not _allowed_host(final_host):
                raise SourceError(f"Unexpected host after redirect: {final_host}")
            data = response.read()
    except SourceError:
        raise
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise SourceError(f"Git ref not found: {config.docs_ref}") from exc
        if exc.code in (403, 429):
            raise SourceError("Rate limited by GitHub. Try again later.") from exc
        raise SourceError(f"GitHub request failed: {exc}") from exc
    except urllib.error.URLError as exc:
        raise SourceError(f"Could not reach GitHub: {exc}") from exc

    if len(data) > config.max_archive_bytes:
        raise SourceError(
            f"Archive too large: {len(data)} bytes (limit {config.max_archive_bytes})"
        )
    return data


def iter_documents(config: AppConfig) -> Iterator[tuple[str, str]]:
    """Yield (filename, text) for each .txt under docs_path in the tarball."""
    data = fetch_tarball(config)
    prefix = config.docs_path.strip("/") + "/"

    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue

            # GitHub tarballs prepend a root folder like AI-Eng-Exercise-main/.
            # Strip the first path component so names are relative to the repo.
            parts = member.name.split("/")
            if len(parts) > 1:
                name = "/".join(parts[1:])
            else:
                name = member.name

            if not name.startswith(prefix):
                continue
            if not name.endswith(".txt"):
                continue

            if member.size > config.max_member_bytes:
                raise SourceError(
                    f"Member too large: {member.name} ({member.size} bytes)"
                )

            extracted = tar.extractfile(member)
            if extracted is None:
                continue

            filename = name[len(prefix) :]
            text = extracted.read().decode("utf-8")
            yield filename, text
