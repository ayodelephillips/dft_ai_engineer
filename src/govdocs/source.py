"""Fetch GOV.UK motoring documents from GitHub at runtime."""

from __future__ import annotations

import io
import tarfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator

from govdocs.config import AppConfig


class SourceError(Exception):
    """Raised when the document source cannot be fetched or read."""


ALLOWED_HOSTS = ("api.github.com", "codeload.github.com")


def fetch_tarball(config: AppConfig) -> bytes:
    """Download the GitHub tarball into memory and return raw bytes."""
    url = f"https://api.github.com/repos/{config.docs_repo}/tarball/{config.docs_ref}"
    req = urllib.request.Request(url, headers={"User-Agent": "dft-ai-engineer"})
    try:
        with urllib.request.urlopen(
            req, timeout=config.request_timeout_seconds
        ) as response:
            final_url = urllib.parse.urlparse(response.geturl())
            if final_url.scheme != "https" or final_url.hostname not in ALLOWED_HOSTS:
                raise SourceError(
                    f"Unexpected URL after redirect: {final_url.geturl()}"
                )
            # Read one byte past the limit so an oversized archive is detected
            # without downloading all of it.
            data = response.read(config.max_archive_bytes + 1)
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


def _read_files(
    config: AppConfig, wanted: Callable[[str], bool]
) -> Iterator[tuple[str, bytes]]:
    """Yield (repo-relative path, bytes) for each wanted file in the tarball."""
    with tarfile.open(fileobj=io.BytesIO(fetch_tarball(config))) as tar:
        for member in tar.getmembers():
            # GitHub tarballs put everything under a root folder such as
            # "owner-repo-<sha>/". Drop it so names are relative to the repo.
            name = member.name.partition("/")[2]
            if not member.isfile() or not wanted(name):
                continue
            if member.size > config.max_member_bytes:
                raise SourceError(
                    f"Member too large: {member.name} ({member.size} bytes)"
                )
            extracted = tar.extractfile(member)
            if extracted is not None:
                yield name, extracted.read()


def iter_documents(config: AppConfig) -> Iterator[tuple[str, str]]:
    """Yield (filename, text) for each .txt under docs_path in the tarball."""
    prefix = config.docs_path.strip("/") + "/"
    files = _read_files(
        config, lambda name: name.startswith(prefix) and name.endswith(".txt")
    )
    for name, data in files:
        yield name[len(prefix) :], data.decode("utf-8")


def fetch_eval_file(config: AppConfig) -> str:
    """Return the text of the evaluation CSV from the same pinned tarball."""
    for _, data in _read_files(config, lambda name: name == config.eval_file):
        # utf-8-sig drops the byte-order mark the file starts with.
        return data.decode("utf-8-sig")
    raise SourceError(f"{config.eval_file} not found in {config.docs_repo}")
