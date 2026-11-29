"""Tests for source.py using an in-memory tar archive and a fake HTTP response."""

from __future__ import annotations

import io
import tarfile
import urllib.error
import urllib.request
from email.message import Message
from typing import Any, Self

import pytest

from govdocs.config import AppConfig
from govdocs.source import (
    SourceError,
    fetch_eval_file,
    fetch_tarball,
    iter_documents,
)

CODELOAD_URL = "https://codeload.github.com/owner/repo/legacy.tar.gz/abc123"


def _make_tarball(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:gz") as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
    return buffer.getvalue()


class FakeResponse:
    def __init__(self, data: bytes, url: str = CODELOAD_URL) -> None:
        self._data = data
        self._url = url

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        return None

    def geturl(self) -> str:
        return self._url

    def read(self, size: int = -1) -> bytes:
        return self._data if size < 0 else self._data[:size]


def _serve(monkeypatch: pytest.MonkeyPatch, response: FakeResponse) -> None:
    def fake_urlopen(*args: Any, **kwargs: Any) -> FakeResponse:
        return response

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)


def _fail_with(monkeypatch: pytest.MonkeyPatch, code: int) -> None:
    def fake_urlopen(*args: Any, **kwargs: Any) -> FakeResponse:
        raise urllib.error.HTTPError(CODELOAD_URL, code, "error", Message(), None)

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)


def test_iter_documents_yields_only_txt_files_in_docs_folder(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    tarball = _make_tarball(
        {
            "repo-abc123/govuk_motoring_docs/01_a.txt": b"first",
            "repo-abc123/govuk_motoring_docs/notes.md": b"not a document",
            "repo-abc123/other_folder/02_b.txt": b"wrong folder",
            "repo-abc123/eval_file.csv": b"question,answer",
        }
    )
    _serve(monkeypatch, FakeResponse(tarball))
    assert list(iter_documents(AppConfig())) == [("01_a.txt", "first")]


def test_member_over_size_limit_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    tarball = _make_tarball({"repo-abc123/govuk_motoring_docs/big.txt": b"x" * 100})
    _serve(monkeypatch, FakeResponse(tarball))
    with pytest.raises(SourceError, match="Member too large"):
        list(iter_documents(AppConfig(max_member_bytes=50)))


def test_archive_over_size_limit_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, FakeResponse(b"x" * 100))
    with pytest.raises(SourceError, match="Archive too large"):
        fetch_tarball(AppConfig(max_archive_bytes=50))


def test_redirect_to_unexpected_host_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, FakeResponse(b"data", url="https://example.com/file.tar.gz"))
    with pytest.raises(SourceError, match="Unexpected URL"):
        fetch_tarball(AppConfig())


def test_redirect_to_plain_http_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    _serve(monkeypatch, FakeResponse(b"data", url="http://codeload.github.com/x"))
    with pytest.raises(SourceError, match="Unexpected URL"):
        fetch_tarball(AppConfig())


def test_unknown_ref_gives_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    _fail_with(monkeypatch, 404)
    with pytest.raises(SourceError, match="Git ref not found: no-such-ref"):
        fetch_tarball(AppConfig(docs_ref="no-such-ref"))


@pytest.mark.parametrize("code", [403, 429])
def test_rate_limit_gives_clear_message(
    monkeypatch: pytest.MonkeyPatch, code: int
) -> None:
    _fail_with(monkeypatch, code)
    with pytest.raises(SourceError, match="Rate limited"):
        fetch_tarball(AppConfig())


def test_no_network_gives_clear_message(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_urlopen(*args: Any, **kwargs: Any) -> FakeResponse:
        raise urllib.error.URLError("no route to host")

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    with pytest.raises(SourceError, match="Could not reach GitHub"):
        fetch_tarball(AppConfig())


def test_fetch_eval_file_returns_csv_without_byte_order_mark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    csv_bytes = "﻿question,answer\nWhat is a widget?,A gadget.\n".encode()
    tarball = _make_tarball(
        {
            "repo-abc123/eval_file.csv": csv_bytes,
            "repo-abc123/govuk_motoring_docs/01_a.txt": b"not the eval file",
        }
    )
    _serve(monkeypatch, FakeResponse(tarball))

    text = fetch_eval_file(AppConfig())

    assert text.startswith("question,answer\n")


def test_fetch_eval_file_missing_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    tarball = _make_tarball({"repo-abc123/govuk_motoring_docs/01_a.txt": b"text"})
    _serve(monkeypatch, FakeResponse(tarball))
    with pytest.raises(SourceError, match="eval_file.csv not found"):
        fetch_eval_file(AppConfig())
