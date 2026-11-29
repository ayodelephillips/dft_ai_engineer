"""Tests for index.py: build, reuse, rebuild and search, offline with fakes."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from chromadb.api.types import PyEmbedding

from govdocs import index
from govdocs.config import AppConfig
from govdocs.index import Embedder, build_or_load, search

KEYWORDS = ("fee", "grant", "permit")


def _document(title: str, body: str) -> str:
    header = (
        f"Title: {title}\n"
        "Source: https://www.gov.uk/example\n"
        "Last updated: 2025-01-15T09:30:00+00:00\n"
        "Retrieved: 2026-11-13T08:00:00+00:00\n"
        "Licence: Open Government Licence v3.0\n"
    )
    return header + "-" * 60 + "\n" + body


DOCUMENTS = [
    ("01_widget-fees.txt", _document("Widget fees", "The widget fee is £10.")),
    ("02_gadget-grants.txt", _document("Gadget grants", "A gadget grant is £50.")),
]


def _fake_vector(text: str) -> PyEmbedding:
    # One dimension per keyword, plus a constant so no vector is all zeros.
    lowered = text.lower()
    return [float(lowered.count(word)) for word in KEYWORDS] + [0.1]


class FakeEmbedder:
    """Counts how many times documents were embedded."""

    def __init__(self) -> None:
        self.document_calls = 0

    def embed_documents(self, texts: list[str]) -> list[PyEmbedding]:
        self.document_calls += 1
        return [_fake_vector(text) for text in texts]

    def as_embedder(self) -> Embedder:
        return Embedder(
            embed_documents=self.embed_documents,
            embed_query=_fake_vector,
            count_tokens=lambda text: len(text.split()),
        )


@pytest.fixture(autouse=True)
def _offline_documents(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_iter_documents(config: AppConfig) -> Iterator[tuple[str, str]]:
        return iter(DOCUMENTS)

    monkeypatch.setattr(index, "iter_documents", fake_iter_documents)


def _config(tmp_path: Path, chunk_size_tokens: int = 400) -> AppConfig:
    return AppConfig(
        chroma_dir=str(tmp_path / "chroma"), chunk_size_tokens=chunk_size_tokens
    )


def test_second_call_reuses_index(tmp_path: Path) -> None:
    fake = FakeEmbedder()
    first = build_or_load(_config(tmp_path), fake.as_embedder())
    second = build_or_load(_config(tmp_path), fake.as_embedder())
    assert fake.document_calls == 1
    assert first.count() == second.count() == 2


def test_changed_chunk_size_rebuilds(tmp_path: Path) -> None:
    fake = FakeEmbedder()
    build_or_load(_config(tmp_path), fake.as_embedder())
    build_or_load(_config(tmp_path, chunk_size_tokens=300), fake.as_embedder())
    assert fake.document_calls == 2


def test_rebuild_flag_forces_rebuild(tmp_path: Path) -> None:
    fake = FakeEmbedder()
    build_or_load(_config(tmp_path), fake.as_embedder())
    collection = build_or_load(_config(tmp_path), fake.as_embedder(), rebuild=True)
    assert fake.document_calls == 2
    assert collection.count() == 2


def test_failed_rebuild_keeps_existing_index(tmp_path: Path) -> None:
    build_or_load(_config(tmp_path), FakeEmbedder().as_embedder())

    def failing_embed(texts: list[str]) -> list[PyEmbedding]:
        raise RuntimeError("embedding failed")

    broken = Embedder(
        embed_documents=failing_embed,
        embed_query=_fake_vector,
        count_tokens=lambda text: len(text.split()),
    )
    with pytest.raises(RuntimeError):
        build_or_load(_config(tmp_path), broken, rebuild=True)

    fake = FakeEmbedder()
    collection = build_or_load(_config(tmp_path), fake.as_embedder())
    assert fake.document_calls == 0
    assert collection.count() == 2


def test_search_ranks_matching_document_first(tmp_path: Path) -> None:
    embedder = FakeEmbedder().as_embedder()
    collection = build_or_load(_config(tmp_path), embedder)

    results = search(collection, embedder, "Is there a grant?", k=2)

    top_chunk, top_score = results[0]
    assert top_chunk.doc_id == "02_gadget-grants"
    assert top_chunk.title == "Gadget grants"
    assert top_chunk.last_updated == "2025-01-15"
    assert "A gadget grant is £50." in top_chunk.text
    assert top_score > results[1][1]
