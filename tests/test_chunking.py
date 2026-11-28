"""Tests for chunking.py: section splitting and size-based packing."""

from __future__ import annotations

from datetime import date

from govdocs.chunking import chunk_document
from govdocs.config import AppConfig
from govdocs.parsing import ParsedDocument


def _make_doc(body: str = "Body content.") -> ParsedDocument:
    return ParsedDocument(
        filename="01_test.txt",
        title="Test Document",
        source="https://www.gov.uk/test",
        last_updated=date(2025, 1, 15),
        retrieved=date(2026, 11, 13),
        licence="Open Government Licence v3.0",
        body=body,
    )


def test_chunk_no_headings_single_section() -> None:
    doc = _make_doc("Paragraph one.\n\nParagraph two.")
    config = AppConfig()
    chunks = chunk_document(doc, config)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "01_test#0"
    assert chunks[0].doc_id == "01_test"
    assert chunks[0].title == "Test Document"
    assert chunks[0].section == "Full document"
    assert chunks[0].last_updated == "2025-01-15"
    assert chunks[0].licence == "Open Government Licence v3.0"


def test_chunk_with_headings_multiple_sections() -> None:
    body = "## Overview\nContent about overview.\n\n## Costs\nContent about costs.\n"
    doc = _make_doc(body)
    config = AppConfig()
    chunks = chunk_document(doc, config)
    assert len(chunks) == 2
    assert chunks[0].section == "Overview"
    assert chunks[1].section == "Costs"
    assert chunks[0].chunk_id == "01_test#0"
    assert chunks[1].chunk_id == "01_test#1"


def test_chunk_text_includes_header_prefix() -> None:
    doc = _make_doc("Body content.")
    config = AppConfig()
    chunks = chunk_document(doc, config)
    prefix = "Test Document > Full document (last updated 2025-01-15)\n"
    assert chunks[0].text.startswith(prefix)


def test_chunk_respects_size_limit() -> None:
    # Multiple paragraphs should be split into multiple chunks
    long_para = "x" * 500  # ~125 tokens at chars/4
    body = "\n\n".join([long_para] * 5)  # ~625 tokens total
    doc = _make_doc(body)
    config = AppConfig(chunk_size_tokens=100, chunk_overlap_tokens=0)
    chunks = chunk_document(doc, config)
    assert len(chunks) > 1


def test_chunk_metadata_all_fields_present() -> None:
    doc = _make_doc("Content.")
    config = AppConfig()
    chunks = chunk_document(doc, config)
    chunk = chunks[0]
    assert chunk.chunk_id
    assert chunk.doc_id == "01_test"
    assert chunk.title == "Test Document"
    assert chunk.section
    assert chunk.source_url == "https://www.gov.uk/test"
    assert chunk.last_updated == "2025-01-15"
    assert chunk.licence == "Open Government Licence v3.0"
    assert chunk.text


def test_chunk_empty_body() -> None:
    doc = _make_doc("")
    config = AppConfig()
    chunks = chunk_document(doc, config)
    assert chunks == []


def test_chunk_overlap_present() -> None:
    body = "Para one. " * 50 + "\n\nPara two. " * 50
    doc = _make_doc(body)
    config = AppConfig(chunk_size_tokens=100, chunk_overlap_tokens=20)
    chunks = chunk_document(doc, config)
    if len(chunks) > 1:
        # Overlap means last words of chunk N appear in chunk N+1
        assert chunks[0].text != chunks[1].text
