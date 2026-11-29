"""Tests for chunking.py: section splitting, size-based packing and tables."""

from __future__ import annotations

import logging
from datetime import date

import pytest

from govdocs.chunking import chunk_document
from govdocs.config import AppConfig
from govdocs.parsing import ParsedDocument


def _make_doc(body: str = "Body content.") -> ParsedDocument:
    return ParsedDocument(
        filename="01_test.txt",
        title="Test Document",
        source="https://www.gov.uk/test",
        last_updated=date(2025, 1, 15),
        licence="Open Government Licence v3.0",
        body=body,
    )


def _count_tokens(text: str) -> int:
    """Stand-in for the embedding model's tokenizer: about 4 characters a token."""
    return len(text) // 4


def _body(chunk_text: str) -> str:
    """Drop the 'Title > Section' header line."""
    return chunk_text.split("\n", 1)[1]


def test_chunk_no_headings_single_section_with_metadata() -> None:
    doc = _make_doc("Paragraph one.\n\nParagraph two.")
    chunks = chunk_document(doc, AppConfig(), _count_tokens)
    assert len(chunks) == 1
    assert chunks[0].chunk_id == "01_test#0"
    assert chunks[0].doc_id == "01_test"
    assert chunks[0].title == "Test Document"
    assert chunks[0].section == "Full document"
    assert chunks[0].source_url == "https://www.gov.uk/test"
    assert chunks[0].last_updated == "2025-01-15"
    assert chunks[0].licence == "Open Government Licence v3.0"


def test_chunk_with_headings_multiple_sections() -> None:
    body = "## Overview\nContent about overview.\n\n## Costs\nContent about costs.\n"
    chunks = chunk_document(_make_doc(body), AppConfig(), _count_tokens)
    assert len(chunks) == 2
    assert chunks[0].section == "Overview"
    assert chunks[1].section == "Costs"
    assert chunks[0].chunk_id == "01_test#0"
    assert chunks[1].chunk_id == "01_test#1"


def test_chunk_text_includes_header_prefix() -> None:
    chunks = chunk_document(_make_doc("Body content."), AppConfig(), _count_tokens)
    prefix = "Test Document > Full document (last updated 2025-01-15)\n"
    assert chunks[0].text.startswith(prefix)


def test_chunk_empty_body() -> None:
    assert chunk_document(_make_doc(""), AppConfig(), _count_tokens) == []


def test_paragraphs_packed_whole_up_to_size_limit() -> None:
    # With the stand-in counter, a 100-token limit is about 400 characters
    # including the header line, so two 300-character paragraphs cannot share
    # a chunk, and neither is cut.
    paragraphs = ["a" * 300, "b" * 300, "c" * 300]
    doc = _make_doc("\n\n".join(paragraphs))
    chunks = chunk_document(doc, AppConfig(chunk_size_tokens=100), _count_tokens)
    assert [_body(c.text) for c in chunks] == paragraphs
    assert all(_count_tokens(c.text) <= 100 for c in chunks)


def test_oversized_paragraph_kept_whole_with_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    paragraphs = ["short one", "x" * 1000, "short two"]
    doc = _make_doc("\n\n".join(paragraphs))
    with caplog.at_level(logging.WARNING):
        chunks = chunk_document(doc, AppConfig(chunk_size_tokens=100), _count_tokens)
    assert [_body(c.text) for c in chunks] == paragraphs
    assert "Paragraph over 100 tokens" in caplog.text


def test_table_rows_rendered_with_header_labels() -> None:
    body = "Fees\n\n | Service\n | Price\n\n | Widget check\n | £10\n\n | Gadget check\n | £25"
    text = chunk_document(_make_doc(body), AppConfig(), _count_tokens)[0].text
    assert "Service: Widget check; Price: £10" in text
    assert "Service: Gadget check; Price: £25" in text
    assert " | " not in text


def test_table_cell_text_on_next_line_and_empty_header() -> None:
    # A cell marker on its own line with the text on the next line, and an
    # empty first header cell, both occur in the source files.
    body = " | \n | Price\n\n | \nBand A\n | £5"
    text = chunk_document(_make_doc(body), AppConfig(), _count_tokens)[0].text
    assert "Band A; Price: £5" in text


def test_table_row_split_by_blank_line_is_regrouped() -> None:
    body = (
        " | Place\n | Permit type\n\n | Notes\n\n"
        " | Northland\n | 1949\n | \n\n"
        " | Southland\n | 1968\n | Bring photos"
    )
    text = chunk_document(_make_doc(body), AppConfig(), _count_tokens)[0].text
    assert "Place: Northland; Permit type: 1949" in text
    assert "Place: Southland; Permit type: 1968; Notes: Bring photos" in text


def test_table_with_uneven_cells_kept_raw() -> None:
    body = " | a\n | b\n\n | c\n | d\n | e"
    text = chunk_document(_make_doc(body), AppConfig(), _count_tokens)[0].text
    assert " | e" in text
    assert "a: c" not in text


def test_large_table_split_by_rows_keeps_labels_in_every_chunk() -> None:
    rows = "\n\n".join(f" | Item {i}\n | £{i}" for i in range(60))
    body = " | Item\n | Price\n\n" + rows
    chunks = chunk_document(
        _make_doc(body), AppConfig(chunk_size_tokens=100), _count_tokens
    )
    assert len(chunks) > 1
    for chunk in chunks:
        for line in _body(chunk.text).split("\n\n"):
            assert line.startswith("Item: Item ") and "; Price: £" in line
