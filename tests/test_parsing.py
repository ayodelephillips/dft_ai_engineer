"""Tests for parsing.py: header parsing and body normalisation."""

from __future__ import annotations

from datetime import date

import pytest

from govdocs.parsing import ParsingError, normalise_body, parse_document


def _make_document(body: str = "Body content here.") -> str:
    header = (
        "Title: Test Document\n"
        "Source: https://www.gov.uk/test\n"
        "Last updated: 2025-01-15\n"
        "Retrieved: 2026-11-13\n"
        "Licence: Open Government Licence v3.0\n"
    )
    separator = "-" * 60
    return header + separator + "\n" + body


def test_parse_valid_document() -> None:
    text = _make_document("This is the body text.")
    doc = parse_document("01_test.txt", text)
    assert doc.filename == "01_test.txt"
    assert doc.title == "Test Document"
    assert doc.source == "https://www.gov.uk/test"
    assert doc.last_updated == date(2025, 1, 15)
    assert doc.retrieved == date(2026, 11, 13)
    assert doc.licence == "Open Government Licence v3.0"
    assert doc.body == "\nThis is the body text."


def test_parse_missing_separator() -> None:
    text = "Title: Test\nBody without separator."
    with pytest.raises(ParsingError) as exc:
        parse_document("01_test.txt", text)
    assert "01_test.txt" in str(exc.value)
    assert "60-dash" in str(exc.value)


def test_parse_missing_title() -> None:
    text = _make_document().replace("Title: Test Document\n", "")
    with pytest.raises(ParsingError) as exc:
        parse_document("01_test.txt", text)
    assert "01_test.txt" in str(exc.value)
    assert "Title" in str(exc.value)


def test_parse_missing_last_updated() -> None:
    header = (
        "Title: Test Document\n"
        "Source: https://www.gov.uk/test\n"
        "Retrieved: 2026-11-13\n"
        "Licence: Open Government Licence v3.0\n"
    )
    separator = "-" * 60
    text = header + separator + "\nBody."
    with pytest.raises(ParsingError) as exc:
        parse_document("01_test.txt", text)
    assert "Last updated" in str(exc.value)


def test_parse_invalid_date() -> None:
    text = _make_document().replace(
        "Last updated: 2025-01-15", "Last updated: not-a-date"
    )
    with pytest.raises(ParsingError) as exc:
        parse_document("01_test.txt", text)
    assert "Last updated" in str(exc.value)


def test_normalise_body_dangling_bullet() -> None:
    body = "- \n\nThe actual bullet text.\nMore content."
    result = normalise_body(body)
    assert "- The actual bullet text." in result
    assert "- \n\nThe actual bullet text." not in result


def test_normalise_body_collapses_blank_lines() -> None:
    body = "Line one.\n\n\n\n\nLine two."
    result = normalise_body(body)
    # 4 blank lines collapsed to 2 → "\n\n\n" between texts is correct
    assert "\n\n\n\n" not in result  # 3+ blank lines should not remain
    assert "Line one.\n\n\nLine two." in result


def test_normalise_body_drops_boilerplate() -> None:
    body = "Start now\nReal content here.\nThis page is also available in Welsh"
    result = normalise_body(body)
    assert "Start now" not in result
    assert "available in Welsh" not in result
    assert "Real content here." in result
