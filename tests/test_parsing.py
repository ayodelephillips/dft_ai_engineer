"""Tests for parsing.py: header parsing and body normalisation."""

from __future__ import annotations

from datetime import date

import pytest

from govdocs.parsing import ParsingError, normalise_body, parse_document


def _make_document(body: str = "Body content here.") -> str:
    header = (
        "Title: Test Document\n"
        "Source: https://www.gov.uk/test\n"
        # Full ISO 8601 timestamps, as in the real documents.
        "Last updated: 2025-01-15T09:30:00+00:00\n"
        "Retrieved: 2026-11-13T08:00:00+00:00\n"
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
    assert doc.licence == "Open Government Licence v3.0"
    assert doc.body == "This is the body text."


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
        "Last updated: 2025-01-15T09:30:00+00:00", "Last updated: not-a-date"
    )
    with pytest.raises(ParsingError) as exc:
        parse_document("01_test.txt", text)
    assert "Last updated" in str(exc.value)


def test_normalise_body_dangling_bullet() -> None:
    body = "- \n\nThe actual bullet text.\nMore content."
    result = normalise_body(body)
    assert "- The actual bullet text." in result
    assert "- \n\nThe actual bullet text." not in result


def test_normalise_body_drops_boilerplate() -> None:
    body = "Start now\nReal content here.\nThis page is also available in Welsh"
    result = normalise_body(body)
    assert "Start now" not in result
    assert "available in Welsh" not in result
    assert "Real content here." in result


def test_parse_accepts_plain_date() -> None:
    text = _make_document().replace(
        "Last updated: 2025-01-15T09:30:00+00:00", "Last updated: 2025-01-15"
    )
    assert parse_document("01_test.txt", text).last_updated == date(2025, 1, 15)


def test_parse_returns_normalised_body() -> None:
    body = "Start now\n- \n\nPay online."
    doc = parse_document("01_test.txt", _make_document(body))
    assert doc.body == "- Pay online."


def test_normalise_body_drops_welsh_line_but_keeps_sign_in() -> None:
    body = (
        "This guide is also available in Welsh (Cymraeg).\n"
        "Sign in to use the online service with your account details."
    )
    result = normalise_body(body)
    assert "Welsh" not in result
    assert "Sign in to use the online service" in result
