"""Tests for app.py: missing-key error path and answer rendering."""

from __future__ import annotations

import pytest

import app
from govdocs.answer import NO_SOURCE_WARNING, Response
from govdocs.chunking import Chunk


def _chunk(chunk_id: str, section: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("#")[0],
        title="Widget fees",
        section=section,
        source_url="https://www.gov.uk/example",
        last_updated="2025-01-15",
        licence="Open Government Licence v3.0",
        text="...",
    )


def test_missing_api_key_exits_before_building_index(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    def index_must_not_build(*args: object, **kwargs: object) -> None:
        raise AssertionError("the index was built without an API key")

    monkeypatch.setattr(app, "build_or_load", index_must_not_build)

    exit_code = app.main(["--question", "Anything?"])

    error = capsys.readouterr().err
    assert exit_code == 2
    assert "gemini_api_key" in error  # the field Pydantic reports as missing
    assert "add GEMINI_API_KEY" in error  # the hint on how to fix it


def test_render_lists_each_section_once_with_its_date() -> None:
    response = Response(
        answer="It costs £10.",
        answerable=True,
        sources=[
            _chunk("01_widgets#0", "Costs"),
            _chunk("01_widgets#1", "Costs"),
            _chunk("01_widgets#2", "How to pay"),
        ],
    )

    assert app.render(response) == (
        "Answer: It costs £10.\n"
        "Sources:\n"
        "  - Widget fees, Costs (updated 2025-01-15)\n"
        "  - Widget fees, How to pay (updated 2025-01-15)"
    )


def test_render_shows_warning_and_no_sources_line_when_empty() -> None:
    response = Response(
        answer="It costs £10.", answerable=True, warning=NO_SOURCE_WARNING
    )

    assert app.render(response) == (
        f"Answer: It costs £10.\nWarning: {NO_SOURCE_WARNING}"
    )
