"""Tests for answer.py: threshold refusal, citation check and context, with fakes."""

from __future__ import annotations

import os
from pathlib import Path
from typing import cast

import pytest
from chromadb import Collection
from dotenv import dotenv_values

from govdocs import answer
from govdocs.answer import NO_SOURCE_WARNING, NOT_COVERED, Answer, ask, make_generate
from govdocs.chunking import Chunk
from govdocs.config import AppConfig
from govdocs.index import Embedder

# ask() only passes these through to search(), which every test replaces.
NO_INDEX = cast(Collection, None)
NO_EMBEDDER = cast(Embedder, None)


def _chunk(chunk_id: str, text: str) -> Chunk:
    return Chunk(
        chunk_id=chunk_id,
        doc_id=chunk_id.split("#")[0],
        title="Widget fees",
        section="Costs",
        source_url="https://www.gov.uk/example",
        last_updated="2025-01-15",
        licence="Open Government Licence v3.0",
        text=f"Widget fees > Costs (last updated 2025-01-15)\n{text}",
    )


WIDGET = _chunk("01_widgets#0", "A widget check costs £10.")
GADGET = _chunk("02_gadgets#0", "A gadget check costs £20.")


@pytest.fixture
def retrieved(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Chunk, float]]:
    """Results search() will return; tests edit this list."""
    hits = [(WIDGET, 0.85), (GADGET, 0.80)]
    monkeypatch.setattr(answer, "search", lambda *args: hits)
    return hits


def _model_returning(result: Answer) -> answer.Generate:
    return lambda question, context: result


def test_low_score_refused_without_calling_model(
    retrieved: list[tuple[Chunk, float]],
) -> None:
    retrieved[:] = [(WIDGET, 0.30)]

    def model_must_not_run(question: str, context: str) -> Answer:
        raise AssertionError("the model was called for an off-topic question")

    response = ask("Off topic?", NO_INDEX, NO_EMBEDDER, model_must_not_run, AppConfig())

    assert response.answer == NOT_COVERED
    assert not response.answerable
    assert response.sources == []


def test_citations_not_retrieved_are_dropped(
    retrieved: list[tuple[Chunk, float]],
) -> None:
    model = _model_returning(
        Answer(
            answer="It costs £10.",
            answerable=True,
            citations=["01_widgets#0", "99_invented#3", "01_widgets#0"],
        )
    )

    response = ask("Widget cost?", NO_INDEX, NO_EMBEDDER, model, AppConfig())

    assert response.sources == [WIDGET]
    assert response.warning is None


def test_answer_without_valid_citation_gets_warning(
    retrieved: list[tuple[Chunk, float]],
) -> None:
    model = _model_returning(
        Answer(answer="It costs £10.", answerable=True, citations=["99_invented#3"])
    )

    response = ask("Widget cost?", NO_INDEX, NO_EMBEDDER, model, AppConfig())

    assert response.sources == []
    assert response.warning == NO_SOURCE_WARNING


def test_model_refusal_is_passed_through_without_warning(
    retrieved: list[tuple[Chunk, float]],
) -> None:
    model = _model_returning(
        Answer(answer="The documents do not say.", answerable=False, citations=[])
    )

    response = ask("Tyre prices?", NO_INDEX, NO_EMBEDDER, model, AppConfig())

    assert response.answer == "The documents do not say."
    assert not response.answerable
    assert response.warning is None


def test_context_contains_every_retrieved_chunk(
    retrieved: list[tuple[Chunk, float]],
) -> None:
    seen: list[str] = []

    def model(question: str, context: str) -> Answer:
        seen.append(context)
        return Answer(answer="ok", answerable=True, citations=["01_widgets#0"])

    ask("Widget cost?", NO_INDEX, NO_EMBEDDER, model, AppConfig())

    for chunk in (WIDGET, GADGET):
        assert f'<chunk id="{chunk.chunk_id}">' in seen[0]
        assert chunk.text in seen[0]


# The integration test reads the key from the shell or the repository's .env.
_REPO_ENV = dotenv_values(Path(__file__).resolve().parents[1] / ".env")
_API_KEY = os.environ.get("GROQ_API_KEY") or _REPO_ENV.get("GROQ_API_KEY")


@pytest.mark.integration
@pytest.mark.skipif(not _API_KEY, reason="GROQ_API_KEY is not set")
def test_real_model_returns_cited_structured_answer() -> None:
    # Same order as the app: shell, then .env, then the default.
    model_name = (
        os.environ.get("LLM_MODEL")
        or _REPO_ENV.get("LLM_MODEL")
        or AppConfig().llm_model
    )
    config = AppConfig(
        groq_api_key=str(_API_KEY), llm_model=model_name, llm_max_retries=2
    )
    generate = make_generate(config)

    result = generate("How much is a widget check?", answer.format_context([WIDGET]))

    assert result.answerable
    assert "10" in result.answer
    assert result.citations == ["01_widgets#0"]
