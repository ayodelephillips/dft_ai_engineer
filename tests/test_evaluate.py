"""Tests for the rules in scripts/evaluate.py that produce reported numbers."""

from __future__ import annotations

from govdocs.chunking import Chunk
from govdocs.config import AppConfig
from scripts.evaluate import (
    SPOT_CHECK,
    hit_rank,
    midpoint,
    render_report,
    write_spot_check,
)


def _chunk(doc_id: str) -> Chunk:
    return Chunk(
        chunk_id=f"{doc_id}#0",
        doc_id=doc_id,
        title="Title",
        section="Section",
        source_url="https://www.gov.uk/example",
        last_updated="2025-01-15",
        licence="Open Government Licence v3.0",
        text="...",
    )


def test_hit_rank_is_position_of_expected_document() -> None:
    # Row 2 (0-based) is about document 3.
    assert hit_rank(2, [_chunk("10_other"), _chunk("03_widgets")]) == 2


def test_no_hit_for_a_document_whose_number_only_contains_the_row() -> None:
    assert hit_rank(2, [_chunk("30_gadgets"), _chunk("13_gizmos")]) is None


def test_midpoint_between_separate_groups() -> None:
    assert midpoint([0.40, 0.50], [0.70, 0.90]) == 0.6


def test_midpoint_none_when_groups_overlap() -> None:
    assert midpoint([0.40, 0.75], [0.70, 0.90]) is None


def _result(question: str, grade: str | None) -> dict[str, object]:
    record: dict[str, object] = {
        "question": question,
        "reference": "SECRET REFERENCE",
        "answer": "SECRET ANSWER",
        "answerable": True,
        "citations": ["01_widgets#0", "01_widgets#3"],
    }
    if grade is not None:
        record |= {"grade": grade, "reason": "SECRET REASON"}
    return record


def test_report_shows_outcomes_but_no_eval_text() -> None:
    ranks = [1, 4, None]
    results = {0: _result("SECRET Q1", "correct"), 1: _result("SECRET Q2", None)}

    report = render_report(AppConfig(), ranks, results, edge_cases=[], edge_results={})

    assert "| 0 | 01 | 1 | correct | no | 01 |" in report
    assert "| 1 | 02 | 4 | not graded | no | 01 |" in report
    assert "| 2 | 03 | missed | not run | | |" in report
    assert "| Retrieval hit rate (expected document in top 8) | 2/3 (67%) |" in report
    assert "SECRET" not in report


def test_edge_case_passes_only_when_graded_correct() -> None:
    edge_cases = [
        {"question": "Off-topic question?", "category": "out_of_domain"},
        {"question": "False premise?", "category": "false_premise"},
    ]
    edge_results = {0: _result("Q", "correct"), 1: _result("Q", "partial")}

    report = render_report(AppConfig(), [1], {}, edge_cases, edge_results)

    assert "| Edge cases passed (graded correct) | 1/2 |" in report
    assert "| 1 | False premise? | false_premise | partial | no | 01 |" in report


def test_spot_check_never_overwrites_a_filled_in_sheet() -> None:
    SPOT_CHECK.parent.mkdir(parents=True)
    SPOT_CHECK.write_text("my verdicts", encoding="utf-8")
    graded = {row: _result(f"Q{row}", "correct") for row in range(20)}

    write_spot_check(graded, {})

    assert SPOT_CHECK.read_text(encoding="utf-8") == "my verdicts"
