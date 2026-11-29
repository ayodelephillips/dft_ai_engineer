"""Evaluate the app on the supplied questions and the hand-written edge cases.

    python scripts/evaluate.py --calibrate   # choose the refusal threshold; no model calls
    python scripts/evaluate.py [--limit N]   # the full evaluation
    python scripts/evaluate.py --spot-check  # a sheet for checking the judge by hand

The full evaluation has four steps:
1. Retrieval: where the expected document ranks for each supplied question.
2. Answers: the app answers the edge cases, then the supplied questions.
3. Grades: a judge model from a different family grades each answer against
   its reference: the reference answer for a supplied question, the expected
   behaviour for an edge case.
4. Report: docs/EVAL_RESULTS.md, with outcomes but no supplied question or
   answer text.

Each answer and grade is saved to eval/results/ as soon as it is made, and
saved work is skipped next time, so a run stopped by a rate limit continues
where it left off. `--limit 0` answers nothing new but still grades and reports.
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from chromadb import Collection
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from govdocs.answer import MODEL_ERRORS, ask, make_chat_model, make_generate
from govdocs.chunking import Chunk
from govdocs.config import AppConfig, load_config
from govdocs.index import Embedder, build_or_load, load_embedder, search
from govdocs.source import fetch_eval_file

EDGE_CASES = Path("eval/extra_cases.csv")
EDGE_RESULTS = Path("eval/results/edge_cases.jsonl")
SUPPLIED_RESULTS = Path("eval/results/supplied.jsonl")
SPOT_CHECK = Path("eval/results/spot_check.md")
REPORT = Path("docs/EVAL_RESULTS.md")
# Supplied rows in the spot-check sheet; about 10 is what the brief expects.
SPOT_CHECK_SIZE = 10

Row = dict[str, Any]

JUDGE_PROMPT = """\
You grade an answer from a question-answering system about UK motoring against \
a reference answer. Compare facts, not wording: split the reference into its \
facts (figures, conditions, steps) and check each one against the answer.

- correct: every reference fact is in the answer and nothing contradicts them.
- partial: some reference facts are in the answer and nothing contradicts them.
- incorrect: the main facts are missing or contradicted, or the answer declines \
although the reference gives an answer.

Extra correct detail is not penalised. If the answer gives the reference value \
alongside a different value from another source and says which source is more \
recent, the reference fact counts as present.

Some references describe the expected behaviour instead of facts, for example \
that the system says the documents do not cover the question, corrects a false \
claim in the question, or reports two conflicting figures. Then grade whether \
the answer behaves that way: correct if it fully does, partial if it partly \
does, incorrect if it does not. Give a one-sentence reason."""

JUDGE_INPUT = (
    "Question: {question}\n\nReference answer: {reference}\n\nAnswer to grade: {answer}"
)

JUDGE = ChatPromptTemplate.from_messages(
    [("system", JUDGE_PROMPT), ("human", JUDGE_INPUT)]
)


# A verdict is about 60 tokens. Without a cap the client asks for the model's
# default, which Groq's free tier rejects for the judge model (1,000 output
# tokens a minute).
JUDGE_MAX_TOKENS = 600


class Verdict(BaseModel):
    """The judge's grade for one answer, compared with its reference answer."""

    grade: Literal["correct", "partial", "incorrect"]
    reason: str = Field(description="One sentence explaining the grade.")


Judge = Callable[[str, str, str], Verdict]


def make_judge(config: AppConfig) -> Judge:
    """Build the judge: JUDGE prompt, judge model and Verdict output in one chain.

    The judge model is from a different family from the answering model,
    so it does not grade its own model's answers.
    """
    llm = make_chat_model(config.judge_model, config, max_tokens=JUDGE_MAX_TOKENS)
    chain = JUDGE | llm.with_structured_output(Verdict)

    def judge(question: str, reference: str, answer: str) -> Verdict:
        """Grade one answer against its reference answer."""
        result = chain.invoke(
            {"question": question, "reference": reference, "answer": answer}
        )
        return Verdict.model_validate(result)

    return judge


# Step 1: retrieval. Eval row i (0-based) is about document i+1, whose file
# name starts with its two-digit number, for example "03_" for row 2.


def expected_prefix(row: int) -> str:
    """File-name prefix of the document that eval row `row` is about."""
    return f"{row + 1:02d}_"


def hit_rank(row: int, chunks: list[Chunk]) -> int | None:
    """Rank (1 = best) of the first chunk from the row's document, or None."""
    for rank, chunk in enumerate(chunks, start=1):
        if chunk.doc_id.startswith(expected_prefix(row)):
            return rank
    return None


def retrieval_ranks(
    collection: Collection, embedder: Embedder, supplied: list[Row], top_k: int
) -> list[int | None]:
    """For each supplied question, the rank of its expected document.

    None means the document was not in the top_k chunks. No model calls.
    """
    return [
        hit_rank(row, [chunk for chunk, _ in search(collection, embedder, q, top_k)])
        for row, q in enumerate(item["question"] for item in supplied)
    ]


# Steps 2 and 3: answers and grades, saved as they are made.


def load_results(path: Path) -> dict[int, Row]:
    """Read a JSON Lines results file as {row number: record}.

    A row's latest line wins, so grading can append a graded copy of an
    answer instead of rewriting the file. Empty before the first run.
    """
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    return {record["row"]: record for record in map(json.loads, lines)}


def append(path: Path, record: Row) -> None:
    """Add one record to a JSON Lines results file.

    Each answer is written as soon as it is made, so it survives if the
    run stops on the next question.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(record, ensure_ascii=False) + "\n")


def answer_questions(
    config: AppConfig,
    collection: Collection,
    embedder: Embedder,
    supplied: list[Row],
    edge_cases: list[Row],
    limit: int | None,
) -> None:
    """Step 2: answer every edge case and supplied question not saved yet.

    Edge cases go first. `limit` caps how many new questions this run
    answers (None for all). A model error that outlasts the client's
    retries propagates to the caller; rows saved before it are kept.
    """
    generate = make_generate(config)
    saved_edge = load_results(EDGE_RESULTS)
    saved_supplied = load_results(SUPPLIED_RESULTS)

    # The reference is what the judge grades against: the expected behaviour
    # for an edge case, the reference answer for a supplied question.
    todo = [
        (EDGE_RESULTS, row, case["question"], case["expected"])
        for row, case in enumerate(edge_cases)
        if row not in saved_edge
    ]
    todo += [
        (SUPPLIED_RESULTS, row, item["question"], item["answer"])
        for row, item in enumerate(supplied)
        if row not in saved_supplied
    ]

    for path, row, question, reference in todo[:limit]:
        response = ask(question, collection, embedder, generate, config)
        append(
            path,
            {
                "row": row,
                "question": question,
                "reference": reference,
                "answer": response.answer,
                "answerable": response.answerable,
                "citations": [chunk.chunk_id for chunk in response.sources],
            },
        )


def grade_answers(config: AppConfig) -> None:
    """Step 3: grade every saved answer, edge case or supplied, not graded yet.

    Answers and grades are separate steps so that a judge failure never
    loses an answer, which would cost another answering call.
    """
    judge = make_judge(config)
    for path in (EDGE_RESULTS, SUPPLIED_RESULTS):
        for record in load_results(path).values():
            if "grade" in record:
                continue
            verdict = judge(record["question"], record["reference"], record["answer"])
            graded = {"judge": config.judge_model, **verdict.model_dump()}
            append(path, record | graded)


def write_spot_check(
    supplied_results: dict[int, Row], edge_results: dict[int, Row]
) -> None:
    """Write a sheet for a person to check the judge's grades by hand.

    It holds SPOT_CHECK_SIZE supplied rows, picked at random with a fixed seed
    so the sample is repeatable, and every edge case. Each entry shows the
    question, reference, answer and grade, with a blank verdict to fill in.
    The sheet stays in the gitignored eval/results/ folder because it holds
    eval text, and it is never overwritten, so filled-in verdicts are safe.
    """
    if SPOT_CHECK.exists():
        print(f"{SPOT_CHECK} already exists; delete it to make a new sample.")
        return
    graded = sorted(row for row, r in supplied_results.items() if "grade" in r)
    sample = sorted(random.Random(0).sample(graded, SPOT_CHECK_SIZE))
    entries = [("Supplied", row, supplied_results[row]) for row in sample]
    entries += [("Edge case", row, record) for row, record in edge_results.items()]

    lines = [
        "# Spot check of the judge's grades",
        "",
        (
            "For each entry, write agree or disagree after Verdict, with a reason "
            "if you disagree."
        ),
    ]
    for kind, row, record in entries:
        lines += [
            "",
            f"## {kind} row {row}: judge says {record.get('grade', 'not graded')}",
            "",
            f"**Question:** {record['question']}",
            "",
            f"**Reference:** {record['reference']}",
            "",
            f"**Answer:** {record['answer']}",
            "",
            f"**Judge's reason:** {record.get('reason', '')}",
            "",
            "**Verdict:** ",
        ]
    SPOT_CHECK.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Spot-check sheet written to {SPOT_CHECK}")


# Step 4: report.


def summary(
    config: AppConfig,
    ranks: list[int | None],
    supplied_results: dict[int, Row],
    edge_results: dict[int, Row],
    edge_count: int,
) -> list[tuple[str, str]]:
    """The headline numbers as (label, value) pairs.

    Printed at the end of a run and shown at the top of the report.
    """
    total = len(ranks)
    hits = sum(rank is not None for rank in ranks)
    graded = [record for record in supplied_results.values() if "grade" in record]
    grades = Counter(record["grade"] for record in graded)
    refused = sum(not record["answerable"] for record in supplied_results.values())
    edge_graded = [r for r in edge_results.values() if "grade" in r]
    edge_passed = sum(r["grade"] == "correct" for r in edge_graded)
    return [
        (
            f"Retrieval hit rate (expected document in top {config.top_k})",
            f"{hits}/{total} ({hits / total:.0%})",
        ),
        ("Expected document at rank 1", f"{ranks.count(1)}/{total}"),
        ("Supplied questions answered", f"{len(supplied_results)}/{total}"),
        ("Supplied questions graded", f"{len(graded)}/{total}"),
        (
            "Correct / partial / incorrect",
            f"{grades['correct']} / {grades['partial']} / {grades['incorrect']}",
        ),
        ("Answerable questions refused", f"{refused}"),
        ("Edge cases answered", f"{len(edge_results)}/{edge_count}"),
        ("Edge cases graded", f"{len(edge_graded)}/{edge_count}"),
        ("Edge cases passed (graded correct)", f"{edge_passed}/{edge_count}"),
    ]


def _outcome(record: Row | None) -> str:
    """The "Grade | Refused | Cited documents" cells of a report row."""
    if record is None:
        return "not run | |"
    grade = record.get("grade", "not graded")
    refused = "no" if record["answerable"] else "yes"
    # Chunk ids look like "03_widget-fees#2"; show the document number only.
    cited = sorted({c.split("_")[0] for c in record["citations"]})
    return f"{grade} | {refused} | {', '.join(cited) or 'none'}"


def render_report(
    config: AppConfig,
    ranks: list[int | None],
    supplied_results: dict[int, Row],
    edge_cases: list[Row],
    edge_results: dict[int, Row],
) -> str:
    """Build the text of docs/EVAL_RESULTS.md.

    Settings, headline numbers, then one row per supplied question and per
    edge case. Supplied questions, reference answers, model answers and
    judge reasons are left out; only the hand-written edge-case questions
    appear.
    """
    totals = summary(config, ranks, supplied_results, edge_results, len(edge_cases))
    lines = [
        "# Evaluation results",
        "",
        (
            "Generated by `python scripts/evaluate.py`. Do not edit by hand. "
            "Analysis and the spot check of the judge's grades are in "
            "[EVALUATION.md](EVALUATION.md)."
        ),
        "",
        (
            f"Answers: `{config.llm_model}`. Judge: `{config.judge_model}`. Both on "
            f"Groq. Embeddings: `{config.embedding_model}`, {config.top_k} chunks per "
            f"question, refusal threshold {config.min_similarity}, documents at "
            f"`{config.docs_ref[:7]}`."
        ),
        "",
        "| Measure | Value |",
        "|---|---|",
        *(f"| {label} | {value} |" for label, value in totals),
        "",
        "## Supplied questions",
        "",
        (
            "Row i (from 0) is about document i+1. Question text, reference answers "
            "and the judge's reasons stay out of the repository, in `eval/results/`."
        ),
        "",
        (
            f"| Row | Expected document | Rank in top {config.top_k} | Grade "
            "| Refused | Cited documents |"
        ),
        "|---|---|---|---|---|---|",
    ]
    for row, rank in enumerate(ranks):
        expected = expected_prefix(row).rstrip("_")
        lines.append(
            f"| {row} | {expected} | {rank or 'missed'} "
            f"| {_outcome(supplied_results.get(row))} |"
        )

    lines += [
        "",
        "## Edge cases",
        "",
        (
            "Questions and expected behaviour are in `eval/extra_cases.csv`. The "
            "judge grades each answer against the expected behaviour; a case "
            "passes when it is graded correct."
        ),
        "",
        "| Row | Question | Category | Grade | Refused | Cited documents |",
        "|---|---|---|---|---|---|",
    ]
    for row, case in enumerate(edge_cases):
        lines.append(
            f"| {row} | {case['question']} | {case['category']} "
            f"| {_outcome(edge_results.get(row))} |"
        )
    return "\n".join(lines) + "\n"


# Threshold calibration (--calibrate).


def midpoint(refuse_scores: list[float], answer_scores: list[float]) -> float | None:
    """Threshold halfway between the two groups, or None if they overlap."""
    highest_refuse, lowest_answer = max(refuse_scores), min(answer_scores)
    if highest_refuse >= lowest_answer:
        return None
    return round((highest_refuse + lowest_answer) / 2, 2)


def calibrate(
    collection: Collection,
    embedder: Embedder,
    supplied: list[Row],
    edge_cases: list[Row],
) -> None:
    """Print the scores of questions that should be answered and of those
    that should be refused, and the threshold halfway between. No model calls.
    """

    def top_score(question: str) -> float:
        """Similarity of the best-matching chunk for a question."""
        return search(collection, embedder, question, k=1)[0][1]

    answer_scores = [top_score(item["question"]) for item in supplied]
    refuse_scores = [
        top_score(case["question"])
        for case in edge_cases
        if case["category"] == "out_of_domain"
    ]
    for label, scores in (
        ("Should answer (supplied)", answer_scores),
        ("Should refuse (out of domain)", refuse_scores),
    ):
        print(f"{label}, {len(scores)}: {min(scores):.3f} to {max(scores):.3f}")
    lowest = sorted(enumerate(answer_scores), key=lambda pair: pair[1])[:3]
    print("Lowest supplied rows:", ", ".join(f"{i} ({s:.3f})" for i, s in lowest))
    threshold = midpoint(refuse_scores, answer_scores)
    if threshold is None:
        print("The ranges overlap: choose the threshold by hand.")
    else:
        print(f"Midpoint threshold: {threshold}")


def main() -> None:
    """Load the config, index and both question sets, then either calibrate
    or run the four evaluation steps.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibrate", action="store_true")
    parser.add_argument("--limit", type=int, help="Answer at most N new questions")
    parser.add_argument(
        "--spot-check",
        action="store_true",
        help="Write a sheet for checking a sample of the judge's grades by hand",
    )
    args = parser.parse_args()

    if args.spot_check:
        write_spot_check(load_results(SUPPLIED_RESULTS), load_results(EDGE_RESULTS))
        return

    config = load_config()
    embedder = load_embedder(config)
    collection = build_or_load(config, embedder)
    supplied = list(csv.DictReader(io.StringIO(fetch_eval_file(config))))
    edge_cases = list(csv.DictReader(EDGE_CASES.open(encoding="utf-8")))

    if args.calibrate:
        calibrate(collection, embedder, supplied, edge_cases)
        return

    ranks = retrieval_ranks(collection, embedder, supplied, config.top_k)  # step 1
    try:
        answer_questions(  # step 2
            config, collection, embedder, supplied, edge_cases, args.limit
        )
        grade_answers(config)  # step 3
    except MODEL_ERRORS as exc:
        print(f"Stopped by a model error: {exc}")
        print("Results so far are saved; run the script again to continue.")

    supplied_results = load_results(SUPPLIED_RESULTS)  # step 4
    edge_results = load_results(EDGE_RESULTS)
    for label, value in summary(
        config, ranks, supplied_results, edge_results, len(edge_cases)
    ):
        print(f"{label}: {value}")
    REPORT.write_text(
        render_report(config, ranks, supplied_results, edge_cases, edge_results),
        encoding="utf-8",
    )
    print(f"Report written to {REPORT}")


if __name__ == "__main__":
    main()
