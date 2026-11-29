"""Command-line entry point: `python app.py` or `python app.py --question "..."`."""

from __future__ import annotations

import argparse
import logging
import sys

from pydantic import ValidationError

from govdocs.answer import MODEL_ERRORS, Response, ask, make_generate
from govdocs.config import load_config
from govdocs.index import build_or_load, load_embedder
from govdocs.parsing import ParsingError
from govdocs.source import SourceError


def build_parser() -> argparse.ArgumentParser:
    """The command-line options: --question and --rebuild."""
    parser = argparse.ArgumentParser(
        description="GOV.UK motoring documents Q&A",
    )
    parser.add_argument(
        "--question",
        help="Answer one question and exit, instead of asking interactively",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the document index even if it is up to date",
    )
    return parser


def render(response: Response) -> str:
    """Format one response for the terminal.

    Prints the answer, any warning, then each cited section once with
    its document's last-updated date.
    """
    lines = [f"Answer: {response.answer}"]
    if response.warning:
        lines.append(f"Warning: {response.warning}")
    if response.sources:
        lines.append("Sources:")
        # Several chunks can come from the same section; list each section once.
        lines.extend(
            dict.fromkeys(
                f"  - {chunk.title}, {chunk.section} (updated {chunk.last_updated})"
                for chunk in response.sources
            )
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Run the CLI and return its exit code.

    0 on success, 1 if the index cannot be built or a model call fails,
    2 if the configuration is invalid (for example, no GROQ_API_KEY).
    """
    parser = build_parser()
    args = parser.parse_args(argv)
    # Show this project's progress messages; keep third-party libraries quiet.
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("govdocs").setLevel(logging.INFO)

    try:
        config = load_config()
    except ValidationError as exc:  # entry point: surface config errors cleanly
        print(
            f"Configuration error: {exc}\n"
            "Check .env (copy .env.example and add GROQ_API_KEY).",
            file=sys.stderr,
        )
        return 2

    try:
        embedder = load_embedder(config)
        collection = build_or_load(config, embedder, rebuild=args.rebuild)
    except (SourceError, ParsingError) as exc:
        print(f"Could not build the document index: {exc}", file=sys.stderr)
        return 1
    print(
        f"Index ready: {collection.count()} chunks from "
        f"{config.docs_repo} at {config.docs_ref[:7]}"
    )
    generate = make_generate(config)

    def answer(question: str) -> bool:
        """Answer and print one question; return False if the model call failed."""
        try:
            print(render(ask(question, collection, embedder, generate, config)))
        except MODEL_ERRORS as exc:
            print(f"The model request failed: {exc}", file=sys.stderr)
            return False
        return True

    if args.question is not None:
        return 0 if answer(args.question) else 1

    while True:
        try:
            question = input("\nAsk a question (or 'quit'): ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return 0
        if question.lower() in {"quit", "exit"}:
            return 0
        if question:
            answer(question)


if __name__ == "__main__":
    sys.exit(main())
