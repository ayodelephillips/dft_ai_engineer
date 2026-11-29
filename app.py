"""Thin CLI entry point: `python app.py`"""

from __future__ import annotations

import argparse
import logging
import sys

from pydantic import ValidationError

from govdocs.config import load_config
from govdocs.index import build_or_load, load_embedder
from govdocs.parsing import ParsingError
from govdocs.source import SourceError


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GOV.UK motoring documents Q&A",
    )
    parser.add_argument(
        "--question",
        help="Question to answer (implemented in M3)",
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Rebuild the document index even if it is up to date",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    # Show this project's progress messages; keep third-party libraries quiet.
    logging.basicConfig(level=logging.WARNING, format="%(message)s")
    logging.getLogger("govdocs").setLevel(logging.INFO)

    try:
        config = load_config()
    except ValidationError as exc:  # entry point: surface config errors cleanly
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    try:
        collection = build_or_load(config, load_embedder(config), rebuild=args.rebuild)
    except (SourceError, ParsingError) as exc:
        print(f"Could not build the document index: {exc}", file=sys.stderr)
        return 1
    print(
        f"Index ready: {collection.count()} chunks from "
        f"{config.docs_repo} at {config.docs_ref[:7]}"
    )

    if args.question is not None:
        print("\nQuestion answering is implemented in M3.")
        print(f"Received: {args.question!r}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
