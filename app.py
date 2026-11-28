"""Thin CLI entry point: `python app.py`"""

from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv
from pydantic import ValidationError

from govdocs.config import AppConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="GOV.UK motoring documents Q&A (M0 skeleton)",
    )
    parser.add_argument(
        "--question",
        help="Question to answer (implemented in M3)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    # Copy .env into the process environment so libraries that read it
    # directly (LangChain reads the LangSmith settings this way) see the same
    # values as AppConfig. Variables already set in the shell take priority.
    load_dotenv(".env")
    try:
        config = AppConfig()
    except ValidationError as exc:  # entry point: surface config errors cleanly
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    # Redacted config summary (no secrets)
    print("GOV.UK motoring documents Q&A")
    print(f"  repo:    {config.docs_repo}")
    print(f"  ref:     {config.docs_ref}")
    print(f"  path:    {config.docs_path}")
    print(f"  eval:    {config.eval_file}")
    print(f"  embed:   {config.embedding_model}")
    print(f"  llm:     {config.llm_model}")
    print(f"  chroma:  {config.chroma_dir}")
    print(f"  api key: {'set' if config.gemini_api_key else 'not set'}")
    print(f"  tracing: {'on' if config.langsmith_tracing else 'off'}")

    if args.question is not None:
        print("\nQuestion answering is implemented in M3.")
        print(f"Received: {args.question!r}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
