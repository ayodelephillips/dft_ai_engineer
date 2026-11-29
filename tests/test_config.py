"""Tests for AppConfig: defaults, env overrides, validation errors."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from govdocs.config import AppConfig, load_config


def test_defaults_match_plan() -> None:
    config = AppConfig()
    assert config.docs_repo == "greg3000/AI-Eng-Exercise"
    assert config.docs_ref == "f05ca684ec3874465219325b4dc5f9164ae73932"
    assert config.docs_path == "govuk_motoring_docs"
    assert config.eval_file == "eval_file.csv"
    assert config.embedding_model == "BAAI/bge-small-en-v1.5"
    assert config.llm_model == "openai/gpt-oss-120b"
    assert config.judge_model == "qwen/qwen3.8-27b"
    assert config.chroma_dir == ".chroma"
    assert config.chroma_collection == "govdocs"


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCS_REF", "main")
    monkeypatch.setenv("LLM_MODEL", "another-model")
    monkeypatch.setenv("GROQ_API_KEY", "test-key-123")
    config = AppConfig()
    assert config.docs_ref == "main"
    assert config.llm_model == "another-model"
    assert config.groq_api_key == "test-key-123"


def test_empty_docs_ref_rejected() -> None:
    with pytest.raises(ValidationError):
        AppConfig(docs_ref="")


def test_docs_repo_must_be_owner_slash_repo() -> None:
    with pytest.raises(ValidationError):
        AppConfig(docs_repo="https://github.com/owner/repo")


def test_missing_api_key_rejected_without_showing_other_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GROQ_API_KEY")
    monkeypatch.setenv("LANGSMITH_API_KEY", "dummy-langsmith-secret")

    with pytest.raises(ValidationError) as error:
        AppConfig()

    assert "groq_api_key" in str(error.value)
    assert "dummy-langsmith-secret" not in str(error.value)


def test_load_config_exports_dotenv_and_shell_wins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # conftest.py runs each test in an empty folder, so this .env is the only one.
    Path(".env").write_text(
        "LANGSMITH_PROJECT=from-dotenv\nDOCS_REF=from-dotenv\n", encoding="utf-8"
    )
    monkeypatch.setenv("DOCS_REF", "from-shell")
    # Record the original value so pytest restores it after load_dotenv sets it.
    monkeypatch.setenv("LANGSMITH_PROJECT", "placeholder")
    monkeypatch.delenv("LANGSMITH_PROJECT")

    config = load_config()

    assert os.environ["LANGSMITH_PROJECT"] == "from-dotenv"
    assert config.docs_ref == "from-shell"
