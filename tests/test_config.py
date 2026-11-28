"""Tests for AppConfig: defaults, env overrides, validation errors."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from govdocs.config import AppConfig, load_config


def test_defaults_match_plan() -> None:
    config = AppConfig()
    assert config.docs_repo == "https://github.com/greg3000/AI-Eng-Exercise"
    assert config.docs_ref == "main"
    assert config.docs_path == "govuk_motoring_docs"
    assert config.eval_file == "eval_file.csv"
    assert config.embedding_model == "BAAI/bge-small-en-v1.5"
    assert config.llm_model == "gemini-2.5-flash"
    assert config.chroma_dir == ".chroma"
    assert config.chroma_collection == "govdocs"
    # gemini_api_key is environment-dependent; not asserted here


def test_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DOCS_REF", "f05ca684ec3874465219325b4dc5f9164ae73932")
    monkeypatch.setenv("LLM_MODEL", "gemini-2.0-flash")
    monkeypatch.setenv("GEMINI_API_KEY", "test-key-123")
    config = AppConfig()
    assert config.docs_ref == "f05ca684ec3874465219325b4dc5f9164ae73932"
    assert config.llm_model == "gemini-2.0-flash"
    assert config.gemini_api_key == "test-key-123"


def test_empty_docs_ref_rejected() -> None:
    with pytest.raises(ValidationError):
        AppConfig(docs_ref="")


def test_empty_chroma_dir_rejected() -> None:
    with pytest.raises(ValidationError):
        AppConfig(chroma_dir="")


def test_non_http_docs_repo_rejected() -> None:
    with pytest.raises(ValidationError):
        AppConfig(docs_repo="ftp://example.com/repo")


def test_load_config_returns_appconfig() -> None:
    config = load_config()
    assert isinstance(config, AppConfig)
