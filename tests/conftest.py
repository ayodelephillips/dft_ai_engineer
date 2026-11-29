"""Shared test setup."""

from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def _ignore_local_env_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    # AppConfig reads ".env" from the working directory. Run each test from an
    # empty folder so a developer's local settings never affect the results.
    monkeypatch.chdir(tmp_path)
    # GEMINI_API_KEY is required; a dummy value lets every test build a config.
    # Tests of the missing-key path remove it.
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
