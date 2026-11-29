"""Application configuration read once from environment variables.

All values come from environment variables (or an untracked `.env` file).
Secrets are never logged or included in error messages.
"""

from __future__ import annotations

from dotenv import load_dotenv
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    """Runtime configuration.

    Fields map one-to-one to environment variables. `docs_ref` defaults to a
    pinned commit so runs are reproducible; `main` is allowed but may change.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        # Validation errors otherwise print the values they received, which
        # can include API keys.
        hide_input_in_errors=True,
    )

    # Document source
    docs_repo: str = Field(
        default="greg3000/AI-Eng-Exercise",
        pattern=r"^[\w.-]+/[\w.-]+$",
        description="GitHub repository as owner/repo",
    )
    docs_ref: str = Field(
        default="f05ca684ec3874465219325b4dc5f9164ae73932",
        min_length=1,
        description="Git ref (commit SHA or branch) to fetch documents from",
    )
    docs_path: str = Field(
        default="govuk_motoring_docs",
        min_length=1,
        description="Folder within the repository containing .txt documents",
    )
    eval_file: str = Field(
        default="eval_file.csv",
        min_length=1,
        description="CSV file with evaluation questions and answers",
    )

    # Models
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        description="Local embedding model name",
    )
    embedding_cache_dir: str = Field(
        default=".fastembed_cache",
        min_length=1,
        description="Folder for downloaded embedding model weights (gitignored)",
    )
    # gemini-2.5-flash is closed to new API keys. Of the current Flash models,
    # 3.5 was available, fast and still honours temperature 0.
    llm_model: str = Field(
        default="gemini-3.5-flash",
        description="Gemini model used for generation",
    )

    # Vector store
    chroma_dir: str = Field(
        default=".chroma",
        min_length=1,
        description="Persistent ChromaDB directory (gitignored)",
    )
    chroma_collection: str = Field(
        default="govdocs",
        min_length=3,
        description="Chroma collection name (Chroma requires at least 3 characters)",
    )
    top_k: int = Field(
        default=8,
        gt=0,
        description="Chunks retrieved per question; high enough that neighbouring "
        "chunks of the same document tend to come back together",
    )
    # Provisional: off-topic questions scored 0.47 to 0.55 and covered ones
    # 0.83 to 0.89 in a hand check. Replaced by the evaluation's calibration.
    min_similarity: float = Field(
        default=0.6,
        ge=0,
        le=1,
        description="Questions whose best chunk scores below this are refused "
        "without calling the model",
    )

    # Credentials
    gemini_api_key: str = Field(
        min_length=1,
        description="Gemini API key; required",
    )

    # LangSmith (optional, off by default)
    langsmith_tracing: bool = Field(default=False)
    langsmith_api_key: str | None = Field(default=None)
    langsmith_project: str | None = Field(default=None)

    # Safety limits
    request_timeout_seconds: int = Field(default=30, gt=0)
    max_archive_bytes: int = Field(default=100 * 1024 * 1024, gt=0)  # 100 MB
    max_member_bytes: int = Field(default=10 * 1024 * 1024, gt=0)  # 10 MB

    # Chunk size in the embedding model's own tokens. The model reads at most
    # 512, and its tokenizer stops counting there, so the limit must be lower.
    chunk_size_tokens: int = Field(default=400, gt=0, lt=512)


def load_config() -> AppConfig:
    """Load .env into the process environment, then build the validated config.

    Libraries that read the environment directly (LangChain reads the
    LangSmith settings this way) then see the same values as AppConfig.
    Variables already set in the shell take priority over .env.
    Raises pydantic.ValidationError if a setting is missing or invalid,
    including GEMINI_API_KEY. The error never contains the input values.
    """
    load_dotenv(".env")
    return AppConfig()
