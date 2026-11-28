"""Application configuration read once from environment variables.

All values come from environment variables (or an untracked `.env` file).
Secrets are never logged or included in error messages.
"""

from __future__ import annotations

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class AppConfig(BaseSettings):
    """Runtime configuration.

    Fields map one-to-one to environment variables. `docs_ref` defaults to `main` per the linked source URLs;
    note that `main` breaks reproducibility versus a pinned commit SHA.
    """

    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", env_ignore_empty=True
    )

    # Document source
    docs_repo: str = Field(
        default="https://github.com/greg3000/AI-Eng-Exercise",
        description="Fully qualified GitHub repository URL",
    )
    docs_ref: str = Field(
        default="main",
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
    llm_model: str = Field(
        default="gemini-2.5-flash",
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
        min_length=1,
        description="Chroma collection name",
    )

    # Credentials
    gemini_api_key: str | None = Field(
        default=None,
        description="Gemini API key (required for generation)",
    )

    # LangSmith (optional, off by default)
    langsmith_tracing: bool = Field(default=False)
    langsmith_api_key: str | None = Field(default=None)
    langsmith_project: str | None = Field(default=None)

    # Safety limits
    request_timeout_seconds: int = Field(default=30, gt=0)
    max_archive_bytes: int = Field(default=100 * 1024 * 1024, gt=0)  # 100 MB
    max_member_bytes: int = Field(default=10 * 1024 * 1024, gt=0)  # 10 MB

    # Chunking
    chunk_size_tokens: int = Field(
        default=400, gt=0
    )  # size of chunks kept under 512 for embedding model
    chunk_overlap_tokens: int = Field(default=50, ge=0)  # overlap between chunks

    @model_validator(mode="after")
    def _validate_repo_url(self) -> AppConfig:
        if not self.docs_repo.startswith(("http://", "https://")):
            raise ValueError("docs_repo must be an HTTP(S) URL")
        return self


def load_config() -> AppConfig:
    """Load and validate configuration from environment once at startup.

    Raises `pydantic.ValidationError` with a clear message if required fields
    are missing or invalid. No secret values are included in the error.
    """
    return AppConfig()
