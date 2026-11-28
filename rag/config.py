"""Every setting in one place, read from the environment (prefix `RAG_`) or `.env`."""

from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Pipeline settings. Defaults run fully offline."""

    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    corpus_dir: str = "corpus"
    chunker: Literal["fixed", "recursive", "markdown", "sentence_window"] = "markdown"
    retriever: Literal["dense", "sparse", "hybrid"] = "hybrid"
    top_k: int = Field(default=5, ge=1, le=50)
    candidate_k: int = Field(default=20, ge=1, le=200)
    min_support: float = Field(default=0.5, ge=0.0, le=1.0)

    embedder: Literal["hashing", "openai_compat", "sentence_transformers"] = "hashing"
    embedding_model: str = ""
    embedding_base_url: str = "http://localhost:11434/v1"
    embedding_api_key: SecretStr | None = None

    vector_store: Literal["memory", "qdrant", "pgvector"] = "memory"
    qdrant_path: str | None = None
    pgvector_url: SecretStr | None = None

    generator: Literal["fake", "openai_compat"] = "fake"
    chat_model: str = ""
    chat_base_url: str = "http://localhost:11434/v1"
    chat_api_key: SecretStr | None = None
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    max_tokens: int = Field(default=400, ge=1, le=8192)

    reranker: Literal["none", "cross_encoder"] = "none"
    reranker_model: str = ""

    timeout_seconds: float = Field(default=60.0, gt=0)
    max_retries: int = Field(default=2, ge=0, le=10)

    host: str = "127.0.0.1"
    port: int = 8181
    log_level: str = "INFO"
