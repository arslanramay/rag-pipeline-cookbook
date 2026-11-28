"""Build a pipeline from `Settings`. The only place that knows every implementation."""

from pathlib import Path

from pydantic import SecretStr

from rag.chunking import make_chunker
from rag.config import Settings
from rag.embeddings import (
    Embedder,
    HashingEmbedder,
    OpenAICompatibleEmbedder,
    SentenceTransformerEmbedder,
)
from rag.generation import FakeGenerator, Generator, OpenAICompatibleGenerator
from rag.loaders import load_directory
from rag.pipeline import RagPipeline
from rag.retrieval import CrossEncoderReranker, Reranker
from rag.stores.base import VectorStore
from rag.stores.memory import InMemoryVectorStore


class ConfigError(ValueError):
    """A setting is missing or contradicts another."""


def _secret(value: SecretStr | None) -> str | None:
    return value.get_secret_value() if value is not None else None


def make_embedder(s: Settings) -> Embedder:
    """Build the configured embedder.

    Args:
        s: Settings.

    Returns:
        The embedder.

    Raises:
        ConfigError: A real model was chosen without naming it.
    """
    if s.embedder == "hashing":
        return HashingEmbedder()
    if not s.embedding_model:
        raise ConfigError("set RAG_EMBEDDING_MODEL to a pinned model name")
    if s.embedder == "openai_compat":
        return OpenAICompatibleEmbedder(
            s.embedding_model,
            s.embedding_base_url,
            _secret(s.embedding_api_key),
            timeout_seconds=s.timeout_seconds,
            max_retries=s.max_retries,
        )
    return SentenceTransformerEmbedder(s.embedding_model)


def make_store(s: Settings, embedder: Embedder) -> VectorStore:
    """Build the configured vector store, bound to the embedder's id.

    Args:
        s: Settings.
        embedder: The embedder whose vectors the store will hold.

    Returns:
        The store.

    Raises:
        ConfigError: pgvector was chosen without a database URL.
    """
    if s.vector_store == "memory":
        return InMemoryVectorStore(embedder.id)
    if s.vector_store == "qdrant":
        from rag.stores.qdrant import QdrantVectorStore

        return QdrantVectorStore(embedder.id, path=s.qdrant_path)
    url = _secret(s.pgvector_url)
    if not url:
        raise ConfigError("set RAG_PGVECTOR_URL to use the pgvector store")
    from rag.stores.pgvector import PgVectorStore

    return PgVectorStore(embedder.id, url)


def make_generator(s: Settings) -> Generator:
    """Build the configured generator.

    Args:
        s: Settings.

    Returns:
        The generator.

    Raises:
        ConfigError: A real model was chosen without naming it.
    """
    if s.generator == "fake":
        return FakeGenerator()
    if not s.chat_model:
        raise ConfigError("set RAG_CHAT_MODEL to a pinned model name")
    return OpenAICompatibleGenerator(
        s.chat_model,
        s.chat_base_url,
        _secret(s.chat_api_key),
        temperature=s.temperature,
        max_tokens=s.max_tokens,
        timeout_seconds=s.timeout_seconds,
        max_retries=s.max_retries,
    )


def make_reranker(s: Settings) -> Reranker | None:
    """Build the configured reranker, if any.

    Args:
        s: Settings.

    Returns:
        The reranker, or None.

    Raises:
        ConfigError: A cross-encoder was chosen without naming it.
    """
    if s.reranker == "none":
        return None
    if not s.reranker_model:
        raise ConfigError("set RAG_RERANKER_MODEL to use the cross-encoder reranker")
    return CrossEncoderReranker(s.reranker_model)


def build_pipeline(s: Settings, *, index: bool = True) -> RagPipeline:
    """Build a pipeline from settings and, by default, index the corpus.

    Args:
        s: Settings.
        index: Whether to load and index `corpus_dir` now.

    Returns:
        The pipeline.

    Raises:
        ConfigError: The corpus folder is missing or holds no supported files.
    """
    embedder = make_embedder(s)
    pipeline = RagPipeline(
        chunker=make_chunker(s.chunker),
        embedder=embedder,
        store=make_store(s, embedder),
        generator=make_generator(s),
        retriever=s.retriever,
        top_k=s.top_k,
        candidate_k=s.candidate_k,
        min_support=s.min_support,
        reranker=make_reranker(s),
    )
    if index:
        corpus = Path(s.corpus_dir)
        if not corpus.is_dir():
            raise ConfigError(f"corpus folder not found: {corpus}")
        docs = load_directory(corpus)
        if not docs:
            raise ConfigError(f"no .md, .txt or .pdf files in {corpus}")
        pipeline.index(docs)
    return pipeline
