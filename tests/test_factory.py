from pathlib import Path

import pytest
from pydantic import SecretStr

from rag.config import Settings
from rag.embeddings import HashingEmbedder, OpenAICompatibleEmbedder
from rag.factory import (
    ConfigError,
    build_pipeline,
    make_embedder,
    make_generator,
    make_reranker,
    make_store,
)
from rag.generation import FakeGenerator, OpenAICompatibleGenerator
from rag.stores.memory import InMemoryVectorStore
from rag.stores.qdrant import QdrantVectorStore
from tests.conftest import CORPUS


def _settings(**overrides: object) -> Settings:
    values: dict[str, object] = {"corpus_dir": str(CORPUS), **overrides}
    return Settings(_env_file=None, **values)  # type: ignore[call-arg, arg-type]


def test_defaults_build_an_offline_pipeline(clean_env: Path) -> None:
    pipeline = build_pipeline(Settings())

    assert isinstance(pipeline.embedder, HashingEmbedder)
    assert isinstance(pipeline.store, InMemoryVectorStore)
    assert isinstance(pipeline.generator, FakeGenerator)
    assert (pipeline.mode, pipeline.top_k, pipeline.min_support) == ("hybrid", 5, 0.5)
    assert len(pipeline.chunks) > 0


def test_real_models_need_a_pinned_name() -> None:
    with pytest.raises(ConfigError, match="RAG_EMBEDDING_MODEL"):
        make_embedder(_settings(embedder="openai_compat"))
    with pytest.raises(ConfigError, match="RAG_CHAT_MODEL"):
        make_generator(_settings(generator="openai_compat"))
    with pytest.raises(ConfigError, match="RAG_RERANKER_MODEL"):
        make_reranker(_settings(reranker="cross_encoder"))


def test_openai_compatible_adapters_are_built_from_settings() -> None:
    s = _settings(
        embedder="openai_compat",
        embedding_model="embed:1",
        generator="openai_compat",
        chat_model="chat:8b",
        chat_api_key=SecretStr("k"),
        embedding_api_key=SecretStr("k"),
    )

    assert isinstance(make_embedder(s), OpenAICompatibleEmbedder)
    gen = make_generator(s)
    assert isinstance(gen, OpenAICompatibleGenerator) and gen.model == "chat:8b"
    assert make_reranker(s) is None


def test_store_selection(tmp_path: Path) -> None:
    e = HashingEmbedder()
    qdrant = make_store(_settings(vector_store="qdrant", qdrant_path=str(tmp_path / "q")), e)
    assert isinstance(qdrant, QdrantVectorStore)
    qdrant.close()
    with pytest.raises(ConfigError, match="RAG_PGVECTOR_URL"):
        make_store(_settings(vector_store="pgvector"), e)


def test_build_pipeline_with_qdrant_answers_like_memory(tmp_path: Path) -> None:
    question = "How long are audit log entries kept?"
    memory = build_pipeline(_settings()).retrieve(question)
    qdrant_pipeline = build_pipeline(
        _settings(vector_store="qdrant", qdrant_path=str(tmp_path / "q"))
    )

    assert [h.chunk.id for h in qdrant_pipeline.retrieve(question)] == [h.chunk.id for h in memory]
    assert isinstance(qdrant_pipeline.store, QdrantVectorStore)
    qdrant_pipeline.store.close()


def test_build_pipeline_reports_missing_or_empty_corpus(tmp_path: Path) -> None:
    with pytest.raises(ConfigError, match="not found"):
        build_pipeline(_settings(corpus_dir=str(tmp_path / "nope")))
    with pytest.raises(ConfigError, match=r"no \.md"):
        build_pipeline(_settings(corpus_dir=str(tmp_path)))
    assert build_pipeline(_settings(), index=False).chunks == []


def test_settings_validate_ranges() -> None:
    with pytest.raises(ValueError):
        _settings(top_k=0)
    with pytest.raises(ValueError):
        _settings(min_support=1.5)
