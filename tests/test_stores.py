import os
from pathlib import Path

import numpy as np
import pytest

from rag.embeddings import HashingEmbedder
from rag.stores.base import EmbedderMismatchError, check_compatible
from rag.stores.memory import InMemoryVectorStore
from rag.stores.pgvector import create_table_sql, vector_literal
from rag.stores.qdrant import QdrantVectorStore
from rag.types import Chunk
from tests.conftest import make_doc


def _chunks(*ids: str) -> list[Chunk]:
    doc = make_doc("x", "d.md")
    return [
        Chunk(
            id=i,
            doc_id=doc.id,
            doc_version="v",
            text=i,
            start=0,
            end=1,
            context=i,
            context_start=0,
            context_end=1,
        )
        for i in ids
    ]


def _unit(*rows: list[float]) -> np.ndarray:
    m = np.asarray(rows, dtype=np.float32)
    return (m / np.linalg.norm(m, axis=1, keepdims=True)).astype(np.float32)


VECTORS = _unit([1, 0, 0], [0, 1, 0], [0.9, 0.1, 0])
QUERY = _unit([1, 0.05, 0])[0]


def test_memory_store_returns_nearest_first() -> None:
    store = InMemoryVectorStore("model-a")
    store.add(_chunks("a", "b", "c"), VECTORS)

    hits = store.search(QUERY, k=2)

    assert [cid for cid, _ in hits] == ["a", "c"]
    assert hits[0][1] == pytest.approx(float(VECTORS[0] @ QUERY))
    assert len(store) == 3


def test_memory_store_upserts_by_chunk_id() -> None:
    store = InMemoryVectorStore("model-a")
    store.add(_chunks("a", "b"), VECTORS[:2])
    store.add(_chunks("a"), _unit([0, 0, 1]))

    assert len(store) == 2
    assert store.search(_unit([0, 0, 1])[0], k=1)[0][0] == "a"


def test_memory_store_empty_and_zero_k() -> None:
    store = InMemoryVectorStore("model-a")
    assert store.search(QUERY, 3) == []
    store.add(_chunks("a"), VECTORS[:1])
    assert store.search(QUERY, 0) == []
    assert len(store.search(QUERY, 10)) == 1


def test_memory_store_rejects_wrong_dimension_and_row_count() -> None:
    store = InMemoryVectorStore("model-a")
    store.add(_chunks("a"), VECTORS[:1])

    with pytest.raises(EmbedderMismatchError, match="dimension"):
        store.add(_chunks("b"), np.ones((1, 4), dtype=np.float32))
    with pytest.raises(ValueError, match="expected 2 vectors"):
        store.add(_chunks("b", "c"), VECTORS[:1])


def test_check_compatible_refuses_a_different_embedder() -> None:
    store = InMemoryVectorStore("openai-compat:other-model")

    with pytest.raises(EmbedderMismatchError, match="re-embed"):
        check_compatible(store, HashingEmbedder())


def test_qdrant_local_mode_matches_memory_store() -> None:
    qdrant = QdrantVectorStore("model-a", location=":memory:")
    memory = InMemoryVectorStore("model-a")
    assert qdrant.search(QUERY, 3) == [] and len(qdrant) == 0
    for store in (qdrant, memory):
        store.add(_chunks("a", "b", "c"), VECTORS)

    q_hits = qdrant.search(QUERY, k=3)
    m_hits = memory.search(QUERY, k=3)

    assert [c for c, _ in q_hits] == [c for c, _ in m_hits]
    assert [s for _, s in q_hits] == pytest.approx([s for _, s in m_hits], abs=1e-5)
    assert len(qdrant) == 3
    qdrant.close()


def test_qdrant_on_disk_refuses_a_different_embedder(tmp_path: Path) -> None:
    path = str(tmp_path / "qdrant")
    first = QdrantVectorStore("model-a", path=path)
    first.add(_chunks("a"), VECTORS[:1])
    first.close()

    with pytest.raises(EmbedderMismatchError, match="model-a"):
        QdrantVectorStore("model-b", path=path)
    reopened = QdrantVectorStore("model-a", path=path)
    assert len(reopened) == 1
    reopened.close()


def test_pgvector_literal_and_ddl() -> None:
    assert vector_literal([0.5, -1.0, 1e-9]) == "[0.5,-1,1e-09]"
    ddl = create_table_sql(1024).as_string(None)
    assert "vector(1024)" in ddl
    assert "USING hnsw (embedding vector_cosine_ops)" in ddl


@pytest.mark.integration
@pytest.mark.skipif(
    not os.environ.get("RAG_TEST_PGVECTOR_URL"),
    reason="set RAG_TEST_PGVECTOR_URL to a disposable database (make db-up) to run",
)
def test_pgvector_store_round_trip() -> None:  # pragma: no cover - needs Postgres
    # Drops and recreates rag_chunks, so it reads its own variable rather than
    # RAG_PGVECTOR_URL, which may point at a database you care about.
    from rag.stores.pgvector import PgVectorStore

    store = PgVectorStore("test-model-a", os.environ["RAG_TEST_PGVECTOR_URL"])
    store._conn.execute("DROP TABLE IF EXISTS rag_chunks")
    store.add(_chunks("a", "b", "c"), VECTORS)

    assert [c for c, _ in store.search(QUERY, 2)] == ["a", "c"]
    assert len(store) == 3
    with pytest.raises(EmbedderMismatchError):
        PgVectorStore("test-model-b", os.environ["RAG_TEST_PGVECTOR_URL"])
    store._conn.execute("DROP TABLE rag_chunks")
    store.close()
