"""Postgres with the pgvector extension as the vector store, in plain SQL.

Needs `pip install -e ".[pgvector]"` and a database with pgvector available
(`docker compose up -d` starts one). The schema is in `sql/schema.sql`; this module
runs the same statements.

Why Postgres: if you already run it, your chunks can live next to the rest of your
data, inside the same transactions, backups and access rules. One `WHERE` clause on
a tenant or permission column gives you filtered search.

> Not exercised by `make test` unless `RAG_TEST_PGVECTOR_URL` is set. See the README.
"""

from collections.abc import Sequence

import psycopg
from psycopg import sql

from rag.embeddings import Vectors
from rag.stores.base import EmbedderMismatchError, check_shape
from rag.types import Chunk

TABLE = "rag_chunks"


def vector_literal(row: Sequence[float]) -> str:
    """Format a vector the way pgvector parses it: `[0.1,0.2,0.3]`.

    Sending the text form and casting with `::vector` avoids a dependency on the
    `pgvector` Python package.

    Args:
        row: The vector.

    Returns:
        The literal.
    """
    return "[" + ",".join(f"{float(x):.7g}" for x in row) + "]"


def create_table_sql(dim: int) -> sql.Composed:
    """DDL for the chunks table and its HNSW index.

    Args:
        dim: The embedding dimension. pgvector needs it fixed per column.

    Returns:
        The composed statement.
    """
    return sql.SQL(
        """
        CREATE TABLE IF NOT EXISTS {table} (
            id          text PRIMARY KEY,
            doc_id      text NOT NULL,
            doc_version text NOT NULL,
            embedder_id text NOT NULL,
            heading     text NOT NULL DEFAULT '',
            content     text NOT NULL,
            embedding   vector({dim}) NOT NULL
        );
        CREATE INDEX IF NOT EXISTS {index} ON {table}
            USING hnsw (embedding vector_cosine_ops);
        """
    ).format(
        table=sql.Identifier(TABLE),
        index=sql.Identifier(f"{TABLE}_embedding_hnsw"),
        dim=sql.Literal(dim),
    )


SEARCH_SQL = sql.SQL(
    # `<=>` is cosine distance; 1 - distance is cosine similarity. ORDER BY the bare
    # distance expression is what lets Postgres use the HNSW index.
    "SELECT id, 1 - (embedding <=> %(q)s::vector) AS score FROM {table} "
    "WHERE embedder_id = %(embedder)s ORDER BY embedding <=> %(q)s::vector LIMIT %(k)s"
).format(table=sql.Identifier(TABLE))

UPSERT_SQL = sql.SQL(
    "INSERT INTO {table} (id, doc_id, doc_version, embedder_id, heading, content, embedding) "
    "VALUES (%s, %s, %s, %s, %s, %s, %s::vector) "
    "ON CONFLICT (id) DO UPDATE SET doc_id = EXCLUDED.doc_id, "
    "doc_version = EXCLUDED.doc_version, embedder_id = EXCLUDED.embedder_id, "
    "heading = EXCLUDED.heading, content = EXCLUDED.content, embedding = EXCLUDED.embedding"
).format(table=sql.Identifier(TABLE))


class PgVectorStore:
    """Chunks and their vectors in one Postgres table."""

    def __init__(self, embedder_id: str, url: str) -> None:
        self.embedder_id = embedder_id
        self._conn = psycopg.connect(url, autocommit=True)
        self._conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
        self._dim: int | None = None
        exists = self._conn.execute("SELECT to_regclass(%s)", (TABLE,)).fetchone()
        if exists and exists[0] is not None:
            others = self._conn.execute(
                sql.SQL("SELECT DISTINCT embedder_id FROM {t} WHERE embedder_id <> %s").format(
                    t=sql.Identifier(TABLE)
                ),
                (embedder_id,),
            ).fetchall()
            if others:
                raise EmbedderMismatchError(
                    f"table {TABLE} holds vectors from {others[0][0]!r}, not {embedder_id!r}"
                )

    def add(self, chunks: Sequence[Chunk], vectors: Vectors) -> None:
        """See `VectorStore.add`."""
        self._dim = check_shape(chunks, vectors, self._dim)
        self._conn.execute(create_table_sql(self._dim))
        with self._conn.cursor() as cur:
            cur.executemany(
                UPSERT_SQL,
                [
                    (
                        c.id,
                        c.doc_id,
                        c.doc_version,
                        self.embedder_id,
                        c.heading,
                        c.text,
                        vector_literal(row.tolist()),
                    )
                    for c, row in zip(chunks, vectors, strict=True)
                ],
            )

    def search(self, vector: Vectors, k: int) -> list[tuple[str, float]]:
        """See `VectorStore.search`."""
        rows = self._conn.execute(
            SEARCH_SQL,
            {"q": vector_literal(vector.tolist()), "embedder": self.embedder_id, "k": k},
        ).fetchall()
        return [(str(r[0]), float(r[1])) for r in rows]

    def __len__(self) -> int:
        row = self._conn.execute(
            sql.SQL("SELECT count(*) FROM {t}").format(t=sql.Identifier(TABLE))
        ).fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        """Close the database connection."""
        self._conn.close()
