# Storage

A vector store keeps one vector per chunk and returns the chunks nearest to a query vector. Three implementations share one interface in [rag/stores/base.py](../rag/stores/base.py): `add(chunks, vectors)`, `search(vector, k)` and `len()`.

| Store | File | Runs | Verified here |
|---|---|---|---|
| In-memory numpy | [memory.py](../rag/stores/memory.py) | in the process | Yes, by tests and every eval run |
| Qdrant | [qdrant.py](../rag/stores/qdrant.py) | in the process (local mode), or against a server | Local mode, in memory and on disk, by tests |
| Postgres + pgvector | [pgvector.py](../rag/stores/pgvector.py) | against a database | **No.** Its integration test is skipped unless a database is provided |

## In memory: exact search with one matrix multiply

`InMemoryVectorStore` keeps every vector in one numpy array. A search multiplies the query vector by the whole matrix and takes the top k with `argpartition`. That is exact (it never misses the true nearest neighbour), has no index to build, and on a laptop it is fast enough for tens of thousands of chunks.

It is also gone when the process exits, and every process has its own copy.

## Qdrant in local mode

```bash
RAG_VECTOR_STORE=qdrant make eval                           # in memory
RAG_VECTOR_STORE=qdrant RAG_QDRANT_PATH=./qdrant-data make eval   # on disk
```

`qdrant-client` can run Qdrant's engine inside your process (`location=":memory:"` or `path=...`) with the same API as a Qdrant server. That makes it a good way to develop against Qdrant without running a container. For production, pass `url=` to `QdrantVectorStore` and nothing else changes. A test checks that local Qdrant returns the same ranking and scores as the numpy store.

Point ids are UUIDs derived from the chunk id, so re-indexing the same chunk overwrites its point instead of duplicating it.

## pgvector: vectors next to the rest of your data

If you already run Postgres, keeping chunks there means one fewer system: the same backups, transactions and access rules, and filtered search is a `WHERE` clause. The schema is in [sql/schema.sql](../sql/schema.sql):

- `embedding vector(1024)`: the column size must match the model. A different model needs a new table.
- An HNSW index with `vector_cosine_ops`, matching the `<=>` cosine distance operator in queries.
- `embedder_id`, `doc_id` and `doc_version` on every row, for the mismatch guard, deletes and freshness checks.

The store sends vectors as text (`'[0.1,0.2,...]'::vector`), so it needs only `psycopg`, not the `pgvector` Python package.

> [!WARNING]
> The pgvector store and its integration test have not been run in this repository, because Docker was not available when it was written. The SQL builders are unit-tested; the round trip is not. To try it:
>
> ```bash
> make db-up
> RAG_TEST_PGVECTOR_URL=postgresql://rag:rag@localhost:5433/rag make test
> ```
>
> The test drops and recreates `rag_chunks`, so point `RAG_TEST_PGVECTOR_URL` only at a throwaway database. Please report anything that breaks.

## Do I need a vector database?

Often not at first. Rough guidance:

| Situation | Store |
|---|---|
| Up to tens of thousands of chunks, one process, rebuilt at startup | In memory |
| You already run Postgres, need filters, transactions or per-tenant access | pgvector |
| Millions of vectors, heavy filtering, or a dedicated search service | Qdrant (or another vector database) |

Exact search over a matrix degrades linearly with size. Approximate indexes such as HNSW stay fast at large sizes but occasionally miss a true nearest neighbour; that trade-off is tunable, and worth measuring with the [evaluation](07-evaluation.md) once you switch.

## The guard every store shares

`check_compatible(store, embedder)` raises `EmbedderMismatchError` if the store was built for a different embedding model. `check_shape` refuses a batch whose dimension differs from what is already stored. Both exist because a mixed index raises no error on its own; it just returns worse results.

Next: [Retrieval](04-retrieval.md).
