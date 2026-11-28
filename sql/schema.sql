-- Schema for the pgvector store. rag/stores/pgvector.py runs the same statements,
-- so this file is for reading and for initialising the compose database.
--
-- The vector size must match the embedding model: 1024 for the default hashing
-- embedder. A different model needs a different column size, and a fresh table:
-- vectors from two models must never share an index.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS rag_chunks (
    id          text PRIMARY KEY,          -- chunk id, e.g. billing.md#refunds
    doc_id      text NOT NULL,             -- source document, for citations and deletes
    doc_version text NOT NULL,             -- content hash; find chunks from stale copies
    embedder_id text NOT NULL,             -- which model made the vector
    heading     text NOT NULL DEFAULT '',
    content     text NOT NULL,
    embedding   vector(1024) NOT NULL
);

-- HNSW is an approximate index: much faster than a full scan on large tables, at the
-- cost of occasionally missing a true nearest neighbour. vector_cosine_ops matches
-- the `<=>` cosine distance operator used in queries.
CREATE INDEX IF NOT EXISTS rag_chunks_embedding_hnsw
    ON rag_chunks USING hnsw (embedding vector_cosine_ops);

-- Re-indexing one document: delete its old chunks, then insert the new ones.
CREATE INDEX IF NOT EXISTS rag_chunks_doc_id ON rag_chunks (doc_id);
