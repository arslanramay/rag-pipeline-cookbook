"""Qdrant as the vector store. Needs `pip install -e ".[qdrant]"`.

`location=":memory:"` or `path="./qdrant-data"` runs Qdrant's local mode inside this
process: no server, no Docker, same client API. Point `url` at a Qdrant server for
production and nothing else changes.
"""

import uuid
from collections.abc import Sequence

from qdrant_client import QdrantClient, models

from rag.embeddings import Vectors
from rag.stores.base import EmbedderMismatchError, check_shape
from rag.types import Chunk

# Qdrant point ids must be integers or UUIDs. A UUID derived from the chunk id keeps
# re-indexing idempotent: the same chunk always lands on the same point.
_NAMESPACE = uuid.UUID("6f1c2a52-6b8e-4d39-9a0e-3f0c6f6f2b11")


class QdrantVectorStore:
    """One Qdrant collection per index, cosine distance."""

    def __init__(
        self,
        embedder_id: str,
        *,
        collection: str = "chunks",
        location: str | None = ":memory:",
        path: str | None = None,
        url: str | None = None,
    ) -> None:
        if path is not None or url is not None:
            location = None
        self.embedder_id = embedder_id
        self.collection = collection
        self._client = QdrantClient(location=location, path=path, url=url)
        self._dim: int | None = None
        if self._client.collection_exists(collection):
            points, _ = self._client.scroll(collection, limit=1, with_payload=True)
            stored = points[0].payload.get("embedder_id") if points and points[0].payload else None
            if stored is not None and stored != embedder_id:
                # Close first: local mode holds a file lock that would outlive us.
                self._client.close()
                raise EmbedderMismatchError(
                    f"collection {collection!r} holds vectors from {stored!r}, not {embedder_id!r}"
                )

    def add(self, chunks: Sequence[Chunk], vectors: Vectors) -> None:
        """See `VectorStore.add`."""
        self._dim = check_shape(chunks, vectors, self._dim)
        if not self._client.collection_exists(self.collection):
            self._client.create_collection(
                self.collection,
                vectors_config=models.VectorParams(size=self._dim, distance=models.Distance.COSINE),
            )
        self._client.upsert(
            self.collection,
            points=[
                models.PointStruct(
                    id=str(uuid.uuid5(_NAMESPACE, chunk.id)),
                    vector=row.tolist(),
                    payload={
                        "chunk_id": chunk.id,
                        "doc_id": chunk.doc_id,
                        "doc_version": chunk.doc_version,
                        "embedder_id": self.embedder_id,
                    },
                )
                for chunk, row in zip(chunks, vectors, strict=True)
            ],
        )

    def search(self, vector: Vectors, k: int) -> list[tuple[str, float]]:
        """See `VectorStore.search`."""
        if k <= 0 or not self._client.collection_exists(self.collection):
            return []
        result = self._client.query_points(
            self.collection, query=vector.tolist(), limit=k, with_payload=True
        )
        return [(str(p.payload["chunk_id"]), float(p.score)) for p in result.points if p.payload]

    def __len__(self) -> int:
        if not self._client.collection_exists(self.collection):
            return 0
        return int(self._client.count(self.collection).count)

    def close(self) -> None:
        """Release the local storage lock or the server connection."""
        self._client.close()
