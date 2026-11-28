"""The interface every vector store implements, and the one guard they all share."""

from collections.abc import Sequence
from typing import Protocol

from rag.embeddings import Embedder, Vectors
from rag.types import Chunk


class EmbedderMismatchError(ValueError):
    """Vectors from one embedding model were about to meet vectors from another.

    Cosine similarity between vectors from two different models is noise. When you
    change the embedding model, build a new index and re-embed every chunk.
    """


class VectorStore(Protocol):
    """Stores one vector per chunk and finds the nearest chunks to a query vector."""

    embedder_id: str

    def add(self, chunks: Sequence[Chunk], vectors: Vectors) -> None:
        """Store or replace vectors, one row per chunk, matched by chunk id.

        Args:
            chunks: The chunks the vectors belong to.
            vectors: A `(len(chunks), dim)` array of unit-length rows.
        """
        ...

    def search(self, vector: Vectors, k: int) -> list[tuple[str, float]]:
        """The `k` chunks most similar to `vector`.

        Args:
            vector: A unit-length query vector.
            k: How many results to return at most.

        Returns:
            (chunk id, cosine similarity) pairs, best first.
        """
        ...

    def __len__(self) -> int:
        """Number of stored vectors."""
        ...


def check_compatible(store: VectorStore, embedder: Embedder) -> None:
    """Refuse to pair a store with an embedder other than the one it was built for.

    Args:
        store: The vector store.
        embedder: The embedder about to write to it or query it.

    Raises:
        EmbedderMismatchError: The ids differ.
    """
    if store.embedder_id != embedder.id:
        raise EmbedderMismatchError(
            f"store holds vectors from {store.embedder_id!r} but the embedder is "
            f"{embedder.id!r}; re-embed into a new store"
        )


def check_shape(chunks: Sequence[Chunk], vectors: Vectors, dim: int | None) -> int:
    """Validate a batch before it is written and return its dimension.

    Args:
        chunks: The chunks being added.
        vectors: Their vectors.
        dim: The store's dimension so far, or None if it is empty.

    Returns:
        The vectors' dimension.

    Raises:
        ValueError: Row count or dimension does not match.
    """
    if vectors.ndim != 2 or vectors.shape[0] != len(chunks):
        raise ValueError(f"expected {len(chunks)} vectors, got shape {vectors.shape}")
    if dim is not None and vectors.shape[1] != dim:
        raise EmbedderMismatchError(f"store dimension is {dim}, vectors have {vectors.shape[1]}")
    return int(vectors.shape[1])
