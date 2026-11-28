"""Exact nearest-neighbour search over a numpy matrix.

One matrix multiply compares the query with every stored vector. That is exact and,
for tens of thousands of chunks, fast enough that you do not need a vector database
yet. Past a few hundred thousand chunks, or once you need the index to survive a
restart and be shared between processes, move to pgvector or Qdrant.
"""

from collections.abc import Sequence

import numpy as np

from rag.embeddings import Vectors
from rag.stores.base import check_shape
from rag.types import Chunk


class InMemoryVectorStore:
    """Vectors in a numpy array, ids in a parallel list."""

    def __init__(self, embedder_id: str) -> None:
        self.embedder_id = embedder_id
        self._ids: list[str] = []
        self._pos: dict[str, int] = {}
        self._matrix: Vectors | None = None

    def add(self, chunks: Sequence[Chunk], vectors: Vectors) -> None:
        """See `VectorStore.add`."""
        dim = None if self._matrix is None else int(self._matrix.shape[1])
        dim = check_shape(chunks, vectors, dim)
        matrix = self._matrix if self._matrix is not None else np.zeros((0, dim), np.float32)
        new_rows: list[Vectors] = []
        for chunk, row in zip(chunks, vectors, strict=True):
            if chunk.id in self._pos:
                matrix[self._pos[chunk.id]] = row
            else:
                self._pos[chunk.id] = len(self._ids)
                self._ids.append(chunk.id)
                new_rows.append(row)
        if new_rows:
            matrix = np.vstack([matrix, np.stack(new_rows)]).astype(np.float32)
        self._matrix = matrix

    def search(self, vector: Vectors, k: int) -> list[tuple[str, float]]:
        """See `VectorStore.search`."""
        if self._matrix is None or not self._ids or k <= 0:
            return []
        scores = self._matrix @ vector
        k = min(k, len(self._ids))
        # argpartition finds the top k in linear time; only those k get sorted.
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.lexsort((top, -scores[top]))]
        return [(self._ids[i], float(scores[i])) for i in top]

    def __len__(self) -> int:
        return len(self._ids)
