"""Vector stores: keep chunk vectors and return the nearest ones to a query vector."""

from rag.stores.base import EmbedderMismatchError, VectorStore, check_compatible
from rag.stores.memory import InMemoryVectorStore

__all__ = ["EmbedderMismatchError", "InMemoryVectorStore", "VectorStore", "check_compatible"]
