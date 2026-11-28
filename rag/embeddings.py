"""Embedders turn text into vectors that can be compared with cosine similarity.

Three implementations share one small interface:

- `HashingEmbedder`: deterministic, offline, no model. It is a *lexical* embedding
  (words and character trigrams hashed into a fixed-size vector), so it matches
  shared words and word fragments, not meaning. It exists so the whole pipeline runs
  and tests in seconds with no downloads. Swap in a real model before drawing
  conclusions about semantic search.
- `OpenAICompatibleEmbedder`: any `/embeddings` endpoint in the OpenAI format
  (OpenAI, Ollama, vLLM, LM Studio, LiteLLM).
- `SentenceTransformerEmbedder`: a local model through `sentence-transformers`,
  installed with the `local-models` extra.

`id` names the model. Vector stores record it and refuse vectors from a different
model, because similarity between vectors from two models means nothing.
"""

import hashlib
import math
from collections import Counter
from collections.abc import Sequence
from typing import Any, Protocol

import httpx
import numpy as np
from numpy.typing import NDArray

from rag.http import ModelServerError, post_json
from rag.text import tokenize

Vectors = NDArray[np.float32]


class Embedder(Protocol):
    """Anything that embeds documents and queries into the same vector space."""

    id: str
    dim: int

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """Embed texts to be stored.

        Args:
            texts: Chunk texts.

        Returns:
            A `(len(texts), dim)` array of unit-length rows.
        """
        ...

    def embed_query(self, text: str) -> Vectors:
        """Embed a search query.

        Some models expect a different prefix for queries than for documents, which
        is why this is a separate method.

        Args:
            text: The query.

        Returns:
            A `(dim,)` unit-length vector.
        """
        ...


def normalize(matrix: Vectors) -> Vectors:
    """Scale each row to unit length so a dot product equals cosine similarity.

    Args:
        matrix: A 2-D array.

    Returns:
        The normalised array. All-zero rows stay zero.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32)


class HashingEmbedder:
    """Hash words and character trigrams into a fixed-size, signed, unit vector.

    Trigrams make "refund" and "refunded" overlap even though they are different
    words, which BM25 (exact tokens) cannot do. Counts are log-scaled so a word
    repeated ten times does not dominate.
    """

    def __init__(self, dim: int = 1024, trigram_weight: float = 0.5) -> None:
        self.dim = dim
        self.trigram_weight = trigram_weight
        self.id = f"hashing-v1-{dim}"

    def _features(self, text: str) -> Counter[str]:
        feats: Counter[str] = Counter()
        for token in tokenize(text):
            feats["w:" + token] += 1
            padded = f"#{token}#"
            for i in range(len(padded) - 2):
                feats["t:" + padded[i : i + 3]] += 1
        return feats

    def _vector(self, text: str) -> Vectors:
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat, count in self._features(text).items():
            # blake2b, not hash(): Python salts hash() per process, which would give
            # different vectors on every run.
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            value = int.from_bytes(digest, "little")
            sign = 1.0 if value & 1 else -1.0
            weight = 1.0 if feat.startswith("w:") else self.trigram_weight
            vec[(value >> 1) % self.dim] += sign * weight * (1.0 + math.log(count))
        return vec

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """See `Embedder.embed_documents`."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return normalize(np.stack([self._vector(t) for t in texts]))

    def embed_query(self, text: str) -> Vectors:
        """See `Embedder.embed_query`."""
        row: Vectors = self.embed_documents([text])[0]
        return row


class OpenAICompatibleEmbedder:
    """Calls `POST {base_url}/embeddings` in batches.

    Works with OpenAI and with Ollama's OpenAI-compatible API
    (`http://localhost:11434/v1`). `dim` is discovered from the first reply.
    """

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        *,
        timeout_seconds: float = 30.0,
        max_retries: int = 2,
        batch_size: int = 64,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers=headers,
            timeout=timeout_seconds,
            transport=transport,
        )
        self.id = f"openai-compat:{model}"
        self.model = model
        self.dim = 0
        self.max_retries = max_retries
        self.batch_size = batch_size

    def _embed(self, texts: Sequence[str]) -> Vectors:
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.batch_size):
            batch = list(texts[i : i + self.batch_size])
            data = post_json(
                self._client,
                "embeddings",
                {"model": self.model, "input": batch},
                max_retries=self.max_retries,
            )
            try:
                # The API may return items out of order; `index` says where each goes.
                items = sorted(data["data"], key=lambda d: d["index"])
                rows.extend([list(map(float, d["embedding"])) for d in items])
            except (KeyError, TypeError, ValueError) as exc:
                raise ModelServerError("embeddings reply has an unexpected shape") from exc
            if len(items) != len(batch):
                raise ModelServerError("embeddings reply has the wrong number of vectors")
        matrix = normalize(np.asarray(rows, dtype=np.float32))
        self.dim = int(matrix.shape[1])
        return matrix

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """See `Embedder.embed_documents`."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._embed(texts)

    def embed_query(self, text: str) -> Vectors:
        """See `Embedder.embed_query`."""
        row: Vectors = self._embed([text])[0]
        return row


class SentenceTransformerEmbedder:
    """A local `sentence-transformers` model. Needs `pip install -e ".[local-models]"`.

    Some models are trained with instructions in front of the text (the E5 family
    expects `query: ` and `passage: `). Pass them as `query_prefix` and
    `document_prefix`; the model card says which, if any.
    """

    def __init__(
        self,
        model_name: str,
        *,
        query_prefix: str = "",
        document_prefix: str = "",
        model: Any = None,
    ) -> None:
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
        self._model = model
        self.id = f"sentence-transformers:{model_name}"
        self.query_prefix = query_prefix
        self.document_prefix = document_prefix
        # sentence-transformers 6 renamed this from get_sentence_embedding_dimension.
        self.dim = int(self._model.get_embedding_dimension())

    def _encode(self, texts: list[str]) -> Vectors:
        out = self._model.encode(texts, normalize_embeddings=True, convert_to_numpy=True)
        return np.asarray(out, dtype=np.float32)

    def embed_documents(self, texts: Sequence[str]) -> Vectors:
        """See `Embedder.embed_documents`."""
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return self._encode([self.document_prefix + t for t in texts])

    def embed_query(self, text: str) -> Vectors:
        """See `Embedder.embed_query`."""
        row: Vectors = self._encode([self.query_prefix + text])[0]
        return row
