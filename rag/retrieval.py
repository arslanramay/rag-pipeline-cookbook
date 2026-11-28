"""Dense, sparse and hybrid retrieval.

- Dense: embed the query, find the nearest chunk vectors.
- Sparse: BM25 over the chunk text.
- Hybrid: run both and merge the two ranked lists with reciprocal rank fusion (RRF).

RRF uses ranks, not scores. Cosine similarities and BM25 scores live on different
scales, and normalising them against each other is fragile; ranks need no
calibration. Each list contributes `1 / (k + rank)` for every chunk it returns, so a
chunk near the top of both lists beats a chunk at the top of only one.
"""

from collections import defaultdict
from collections.abc import Callable, Sequence
from typing import Protocol

from rag.embeddings import Embedder
from rag.keyword import BM25Index
from rag.stores.base import VectorStore, check_compatible
from rag.types import Chunk, ScoredChunk

RRF_K = 60
"""The constant from the original RRF paper (Cormack et al., 2009). Larger values
flatten the difference between rank 1 and rank 10."""


class Retriever(Protocol):
    """Anything that returns the chunks most relevant to a query."""

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        """Find chunks for a query.

        Args:
            query: The search text.
            k: How many chunks to return at most.

        Returns:
            Chunks, best first.
        """
        ...


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = RRF_K
) -> list[tuple[str, float]]:
    """Merge ranked id lists into one.

    Args:
        rankings: Each list holds ids, best first.
        k: The RRF constant.

    Returns:
        (id, fused score) pairs, best first. Ties keep first-seen order.
    """
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda pair: -pair[1])


class DenseRetriever:
    """Nearest neighbours in embedding space."""

    def __init__(self, embedder: Embedder, store: VectorStore, chunks: Sequence[Chunk]) -> None:
        check_compatible(store, embedder)
        self.embedder = embedder
        self.store = store
        self._by_id = {c.id: c for c in chunks}

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        """See `Retriever.retrieve`."""
        hits = self.store.search(self.embedder.embed_query(query), k)
        return [ScoredChunk(self._by_id[cid], score) for cid, score in hits]


class SparseRetriever:
    """BM25 keyword search over chunk text."""

    def __init__(self, chunks: Sequence[Chunk], index: BM25Index | None = None) -> None:
        self._chunks = list(chunks)
        self.index = index or BM25Index([c.text for c in self._chunks])

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        """See `Retriever.retrieve`."""
        return [ScoredChunk(self._chunks[i], s) for i, s in self.index.search(query, k)]


class HybridRetriever:
    """Fuse several retrievers with RRF.

    Each retriever is asked for `candidate_k` results, more than the final `k`, so a
    chunk ranked 8th by one method and 2nd by the other still gets fused.
    """

    def __init__(
        self, retrievers: Sequence[Retriever], candidate_k: int = 20, rrf_k: int = RRF_K
    ) -> None:
        self.retrievers = list(retrievers)
        self.candidate_k = candidate_k
        self.rrf_k = rrf_k

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        """See `Retriever.retrieve`."""
        by_id: dict[str, Chunk] = {}
        rankings: list[list[str]] = []
        for retriever in self.retrievers:
            hits = retriever.retrieve(query, max(self.candidate_k, k))
            rankings.append([h.chunk.id for h in hits])
            by_id.update((h.chunk.id, h.chunk) for h in hits)
        fused = reciprocal_rank_fusion(rankings, self.rrf_k)[:k]
        return [ScoredChunk(by_id[cid], score) for cid, score in fused]


QueryRewriter = Callable[[str], list[str]]
"""A hook that turns one question into one or more search queries.

Use it to expand acronyms, fix typos, add synonyms from a domain glossary, or ask an
LLM for paraphrases (multi-query retrieval). Each query is searched separately and
the results are fused with RRF. Keep the original question in the list, so a bad
rewrite can only add results, never lose the ones the user's words would have found.
"""


def identity_rewriter(question: str) -> list[str]:
    """The default: search with the question exactly as asked.

    Args:
        question: The user's question.

    Returns:
        A one-item list holding the question.
    """
    return [question]


def glossary_rewriter(glossary: dict[str, str]) -> QueryRewriter:
    """A rewriter that adds a second query with known terms swapped for their synonyms.

    A small, offline example of query rewriting: users say "text message" while the
    documents say "SMS". In production the glossary often comes from search logs.

    Args:
        glossary: Lowercase phrase to the wording the documents use.

    Returns:
        The rewriter.
    """

    def rewrite(question: str) -> list[str]:
        lowered = question.lower()
        expanded = lowered
        for phrase, replacement in glossary.items():
            expanded = expanded.replace(phrase, replacement)
        return [question] if expanded == lowered else [question, expanded]

    return rewrite


class Reranker(Protocol):
    """Re-scores a short list of retrieved chunks against the question."""

    def rerank(self, query: str, hits: Sequence[ScoredChunk], k: int) -> list[ScoredChunk]:
        """Reorder candidates.

        Args:
            query: The question.
            hits: Candidates from a retriever.
            k: How many to keep.

        Returns:
            The best `k` candidates, best first, with the reranker's scores.
        """
        ...


class CrossEncoderReranker:
    """A cross-encoder reads the question and a chunk together and scores the pair.

    It is far more accurate than comparing two separately computed vectors, and far
    slower, so it only ever sees the retriever's top candidates. Needs
    `pip install -e ".[local-models]"`; the model downloads on first use.
    """

    def __init__(self, model_name: str, *, model: object = None, batch_size: int = 16) -> None:
        if model is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name)
        self._model = model
        self.model_name = model_name
        self.batch_size = batch_size

    def rerank(self, query: str, hits: Sequence[ScoredChunk], k: int) -> list[ScoredChunk]:
        """See `Reranker.rerank`."""
        if not hits:
            return []
        pairs = [(query, h.chunk.context) for h in hits]
        scores = self._model.predict(pairs, batch_size=self.batch_size)  # type: ignore[attr-defined]
        rescored = [ScoredChunk(h.chunk, float(s)) for h, s in zip(hits, scores, strict=True)]
        rescored.sort(key=lambda h: -h.score)
        return rescored[:k]
