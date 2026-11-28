"""The pipeline: index documents once, then retrieve and answer per question.

question -> rewrite -> retrieve (dense | sparse | hybrid) -> rerank? -> support check
         -> generate with numbered sources -> validate citations -> answer or refusal
"""

import logging
import time
from collections.abc import Sequence
from dataclasses import replace
from typing import Literal

from rag.chunking import Chunker, chunk_documents
from rag.embeddings import Embedder
from rag.generation import NO_ANSWER_TEXT, Generator, to_answer
from rag.keyword import BM25Index
from rag.prompts import prompt_version
from rag.retrieval import (
    DenseRetriever,
    HybridRetriever,
    QueryRewriter,
    Reranker,
    Retriever,
    SparseRetriever,
    identity_rewriter,
    reciprocal_rank_fusion,
)
from rag.stores.base import VectorStore, check_compatible
from rag.text import tokenize
from rag.types import Answer, Chunk, Document, ScoredChunk

logger = logging.getLogger(__name__)

RetrieverMode = Literal["dense", "sparse", "hybrid"]
RETRIEVER_MODES: tuple[RetrieverMode, ...] = ("dense", "sparse", "hybrid")


def support_score(question: str, chunks: Sequence[Chunk], index: BM25Index) -> float:
    """How much of the question's meaning-bearing vocabulary the chunks contain.

    Each question term is weighted by its IDF, so a rare word like "Slack" counts for
    far more than the product name that appears everywhere. A score near 0 means the
    retrieved text does not talk about what was asked, however highly it ranked.

    This is a cheap, lexical check. It cannot see that "text message" and "SMS" mean
    the same thing, so with a real embedding model you may want a lower threshold or
    a model-based relevance check instead.

    Args:
        question: The user's question.
        chunks: The retrieved chunks.
        index: A BM25 index over the whole collection, for IDF weights.

    Returns:
        A value from 0 to 1.
    """
    terms = set(tokenize(question))
    if not terms:
        return 0.0
    present = set(tokenize(" ".join(c.context for c in chunks)))
    total = sum(index.idf(t) for t in terms)
    return sum(index.idf(t) for t in terms if t in present) / total


class RagPipeline:
    """Holds the indexed chunks and answers questions over them."""

    def __init__(
        self,
        *,
        chunker: Chunker,
        embedder: Embedder,
        store: VectorStore,
        generator: Generator,
        retriever: RetrieverMode = "hybrid",
        top_k: int = 5,
        candidate_k: int = 20,
        min_support: float = 0.5,
        rewriter: QueryRewriter = identity_rewriter,
        reranker: Reranker | None = None,
    ) -> None:
        if retriever not in RETRIEVER_MODES:
            raise ValueError(f"unknown retriever {retriever!r}")
        check_compatible(store, embedder)
        self.chunker = chunker
        self.embedder = embedder
        self.store = store
        self.generator = generator
        self.mode: RetrieverMode = retriever
        self.top_k = top_k
        self.candidate_k = candidate_k
        self.min_support = min_support
        self.rewriter = rewriter
        self.reranker = reranker
        self.chunks: list[Chunk] = []
        self._bm25 = BM25Index([])
        self._retriever: Retriever | None = None

    def index(self, docs: Sequence[Document]) -> int:
        """Chunk, embed and store documents, and build the keyword index.

        Args:
            docs: Documents to index.

        Returns:
            How many chunks were indexed.
        """
        self.chunks = chunk_documents(self.chunker, docs)
        self._bm25 = BM25Index([c.text for c in self.chunks])
        sparse = SparseRetriever(self.chunks, self._bm25)
        if self.mode == "sparse":
            self._retriever = sparse
            return len(self.chunks)
        # Only dense and hybrid need vectors; a sparse pipeline never calls the
        # embedding model, which matters when that model is a paid API.
        self.store.add(self.chunks, self.embedder.embed_documents([c.text for c in self.chunks]))
        dense = DenseRetriever(self.embedder, self.store, self.chunks)
        self._retriever = (
            dense if self.mode == "dense" else HybridRetriever([dense, sparse], self.candidate_k)
        )
        return len(self.chunks)

    def retrieve(self, question: str, k: int | None = None) -> list[ScoredChunk]:
        """Find the chunks to answer from.

        Args:
            question: The user's question.
            k: How many chunks; defaults to `top_k`.

        Returns:
            Chunks, best first.

        Raises:
            RuntimeError: `index` has not been called.
        """
        if self._retriever is None:
            raise RuntimeError("call index() before retrieve()")
        k = k or self.top_k
        fetch = max(self.candidate_k, k) if self.reranker else k
        queries = self.rewriter(question) or [question]
        if len(queries) == 1:
            hits = self._retriever.retrieve(queries[0], fetch)
        else:
            by_id: dict[str, Chunk] = {}
            rankings: list[list[str]] = []
            for q in queries:
                found = self._retriever.retrieve(q, fetch)
                rankings.append([h.chunk.id for h in found])
                by_id.update((h.chunk.id, h.chunk) for h in found)
            fused = reciprocal_rank_fusion(rankings)[:fetch]
            hits = [ScoredChunk(by_id[cid], s) for cid, s in fused]
        if self.reranker:
            hits = self.reranker.rerank(question, hits, k)
        return hits[:k]

    def ask(self, question: str, k: int | None = None) -> Answer:
        """Answer a question from the indexed documents, or refuse.

        Args:
            question: The user's question.
            k: How many chunks to give the generator; defaults to `top_k`.

        Returns:
            The answer, its citations and the chunks the generator was shown.
        """
        started = time.perf_counter()
        hits = self.retrieve(question, k)
        chunks = [h.chunk for h in hits]
        support = support_score(question, chunks, self._bm25) if chunks else 0.0
        if not chunks or support < self.min_support:
            answer = Answer(
                text=NO_ANSWER_TEXT, answered=False, reason="no_relevant_context", sources=hits
            )
        else:
            answer = replace(
                to_answer(self.generator.generate(question, chunks), chunks), sources=hits
            )
        # Ids, sizes and scores only: questions and documents may hold personal data.
        logger.info(
            "rag_answer answered=%s reason=%s support=%.3f chunks=%s cited=%s "
            "generator=%s embedder=%s prompt=%s latency_ms=%.1f",
            answer.answered,
            answer.reason,
            support,
            [c.id for c in chunks],
            [c.chunk_id for c in answer.citations],
            self.generator.id,
            self.embedder.id,
            prompt_version("answer"),
            (time.perf_counter() - started) * 1000,
        )
        return answer
