from collections.abc import Sequence
from typing import Any

import pytest

from rag.pipeline import RagPipeline
from rag.retrieval import (
    CrossEncoderReranker,
    HybridRetriever,
    glossary_rewriter,
    identity_rewriter,
    reciprocal_rank_fusion,
)
from rag.types import Chunk, Document, ScoredChunk
from tests.conftest import build_offline


def test_rrf_rewards_agreement_between_lists() -> None:
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "c", "a"]], k=60)

    assert fused[0][0] == "b"
    assert dict(fused)["b"] == pytest.approx(1 / 62 + 1 / 61)


def test_rrf_includes_items_found_by_only_one_list() -> None:
    fused = dict(reciprocal_rank_fusion([["a"], ["z"]]))

    assert set(fused) == {"a", "z"}


class _ListRetriever:
    def __init__(self, chunks: Sequence[Chunk]) -> None:
        self.chunks = list(chunks)
        self.asked_k: list[int] = []

    def retrieve(self, query: str, k: int) -> list[ScoredChunk]:
        self.asked_k.append(k)
        return [ScoredChunk(c, 1.0) for c in self.chunks[:k]]


def _chunk(cid: str) -> Chunk:
    return Chunk(
        id=cid,
        doc_id="d",
        doc_version="v",
        text=cid,
        start=0,
        end=1,
        context=cid,
        context_start=0,
        context_end=1,
    )


def test_hybrid_asks_each_retriever_for_candidates_and_fuses() -> None:
    a, b, c = _chunk("a"), _chunk("b"), _chunk("c")
    first, second = _ListRetriever([a, b]), _ListRetriever([b, c])

    hits = HybridRetriever([first, second], candidate_k=7).retrieve("q", k=2)

    assert first.asked_k == [7] and second.asked_k == [7]
    assert [h.chunk.id for h in hits] == ["b", "a"]


@pytest.mark.parametrize("mode", ["dense", "sparse", "hybrid"])
def test_each_retriever_finds_the_refund_section(mode: Any, corpus_docs: list[Document]) -> None:
    pipeline = build_offline(corpus_docs, retriever=mode)

    ids = [h.chunk.id for h in pipeline.retrieve("refund monthly plan 14 days", 3)]

    assert "billing.md#refunds" in ids


def test_sparse_finds_exact_error_code(corpus_docs: list[Document]) -> None:
    pipeline = build_offline(corpus_docs, retriever="sparse")

    assert pipeline.retrieve("AN-4033", 1)[0].chunk.id == "api.md#errors"


def test_identity_and_glossary_rewriters() -> None:
    rewrite = glossary_rewriter({"text message": "sms"})

    assert identity_rewriter("q") == ["q"]
    assert rewrite("Codes by text message?") == ["Codes by text message?", "codes by sms?"]
    assert rewrite("Unrelated question") == ["Unrelated question"]


def test_pipeline_fuses_multiple_rewritten_queries(corpus_docs: list[Document]) -> None:
    calls: list[str] = []

    def rewriter(q: str) -> list[str]:
        calls.append(q)
        return [q, "SMS codes intercepted"]

    pipeline = build_offline(corpus_docs, rewriter=rewriter)
    ids = [h.chunk.id for h in pipeline.retrieve("Can I get codes by text message?", 3)]

    assert calls == ["Can I get codes by text message?"]
    assert "security.md#two-factor-authentication" in ids


class _StubCrossEncoder:
    """Scores pairs by whether the passage mentions 'webhook'; mimics CrossEncoder.predict."""

    def __init__(self) -> None:
        self.pairs: list[tuple[str, str]] = []

    def predict(self, pairs: list[tuple[str, str]], batch_size: int = 32) -> list[float]:
        self.pairs.extend(pairs)
        return [1.0 if "webhook" in passage.lower() else 0.0 for _, passage in pairs]


def test_cross_encoder_reranker_reorders_by_model_score() -> None:
    model = _StubCrossEncoder()
    reranker = CrossEncoderReranker("cross-encoder/test", model=model)
    hits = [ScoredChunk(_chunk("rate limits"), 0.9), ScoredChunk(_chunk("webhook retries"), 0.1)]

    out = reranker.rerank("how are webhooks retried", hits, k=1)

    assert [h.chunk.id for h in out] == ["webhook retries"]
    assert out[0].score == 1.0
    assert model.pairs[0] == ("how are webhooks retried", "rate limits")
    assert reranker.rerank("q", [], k=3) == []


def test_pipeline_reranks_from_a_wider_candidate_pool(corpus_docs: list[Document]) -> None:
    pipeline = build_offline(
        corpus_docs, reranker=CrossEncoderReranker("x", model=_StubCrossEncoder())
    )

    hits = pipeline.retrieve("webhook", 2)

    assert len(hits) == 2
    assert all("webhook" in h.chunk.context.lower() for h in hits)


def test_retrieve_before_index_raises() -> None:
    from rag.chunking import make_chunker
    from rag.embeddings import HashingEmbedder
    from rag.generation import FakeGenerator
    from rag.stores.memory import InMemoryVectorStore

    e = HashingEmbedder()
    pipeline = RagPipeline(
        chunker=make_chunker("markdown"),
        embedder=e,
        store=InMemoryVectorStore(e.id),
        generator=FakeGenerator(),
    )
    with pytest.raises(RuntimeError, match="index"):
        pipeline.retrieve("q")
