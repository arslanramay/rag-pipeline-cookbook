import logging
from collections.abc import Sequence

import pytest

from rag.chunking import make_chunker
from rag.embeddings import HashingEmbedder, Vectors
from rag.generation import FakeGenerator
from rag.keyword import BM25Index
from rag.pipeline import RagPipeline, support_score
from rag.stores.base import EmbedderMismatchError
from rag.stores.memory import InMemoryVectorStore
from rag.types import Chunk, Document
from tests.conftest import build_offline


def test_ask_answers_with_a_citation_to_the_right_section(pipeline: RagPipeline) -> None:
    answer = pipeline.ask("How long do I have to get a refund on a monthly plan?")

    assert answer.answered
    assert "14 days" in answer.text
    assert [c.chunk_id for c in answer.citations] == ["billing.md#refunds"]
    assert len(answer.sources) == 5


def test_ask_refuses_when_retrieved_text_does_not_cover_the_question(
    pipeline: RagPipeline,
) -> None:
    answer = pipeline.ask("Does Acme Notes integrate with Slack?")

    assert not answer.answered
    assert answer.reason == "no_relevant_context"
    assert answer.citations == []
    assert answer.sources  # still returned, so a caller can log what was found


def test_support_score_weights_rare_terms(
    corpus_docs: list[Document], pipeline: RagPipeline
) -> None:
    index = BM25Index([c.text for c in pipeline.chunks])
    refunds = [c for c in pipeline.chunks if c.id == "billing.md#refunds"]

    on_topic = support_score("monthly refund", refunds, index)
    off_topic = support_score("monthly slack", refunds, index)

    assert on_topic == pytest.approx(1.0)
    assert 0 < off_topic < 0.5
    assert support_score("the of", refunds, index) == 0.0


def test_min_support_zero_disables_the_guard(corpus_docs: list[Document]) -> None:
    pipeline = build_offline(corpus_docs, min_support=0.0)

    assert pipeline.ask("Does Acme Notes integrate with Slack?").reason != "no_relevant_context"


class _UncitedGenerator:
    id = "uncited"

    def generate(self, question: str, sources: Sequence[Chunk]) -> str:
        return "Thirty days, I think."


def test_ask_refuses_an_answer_without_citations(corpus_docs: list[Document]) -> None:
    pipeline = build_offline(corpus_docs)
    pipeline.generator = _UncitedGenerator()

    answer = pipeline.ask("How long do I have to get a refund on a monthly plan?")

    assert (answer.answered, answer.reason) == (False, "uncited")


def test_sparse_pipeline_never_calls_the_embedder(corpus_docs: list[Document]) -> None:
    class _ExplodingEmbedder(HashingEmbedder):
        def embed_documents(self, texts: Sequence[str]) -> Vectors:
            raise AssertionError("sparse retrieval must not embed")

    e = _ExplodingEmbedder()
    pipeline = RagPipeline(
        chunker=make_chunker("markdown"),
        embedder=e,
        store=InMemoryVectorStore(e.id),
        generator=FakeGenerator(),
        retriever="sparse",
    )

    assert pipeline.index(corpus_docs) == len(pipeline.chunks) > 0
    assert len(pipeline.store) == 0


def test_pipeline_rejects_store_built_for_another_embedder() -> None:
    with pytest.raises(EmbedderMismatchError):
        RagPipeline(
            chunker=make_chunker("markdown"),
            embedder=HashingEmbedder(),
            store=InMemoryVectorStore("openai-compat:other"),
            generator=FakeGenerator(),
        )


def test_pipeline_rejects_unknown_retriever() -> None:
    e = HashingEmbedder()
    with pytest.raises(ValueError, match="unknown retriever"):
        RagPipeline(
            chunker=make_chunker("markdown"),
            embedder=e,
            store=InMemoryVectorStore(e.id),
            generator=FakeGenerator(),
            retriever="semantic",  # type: ignore[arg-type]
        )


def test_ask_logs_ids_but_not_the_question(
    pipeline: RagPipeline, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="rag.pipeline"):
        pipeline.ask("Can I pay with PayPal?")

    line = caplog.records[-1].getMessage()
    assert "rag_answer answered=True" in line
    assert "billing.md#payment-methods" in line
    assert "PayPal" not in line
