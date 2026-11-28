import os
from pathlib import Path

import pytest

from rag.chunking import make_chunker
from rag.embeddings import HashingEmbedder
from rag.generation import FakeGenerator
from rag.loaders import load_directory
from rag.pipeline import RagPipeline, RetrieverMode
from rag.stores.memory import InMemoryVectorStore
from rag.types import Document

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"


def make_doc(text: str, doc_id: str = "doc.md") -> Document:
    """A document built in memory, for chunker and retriever tests."""
    return Document(id=doc_id, text=text, version="test", source=doc_id)


@pytest.fixture(scope="session")
def corpus_docs() -> list[Document]:
    return load_directory(CORPUS)


def build_offline(
    docs: list[Document], retriever: RetrieverMode = "hybrid", **kwargs: object
) -> RagPipeline:
    embedder = HashingEmbedder()
    pipeline = RagPipeline(
        chunker=make_chunker("markdown"),
        embedder=embedder,
        store=InMemoryVectorStore(embedder.id),
        generator=FakeGenerator(),
        retriever=retriever,
        **kwargs,  # type: ignore[arg-type]
    )
    pipeline.index(docs)
    return pipeline


@pytest.fixture(scope="session")
def pipeline(corpus_docs: list[Document]) -> RagPipeline:
    return build_offline(corpus_docs)


@pytest.fixture
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    """Run from an empty folder with only RAG_CORPUS_DIR set.

    Keeps a developer's .env and RAG_* variables out of tests that build `Settings()`.
    """
    for key in list(os.environ):
        if key.startswith("RAG_"):
            monkeypatch.delenv(key)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("RAG_CORPUS_DIR", str(CORPUS))
    return tmp_path
