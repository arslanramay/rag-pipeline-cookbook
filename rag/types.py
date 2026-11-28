"""The data that flows through the pipeline: documents in, chunks stored, answers out."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass(frozen=True)
class Document:
    """One source file after loading.

    Attributes:
        id: Stable identifier, the path relative to the corpus root (`billing.md`).
        text: The full extracted text.
        version: Short content hash. Stored on every chunk so you can tell which
            chunks came from an old copy of the file.
        source: Where the text came from, for display (a path or URL).
    """

    id: str
    text: str
    version: str
    source: str


@dataclass(frozen=True)
class Chunk:
    """A piece of a document that gets embedded, indexed and cited.

    `text` is what the retrievers match against. `context` is what the generator
    reads. They are the same for most chunkers; the sentence-window chunker indexes
    one sentence but hands the model the sentences around it.

    Offsets point into `Document.text`, so any chunk can be traced back to its exact
    place in the source.
    """

    id: str
    doc_id: str
    doc_version: str
    text: str
    start: int
    end: int
    context: str
    context_start: int
    context_end: int
    heading: str = ""


@dataclass(frozen=True)
class ScoredChunk:
    """A chunk with the score a retriever or reranker gave it. Higher is better."""

    chunk: Chunk
    score: float


@dataclass(frozen=True)
class Citation:
    """A numbered source the answer relies on, with enough detail to show it."""

    number: int
    chunk_id: str
    doc_id: str
    heading: str
    snippet: str


NoAnswerReason = Literal["no_relevant_context", "model_declined", "uncited"]


@dataclass(frozen=True)
class Answer:
    """What the pipeline returns for one question.

    `answered` is False whenever the pipeline refuses to answer; `reason` says why.
    `sources` lists every chunk the generator was shown, cited or not, so callers can
    log or display what retrieval found.
    """

    text: str
    answered: bool
    citations: list[Citation] = field(default_factory=list)
    reason: NoAnswerReason | None = None
    sources: list[ScoredChunk] = field(default_factory=list)
