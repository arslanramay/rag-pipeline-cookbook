"""The golden set and how its evidence maps onto chunks.

Each golden question lists its evidence as exact quotes from the corpus. A quote is
located in its document once, and any chunk whose context span covers most of the
quote counts as relevant. That makes one golden set usable with every chunker.

Each question also lists `expected_chunk_ids` for the default heading-aware chunker:
the ids you would write by hand. A test checks that the two agree, so the hand-written
ids cannot drift from the quotes.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from rag.types import Chunk, Document

GOLDEN_PATH = Path(__file__).parent / "golden.jsonl"


@dataclass(frozen=True)
class Evidence:
    """An exact quote that a correct answer depends on."""

    doc: str
    quote: str


@dataclass(frozen=True)
class GoldenItem:
    """One labelled question. No evidence means the corpus cannot answer it."""

    id: str
    question: str
    evidence: tuple[Evidence, ...]
    expected_chunk_ids: tuple[str, ...]

    @property
    def answerable(self) -> bool:
        """Whether the corpus contains the answer."""
        return bool(self.evidence)


def load_golden(path: Path = GOLDEN_PATH) -> list[GoldenItem]:
    """Read the golden set, one JSON object per line.

    Args:
        path: The JSONL file.

    Returns:
        The items in file order.
    """
    items: list[GoldenItem] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        raw = json.loads(line)
        items.append(
            GoldenItem(
                id=raw["id"],
                question=raw["question"],
                evidence=tuple(Evidence(e["doc"], e["quote"]) for e in raw["evidence"]),
                expected_chunk_ids=tuple(raw.get("expected_chunk_ids", [])),
            )
        )
    return items


def evidence_span(doc: Document, quote: str) -> tuple[int, int]:
    """Locate a quote in its document.

    Args:
        doc: The document.
        quote: Exact text expected to occur once.

    Returns:
        The (start, end) character span.

    Raises:
        ValueError: The quote is missing or occurs more than once, which would make
            relevance ambiguous.
    """
    start = doc.text.find(quote)
    if start == -1:
        raise ValueError(f"quote not found in {doc.id}: {quote!r}")
    if doc.text.find(quote, start + 1) != -1:
        raise ValueError(f"quote occurs more than once in {doc.id}: {quote!r}")
    return start, start + len(quote)


def covers(chunk: Chunk, span: tuple[int, int]) -> bool:
    """Whether a chunk's context holds at least half of an evidence span.

    Half, not all, so a quote split across two overlapping fixed-size windows still
    counts for the window holding most of it.

    Args:
        chunk: The chunk.
        span: The evidence span in the same document.

    Returns:
        True if the overlap is at least half the span's length.
    """
    overlap = min(chunk.context_end, span[1]) - max(chunk.context_start, span[0])
    return overlap * 2 >= span[1] - span[0]


def relevance_groups(
    item: GoldenItem, chunks: Sequence[Chunk], docs: Mapping[str, Document]
) -> list[set[str]]:
    """One group of covering chunk ids per piece of evidence.

    Args:
        item: The golden question.
        chunks: Every indexed chunk.
        docs: Documents by id.

    Returns:
        The groups, in evidence order.
    """
    groups: list[set[str]] = []
    for ev in item.evidence:
        span = evidence_span(docs[ev.doc], ev.quote)
        groups.append({c.id for c in chunks if c.doc_id == ev.doc and covers(c, span)})
    return groups
