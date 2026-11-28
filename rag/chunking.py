"""Four ways to split a document into chunks.

Every chunker works on character offsets into `Document.text` rather than on copies
of strings. That is what lets the evaluation say "this chunk contains the answer"
for any chunker, and lets a citation point at the exact place in the source.

| Chunker | Splits on | Trade-off |
|---|---|---|
| `fixed` | a character count, with overlap | predictable size; cuts sentences and tables |
| `recursive` | paragraphs, then lines, sentences, words | whole paragraphs; ignores headings |
| `markdown` | headings, then `recursive` for long sections | one topic per chunk; needs structure |
| `sentence_window` | sentences; the model sees neighbours | precise matching; many tiny chunks |
"""

import re
from collections.abc import Sequence
from typing import Protocol

from rag.types import Chunk, Document

Span = tuple[int, int]


class Chunker(Protocol):
    """Anything that turns a document into chunks."""

    name: str

    def chunk(self, doc: Document) -> list[Chunk]:
        """Split one document.

        Args:
            doc: The document to split.

        Returns:
            Chunks in document order with unique ids.
        """
        ...


def _trim(text: str, start: int, end: int) -> Span:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return start, end


def _plain_chunk(doc: Document, chunk_id: str, span: Span, heading: str = "") -> Chunk:
    start, end = span
    text = doc.text[start:end]
    return Chunk(
        id=chunk_id,
        doc_id=doc.id,
        doc_version=doc.version,
        text=text,
        start=start,
        end=end,
        context=text,
        context_start=start,
        context_end=end,
        heading=heading,
    )


def chunk_documents(chunker: Chunker, docs: Sequence[Document]) -> list[Chunk]:
    """Run one chunker over many documents.

    Args:
        chunker: The chunker to use.
        docs: Documents to split.

    Returns:
        All chunks, document by document.

    Raises:
        ValueError: Two chunks share an id, which would make citations ambiguous.
    """
    chunks = [c for doc in docs for c in chunker.chunk(doc)]
    seen: set[str] = set()
    for c in chunks:
        if c.id in seen:
            raise ValueError(f"duplicate chunk id {c.id!r}")
        seen.add(c.id)
    return chunks


class FixedSizeChunker:
    """Windows of about `size` characters, each overlapping the last by `overlap`.

    Window ends move back to the nearest whitespace (within the last fifth of the
    window) so words are not cut in half. The overlap means a sentence that straddles
    a boundary appears whole in at least one chunk, at the cost of storing some text
    twice.
    """

    name = "fixed"

    def __init__(self, size: int = 500, overlap: int = 100) -> None:
        if size <= 0:
            raise ValueError("size must be positive")
        if not 0 <= overlap < size:
            raise ValueError("overlap must be at least 0 and smaller than size")
        self.size = size
        self.overlap = overlap

    def spans(self, text: str) -> list[Span]:
        """Character spans of each window, whitespace trimmed.

        Args:
            text: The text to split.

        Returns:
            Non-empty spans in order.
        """
        spans: list[Span] = []
        n = len(text)
        start = 0
        while start < n:
            end = min(start + self.size, n)
            if end < n:
                floor = start + (self.size * 4) // 5
                cut = max(text.rfind(" ", floor, end), text.rfind("\n", floor, end))
                if cut > start:
                    end = cut
            span = _trim(text, start, end)
            if span[1] > span[0]:
                spans.append(span)
            if end >= n:
                break
            nxt = end - self.overlap
            if nxt <= start:
                nxt = end
            # Start the next window at a word boundary, not mid-word.
            while nxt < end and not text[nxt - 1].isspace():
                nxt += 1
            start = nxt
        return spans

    def chunk(self, doc: Document) -> list[Chunk]:
        """Split one document into fixed-size windows.

        Args:
            doc: The document to split.

        Returns:
            Chunks with ids `<doc>#c<n>`.
        """
        return [
            _plain_chunk(doc, f"{doc.id}#c{i}", span) for i, span in enumerate(self.spans(doc.text))
        ]


class RecursiveChunker:
    """Split on the coarsest separator that works, then pack pieces up to `size`.

    It tries paragraph breaks first, then line breaks, then sentence ends, then
    spaces, and only cuts mid-word when a single word is longer than `size`. Small
    neighbouring pieces are packed back together so chunks are not needlessly tiny.
    """

    name = "recursive"

    def __init__(
        self, size: int = 500, separators: Sequence[str] = ("\n\n", "\n", ". ", " ")
    ) -> None:
        if size <= 0:
            raise ValueError("size must be positive")
        self.size = size
        self.separators = tuple(separators)

    def _split(self, text: str, start: int, end: int, seps: tuple[str, ...]) -> list[Span]:
        if end - start <= self.size:
            return [(start, end)]
        if not seps:
            return [(s, min(s + self.size, end)) for s in range(start, end, self.size)]
        sep, rest = seps[0], seps[1:]
        pieces: list[Span] = []
        pos = start
        while True:
            i = text.find(sep, pos, end)
            if i == -1:
                pieces.append((pos, end))
                break
            # The separator stays on the left piece so spans remain contiguous.
            pieces.append((pos, i + len(sep)))
            pos = i + len(sep)
        if len(pieces) == 1:
            return self._split(text, start, end, rest)
        out: list[Span] = []
        for s, e in pieces:
            out.extend(self._split(text, s, e, rest) if e - s > self.size else [(s, e)])
        return out

    def spans(self, text: str, start: int = 0, end: int | None = None) -> list[Span]:
        """Character spans of each packed piece, whitespace trimmed.

        Args:
            text: The full text.
            start: Where to begin splitting.
            end: Where to stop; defaults to the end of `text`.

        Returns:
            Non-empty spans in order.
        """
        stop = len(text) if end is None else end
        merged: list[Span] = []
        for s, e in self._split(text, start, stop, self.separators):
            if merged and e - merged[-1][0] <= self.size:
                merged[-1] = (merged[-1][0], e)
            else:
                merged.append((s, e))
        trimmed = [_trim(text, s, e) for s, e in merged]
        return [(s, e) for s, e in trimmed if e > s]

    def chunk(self, doc: Document) -> list[Chunk]:
        """Split one document recursively.

        Args:
            doc: The document to split.

        Returns:
            Chunks with ids `<doc>#c<n>`.
        """
        return [
            _plain_chunk(doc, f"{doc.id}#c{i}", span) for i, span in enumerate(self.spans(doc.text))
        ]


_HEADING = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t#]*$")
_FENCE = re.compile(r"^\s*(```|~~~)")
_MARKDOWN_SUFFIXES = (".md", ".markdown")


def slugify(title: str) -> str:
    """A URL-style slug: lowercase words joined by hyphens.

    Args:
        title: A heading.

    Returns:
        The slug, or `section` when the heading has no letters or digits.
    """
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return slug or "section"


class MarkdownHeadingChunker:
    """One chunk per Markdown section, with its heading path in front.

    Each chunk's text starts with the breadcrumb (`Billing and payments > Refunds`),
    so a section whose body never repeats its topic still matches questions about
    that topic. Sections longer than `max_size` are split with `RecursiveChunker`,
    and every part keeps the breadcrumb. Files that are not Markdown fall back to
    `RecursiveChunker` entirely.
    """

    name = "markdown"

    def __init__(self, max_size: int = 1200) -> None:
        if max_size <= 0:
            raise ValueError("max_size must be positive")
        self.max_size = max_size
        self.fallback = RecursiveChunker(size=max_size)

    def _sections(self, text: str) -> list[tuple[str, Span, Span]]:
        """Return (breadcrumb, section span, body span) for every section."""
        headings: list[tuple[int, str, int, int]] = []  # level, title, line start, body start
        in_fence = False
        pos = 0
        for line in text.splitlines(keepends=True):
            stripped = line.rstrip("\n")
            if _FENCE.match(stripped):
                in_fence = not in_fence
            elif not in_fence and (m := _HEADING.match(stripped)):
                headings.append((len(m.group(1)), m.group(2).strip(), pos, pos + len(line)))
            pos += len(line)

        sections: list[tuple[str, Span, Span]] = []
        first = headings[0][2] if headings else len(text)
        if text[:first].strip():
            sections.append(("", (0, first), (0, first)))
        stack: list[tuple[int, str]] = []
        for i, (level, title, line_start, body_start) in enumerate(headings):
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
            end = headings[i + 1][2] if i + 1 < len(headings) else len(text)
            breadcrumb = " > ".join(t for _, t in stack)
            sections.append((breadcrumb, (line_start, end), (body_start, end)))
        return sections

    def chunk(self, doc: Document) -> list[Chunk]:
        """Split one document by headings.

        Args:
            doc: The document to split.

        Returns:
            Chunks with ids `<doc>#<heading-slug>`, plus `-p2`, `-p3` for the parts
            of a long section. Non-Markdown documents get `<doc>#c<n>`.
        """
        if not doc.id.lower().endswith(_MARKDOWN_SUFFIXES):
            return self.fallback.chunk(doc)

        chunks: list[Chunk] = []
        used: set[str] = set()
        for breadcrumb, section, body in self._sections(doc.text):
            body_start, body_end = _trim(doc.text, *body)
            if body_end <= body_start:
                continue  # A heading with nothing under it, such as a title before a subheading.
            base = slugify(breadcrumb.rsplit(" > ", 1)[-1]) if breadcrumb else "intro"
            slug, n = base, 2
            while slug in used:
                slug, n = f"{base}-{n}", n + 1
            used.add(slug)

            prefix = f"{breadcrumb}\n\n" if breadcrumb else ""
            size = max(self.max_size - len(prefix), 1)
            parts = (
                [(body_start, body_end)]
                if body_end - body_start <= size
                else RecursiveChunker(size=size).spans(doc.text, body_start, body_end)
            )
            for p, (start, end) in enumerate(parts):
                # The first part's span includes the heading line, so it is what a
                # reader would see if they opened the document at that section.
                span_start = section[0] if p == 0 else start
                text = prefix + doc.text[start:end]
                chunks.append(
                    Chunk(
                        id=f"{doc.id}#{slug}" if p == 0 else f"{doc.id}#{slug}-p{p + 1}",
                        doc_id=doc.id,
                        doc_version=doc.version,
                        text=text,
                        start=span_start,
                        end=end,
                        context=text,
                        context_start=span_start,
                        context_end=end,
                        heading=breadcrumb,
                    )
                )
        return chunks


# A sentence ends at . ! or ? followed by whitespace. Decimals such as "1.2" and
# paths such as "openapi.json" have no space after the dot, so they are not split.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_TABLE_RULE = re.compile(r"^\s*\|?\s*:?-{3,}")


def sentence_spans(text: str) -> list[Span]:
    """Spans of sentences, list items and table rows. Headings and table rules are skipped.

    Args:
        text: The text to split.

    Returns:
        Non-empty spans in order.
    """
    spans: list[Span] = []
    pos = 0
    for line in text.splitlines(keepends=True):
        line_start, line_end = _trim(text, pos, pos + len(line))
        pos += len(line)
        content = text[line_start:line_end]
        if not content or content.startswith("#") or _TABLE_RULE.match(content):
            continue
        cursor = line_start
        for m in _SENTENCE_END.finditer(content):
            spans.append((cursor, line_start + m.start()))
            cursor = line_start + m.end()
        spans.append((cursor, line_end))
    return [(s, e) for s, e in spans if e > s]


class SentenceWindowChunker:
    """Index single sentences; give the generator `window` sentences either side.

    A one-sentence chunk matches a question sharply, because nothing else in the
    chunk dilutes it. One sentence is rarely enough to answer from, so the chunk's
    `context` widens to its neighbours.
    """

    name = "sentence_window"

    def __init__(self, window: int = 1) -> None:
        if window < 0:
            raise ValueError("window must not be negative")
        self.window = window

    def chunk(self, doc: Document) -> list[Chunk]:
        """Split one document into sentences with surrounding context.

        Args:
            doc: The document to split.

        Returns:
            Chunks with ids `<doc>#s<n>`.
        """
        spans = sentence_spans(doc.text)
        chunks: list[Chunk] = []
        for i, (start, end) in enumerate(spans):
            ctx_start = spans[max(i - self.window, 0)][0]
            ctx_end = spans[min(i + self.window, len(spans) - 1)][1]
            chunks.append(
                Chunk(
                    id=f"{doc.id}#s{i}",
                    doc_id=doc.id,
                    doc_version=doc.version,
                    text=doc.text[start:end],
                    start=start,
                    end=end,
                    context=doc.text[ctx_start:ctx_end],
                    context_start=ctx_start,
                    context_end=ctx_end,
                )
            )
        return chunks


CHUNKERS = ("fixed", "recursive", "markdown", "sentence_window")


def make_chunker(name: str, size: int | None = None) -> Chunker:
    """Build a chunker by name with its default settings.

    Args:
        name: One of `CHUNKERS`.
        size: Overrides the chunk size of `fixed`, `recursive` and `markdown`.
            For `fixed`, overlap stays at a fifth of the size.

    Returns:
        The chunker.

    Raises:
        ValueError: Unknown name.
    """
    if name == "fixed":
        return FixedSizeChunker() if size is None else FixedSizeChunker(size, size // 5)
    if name == "recursive":
        return RecursiveChunker() if size is None else RecursiveChunker(size)
    if name == "markdown":
        return MarkdownHeadingChunker() if size is None else MarkdownHeadingChunker(size)
    if name == "sentence_window":
        return SentenceWindowChunker()
    raise ValueError(f"unknown chunker {name!r}; choose from {', '.join(CHUNKERS)}")
