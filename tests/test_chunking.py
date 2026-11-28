from itertools import pairwise

import pytest

from rag.chunking import (
    CHUNKERS,
    FixedSizeChunker,
    MarkdownHeadingChunker,
    RecursiveChunker,
    SentenceWindowChunker,
    chunk_documents,
    make_chunker,
    sentence_spans,
    slugify,
)
from rag.types import Document
from tests.conftest import make_doc

LOREM = " ".join(f"word{i}" for i in range(400))


def test_fixed_chunks_respect_size_and_point_back_to_source() -> None:
    doc = make_doc(LOREM, "lorem.txt")

    chunks = FixedSizeChunker(size=100, overlap=20).chunk(doc)

    assert len(chunks) > 1
    for c in chunks:
        assert len(c.text) <= 100
        assert doc.text[c.start : c.end] == c.text
        assert not c.text.startswith(" ") and not c.text.endswith(" ")


def test_fixed_chunks_overlap_and_never_split_words() -> None:
    doc = make_doc(LOREM, "lorem.txt")

    chunks = FixedSizeChunker(size=100, overlap=30).chunk(doc)

    for prev, nxt in pairwise(chunks):
        assert nxt.start < prev.end  # overlap
        assert prev.text.split()[-1] in doc.text.split()
        assert nxt.text.split()[0] in doc.text.split()


def test_fixed_chunker_long_word_is_cut_and_loop_terminates() -> None:
    doc = make_doc("x" * 250, "x.txt")

    chunks = FixedSizeChunker(size=100, overlap=10).chunk(doc)

    assert "".join(c.text for c in chunks).count("x") >= 250
    assert all(len(c.text) <= 100 for c in chunks)


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_fixed_chunker_rejects_bad_settings(size: int, overlap: int) -> None:
    with pytest.raises(ValueError):
        FixedSizeChunker(size, overlap)


def test_recursive_prefers_paragraph_breaks() -> None:
    para_a = "Alpha sentence one. Alpha sentence two."
    para_b = "Beta sentence one. Beta sentence two."
    doc = make_doc(f"{para_a}\n\n{para_b}", "p.txt")

    chunks = RecursiveChunker(size=len(para_a) + 5).chunk(doc)

    assert [c.text for c in chunks] == [para_a, para_b]


def test_recursive_packs_small_pieces_and_falls_back_to_hard_cuts() -> None:
    small = make_doc("a\n\nb\n\nc", "s.txt")
    assert [c.text for c in RecursiveChunker(size=50).chunk(small)] == ["a\n\nb\n\nc"]

    unbroken = make_doc("y" * 25, "y.txt")
    assert [len(c.text) for c in RecursiveChunker(size=10).chunk(unbroken)] == [10, 10, 5]


def test_recursive_rejects_non_positive_size() -> None:
    with pytest.raises(ValueError):
        RecursiveChunker(size=0)


MD = """# Guide

Intro paragraph.

## Refunds

Monthly plans can be refunded within 14 days.

```bash
# not a heading, inside a code fence
```

### Annual

Annual plans differ.

## Refunds

A second section with the same title.
"""


def test_markdown_chunks_follow_headings_with_breadcrumbs() -> None:
    chunks = MarkdownHeadingChunker().chunk(make_doc(MD, "guide.md"))

    assert [c.id for c in chunks] == [
        "guide.md#guide",
        "guide.md#refunds",
        "guide.md#annual",
        "guide.md#refunds-2",
    ]
    refunds = chunks[1]
    assert refunds.heading == "Guide > Refunds"
    assert refunds.text.startswith("Guide > Refunds\n\nMonthly plans")
    assert "# not a heading" in refunds.text  # the fenced line stayed in its section
    assert chunks[2].heading == "Guide > Refunds > Annual"
    assert MD[refunds.start :].startswith("## Refunds")


def test_markdown_splits_long_sections_and_keeps_breadcrumb_on_every_part() -> None:
    body = "\n\n".join(f"Paragraph {i} " + "text " * 30 for i in range(6))
    doc = make_doc(f"# Big\n\n{body}\n", "big.md")

    chunks = MarkdownHeadingChunker(max_size=300).chunk(doc)

    assert len(chunks) > 1
    assert chunks[0].id == "big.md#big" and chunks[1].id == "big.md#big-p2"
    assert all(c.text.startswith("Big\n\n") and len(c.text) <= 300 for c in chunks)


def test_markdown_keeps_text_before_first_heading_and_skips_empty_headings() -> None:
    doc = make_doc("Preface text.\n\n# Title\n\n## Only child\n\nBody.\n", "p.md")

    chunks = MarkdownHeadingChunker().chunk(doc)

    assert [c.id for c in chunks] == ["p.md#intro", "p.md#only-child"]


def test_markdown_chunker_falls_back_to_recursive_for_plain_text() -> None:
    doc = make_doc("# looks like a heading\n\nbut this is a .txt file", "notes.txt")

    chunks = MarkdownHeadingChunker().chunk(doc)

    assert [c.id for c in chunks] == ["notes.txt#c0"]


def test_markdown_chunker_rejects_non_positive_size() -> None:
    with pytest.raises(ValueError):
        MarkdownHeadingChunker(max_size=0)


def test_sentence_spans_skip_headings_and_table_rules_but_not_decimals() -> None:
    text = "# Head\n\nTLS 1.2 is used. Keys rotate yearly!\n\n|a|b|\n|---|---|\n|1|2|\n"

    sentences = [text[s:e] for s, e in sentence_spans(text)]

    assert sentences == ["TLS 1.2 is used.", "Keys rotate yearly!", "|a|b|", "|1|2|"]


def test_sentence_window_indexes_one_sentence_with_neighbours_as_context() -> None:
    doc = make_doc("One. Two. Three. Four.", "w.txt")

    chunks = SentenceWindowChunker(window=1).chunk(doc)

    assert [c.text for c in chunks] == ["One.", "Two.", "Three.", "Four."]
    assert chunks[0].context == "One. Two."
    assert chunks[1].context == "One. Two. Three."
    assert chunks[3].context == "Three. Four."
    assert doc.text[chunks[1].context_start : chunks[1].context_end] == chunks[1].context


def test_sentence_window_rejects_negative_window() -> None:
    with pytest.raises(ValueError):
        SentenceWindowChunker(window=-1)


def test_chunk_documents_rejects_duplicate_ids() -> None:
    same = Document(id="a.txt", text="text", version="v", source="a.txt")

    with pytest.raises(ValueError, match="duplicate"):
        chunk_documents(RecursiveChunker(), [same, same])


@pytest.mark.parametrize("name", CHUNKERS)
def test_every_chunker_covers_the_corpus_with_unique_ids(
    name: str, corpus_docs: list[Document]
) -> None:
    chunks = chunk_documents(make_chunker(name), corpus_docs)

    assert len({c.id for c in chunks}) == len(chunks)
    assert {c.doc_id for c in chunks} == {d.id for d in corpus_docs}


def test_make_chunker_applies_size_and_rejects_unknown_names() -> None:
    fixed = make_chunker("fixed", 300)
    assert isinstance(fixed, FixedSizeChunker) and (fixed.size, fixed.overlap) == (300, 60)
    assert isinstance(make_chunker("recursive", 300), RecursiveChunker)
    assert isinstance(make_chunker("markdown", 300), MarkdownHeadingChunker)
    with pytest.raises(ValueError, match="unknown chunker"):
        make_chunker("semantic")


def test_slugify_handles_symbols_and_empty_titles() -> None:
    assert slugify("Changing seats & plans!") == "changing-seats-plans"
    assert slugify("???") == "section"
