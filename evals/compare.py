"""Run every chunker with every retriever over the golden set and print the results.

    python -m evals.compare                  # print tables
    python -m evals.compare --write results  # also write comparison.md and .json

Relevance comes from the evidence quotes, not chunk ids, so every chunker is judged
against the same evidence. All runs use the offline hashing embedder, so "dense"
here means lexical vectors, not a semantic model.

A second table varies the chunk size for the two chunkers that take one. A third
varies the no-answer threshold (`min_support`) of the default pipeline and shows
how often it answers, cites correctly and refuses unanswerable questions.
"""

import argparse
import json
import platform
import sys
from collections.abc import Sequence
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from evals.dataset import GoldenItem, load_golden, relevance_groups
from evals.metrics import summarize
from evals.run import evaluate
from rag.chunking import CHUNKERS, Chunker, make_chunker
from rag.embeddings import HashingEmbedder
from rag.generation import FakeGenerator
from rag.loaders import load_directory
from rag.pipeline import RETRIEVER_MODES, RagPipeline, RetrieverMode
from rag.stores.memory import InMemoryVectorStore
from rag.types import Document

CORPUS = Path(__file__).resolve().parent.parent / "corpus"
SIZES = (200, 400, 800, 1600)
SIZED_CHUNKERS = ("fixed", "markdown")
TOP_K = 5
SUPPORT_LEVELS = (0.0, 0.3, 0.4, 0.5, 0.6, 0.7)


def run_one(
    chunker: Chunker, mode: RetrieverMode, docs: Sequence[Document], items: Sequence[GoldenItem]
) -> dict[str, Any]:
    """Index the corpus with one configuration and score retrieval.

    Args:
        chunker: How to split documents.
        mode: Retriever to use.
        docs: The corpus.
        items: Golden questions; unanswerable ones are skipped.

    Returns:
        Metrics plus chunk count, mean chunk length and mean context characters the
        generator would read for the top 5.
    """
    embedder = HashingEmbedder()
    pipeline = RagPipeline(
        chunker=chunker,
        embedder=embedder,
        store=InMemoryVectorStore(embedder.id),
        generator=FakeGenerator(),
        retriever=mode,
    )
    pipeline.index(docs)
    by_id = {d.id: d for d in docs}
    ranked_lists, group_lists, context_chars = [], [], []
    for item in (i for i in items if i.answerable):
        hits = pipeline.retrieve(item.question, 10)
        ranked_lists.append([h.chunk.id for h in hits])
        group_lists.append(relevance_groups(item, pipeline.chunks, by_id))
        context_chars.append(sum(len(h.chunk.context) for h in hits[:TOP_K]))
    return {
        **summarize(ranked_lists, group_lists),
        "chunks": len(pipeline.chunks),
        "mean_chunk_chars": round(sum(len(c.text) for c in pipeline.chunks) / len(pipeline.chunks)),
        "mean_context_chars_at_5": round(sum(context_chars) / len(context_chars)),
    }


def compare(
    docs: Sequence[Document], items: Sequence[GoldenItem]
) -> dict[str, list[dict[str, Any]]]:
    """Run both grids.

    Args:
        docs: The corpus.
        items: Golden questions.

    Returns:
        `grid` (chunker x retriever) and `sizes` (chunk size sweep with hybrid).
    """
    grid = [
        {"chunker": name, "retriever": mode, **run_one(make_chunker(name), mode, docs, items)}
        for name in CHUNKERS
        for mode in RETRIEVER_MODES
    ]
    sizes = [
        {"chunker": name, "size": size, **run_one(make_chunker(name, size), "hybrid", docs, items)}
        for name in SIZED_CHUNKERS
        for size in SIZES
    ]
    return {"grid": grid, "sizes": sizes, "support": support_sweep(docs, items)}


def support_sweep(docs: Sequence[Document], items: Sequence[GoldenItem]) -> list[dict[str, Any]]:
    """Answer metrics of the default pipeline at several no-answer thresholds.

    Args:
        docs: The corpus.
        items: Golden questions, answerable and not.

    Returns:
        One row per threshold.
    """
    embedder = HashingEmbedder()
    pipeline = RagPipeline(
        chunker=make_chunker("markdown"),
        embedder=embedder,
        store=InMemoryVectorStore(embedder.id),
        generator=FakeGenerator(),
    )
    pipeline.index(docs)
    rows = []
    for level in SUPPORT_LEVELS:
        pipeline.min_support = level
        rows.append({"min_support": level, **evaluate(pipeline, items, CORPUS, False)["answers"]})
    return rows


def _row(cells: Sequence[object]) -> str:
    return "| " + " | ".join(str(c) for c in cells) + " |"


def to_markdown(result: dict[str, Any]) -> str:
    """Render the result as Markdown tables with a header describing the run.

    Args:
        result: Output of `compare` plus a `meta` key.

    Returns:
        Markdown text.
    """
    meta = result["meta"]
    lines = [
        "# Retrieval comparison",
        "",
        f"Measured on {meta['date']} with Python {meta['python']}, numpy {meta['numpy']}, "
        f"on {meta['platform']}. Generated by `make compare`; do not edit by hand.",
        "",
        f"- Corpus: {meta['documents']} documents in `corpus/`, {meta['corpus_chars']} characters.",
        f"- Golden set: {meta['answerable']} answerable questions in `evals/golden.jsonl`.",
        f"- Embedder: `{meta['embedder']}` (lexical hashing, not a semantic model).",
        "- Relevance: a chunk counts if its context covers at least half of an evidence quote.",
        "- MRR is over the top 10. Context chars is what the generator would read at k = 5.",
        "",
        "A corpus this small shows how the techniques behave relative to each other. "
        "It does not predict the numbers you will get on your own documents.",
        "",
        "## Chunker x retriever",
        "",
        _row(
            [
                "Chunker",
                "Retriever",
                "Chunks",
                "Recall@1",
                "Recall@3",
                "Recall@5",
                "MRR",
                "nDCG@5",
                "Context chars @5",
            ]
        ),
        _row(["---"] * 2 + ["---:"] * 7),
    ]
    for r in result["grid"]:
        lines.append(
            _row(
                [
                    f"`{r['chunker']}`",
                    r["retriever"],
                    r["chunks"],
                    f"{r['recall_at_1']:.3f}",
                    f"{r['recall_at_3']:.3f}",
                    f"{r['recall_at_5']:.3f}",
                    f"{r['mrr']:.3f}",
                    f"{r['ndcg_at_5']:.3f}",
                    r["mean_context_chars_at_5"],
                ]
            )
        )
    lines += [
        "",
        "## Chunk size (hybrid retriever)",
        "",
        "For `fixed` the overlap is a fifth of the size. For `markdown` the size is the "
        "most a section may hold before it is split.",
        "",
        _row(
            [
                "Chunker",
                "Size",
                "Chunks",
                "Mean chunk chars",
                "Recall@1",
                "Recall@5",
                "MRR",
                "Context chars @5",
            ]
        ),
        _row(["---"] + ["---:"] * 7),
    ]
    for r in result["sizes"]:
        lines.append(
            _row(
                [
                    f"`{r['chunker']}`",
                    r["size"],
                    r["chunks"],
                    r["mean_chunk_chars"],
                    f"{r['recall_at_1']:.3f}",
                    f"{r['recall_at_5']:.3f}",
                    f"{r['mrr']:.3f}",
                    r["mean_context_chars_at_5"],
                ]
            )
        )
    lines += [
        "",
        "## No-answer threshold (`markdown` + hybrid, fake generator)",
        "",
        "`min_support` is the share of the question's IDF-weighted terms that must appear "
        "in the retrieved chunks before the generator is called. The fake generator only "
        "extracts sentences, so these rows test the refusal logic, not a language model.",
        "",
        _row(["min_support", "Answer rate", "Citation accuracy", "No-answer accuracy"]),
        _row(["---:"] * 4),
    ]
    for r in result["support"]:
        lines.append(
            _row(
                [
                    f"{r['min_support']:.1f}",
                    f"{r['answer_rate']:.3f}",
                    f"{r['citation_accuracy']:.3f}",
                    f"{r['no_answer_accuracy']:.3f}",
                ]
            )
        )
    return "\n".join(lines) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    """Run the comparison.

    Args:
        argv: Command-line arguments; defaults to `sys.argv[1:]`.

    Returns:
        0.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--write", type=Path, help="folder for comparison.md and comparison.json")
    args = parser.parse_args(argv)

    docs = load_directory(CORPUS)
    items = load_golden()
    result: dict[str, Any] = compare(docs, items)
    result["meta"] = {
        "date": datetime.now(UTC).date().isoformat(),
        "python": platform.python_version(),
        "numpy": version("numpy"),
        "rag_pipeline_cookbook": version("rag-pipeline-cookbook"),
        "platform": f"{platform.system()} {platform.machine()}",
        "documents": len(docs),
        "corpus_chars": sum(len(d.text) for d in docs),
        "answerable": sum(1 for i in items if i.answerable),
        "embedder": HashingEmbedder().id,
    }
    markdown = to_markdown(result)
    sys.stdout.write(markdown)
    if args.write:
        args.write.mkdir(parents=True, exist_ok=True)
        (args.write / "comparison.md").write_text(markdown, encoding="utf-8")
        (args.write / "comparison.json").write_text(
            json.dumps(result, indent=2) + "\n", encoding="utf-8"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
