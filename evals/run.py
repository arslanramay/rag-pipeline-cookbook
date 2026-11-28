"""Evaluate the configured pipeline on the golden set and fail below the thresholds.

    python -m evals.run                      # what `make eval` runs
    python -m evals.run --json out.json      # also write the numbers to a file

Retrieval is scored on answerable questions. Answers are scored on all of them:

| Metric | Meaning |
|---|---|
| answer_rate | Answerable questions that got an answer rather than a refusal |
| citation_accuracy | Answered questions whose citations include a relevant chunk |
| no_answer_accuracy | Unanswerable questions that were correctly refused |

With the default fake generator the answer metrics test the plumbing (the support
check, citation parsing, the refusal path), not the quality of a language model.
"""

import argparse
import json
import sys
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from evals.dataset import GoldenItem, load_golden, relevance_groups
from evals.metrics import summarize
from rag.config import Settings
from rag.factory import build_pipeline
from rag.loaders import load_directory
from rag.pipeline import RagPipeline

THRESHOLDS_PATH = Path(__file__).parent / "thresholds.toml"
RETRIEVE_K = 10
# The golden set's expected_chunk_ids were written for this chunker.
LABELLED_CHUNKER = "markdown"


def evaluate(
    pipeline: RagPipeline, items: Sequence[GoldenItem], corpus_dir: Path, use_labels: bool
) -> dict[str, Any]:
    """Score retrieval and answers for an indexed pipeline.

    Args:
        pipeline: An indexed pipeline.
        items: Golden questions.
        corpus_dir: The corpus the pipeline indexed, to locate evidence quotes.
        use_labels: Score against `expected_chunk_ids` instead of quote spans.

    Returns:
        `retrieval`, `answers` and per-question `failures`.
    """
    docs = {d.id: d for d in load_directory(corpus_dir)}
    ranked_lists: list[list[str]] = []
    group_lists: list[list[set[str]]] = []
    answered = cited_ok = refused_ok = 0
    failures: list[dict[str, Any]] = []
    answerable = [i for i in items if i.answerable]
    unanswerable = [i for i in items if not i.answerable]

    for item in answerable:
        groups = (
            [{cid} for cid in item.expected_chunk_ids]
            if use_labels
            else relevance_groups(item, pipeline.chunks, docs)
        )
        ranked = [h.chunk.id for h in pipeline.retrieve(item.question, RETRIEVE_K)]
        ranked_lists.append(ranked)
        group_lists.append(groups)
        relevant = set().union(*groups)
        answer = pipeline.ask(item.question)
        if answer.answered:
            answered += 1
            if any(c.chunk_id in relevant for c in answer.citations):
                cited_ok += 1
            else:
                failures.append({"id": item.id, "problem": "cited no relevant chunk"})
        else:
            failures.append({"id": item.id, "problem": f"refused ({answer.reason})"})
        if not relevant & set(ranked[:5]):
            failures.append({"id": item.id, "problem": "no relevant chunk in top 5"})

    for item in unanswerable:
        answer = pipeline.ask(item.question)
        if answer.answered:
            failures.append({"id": item.id, "problem": "answered an unanswerable question"})
        else:
            refused_ok += 1

    return {
        "retrieval": summarize(ranked_lists, group_lists),
        "answers": {
            "answer_rate": round(answered / len(answerable), 4) if answerable else 0.0,
            "citation_accuracy": round(cited_ok / answered, 4) if answered else 0.0,
            "no_answer_accuracy": round(refused_ok / len(unanswerable), 4) if unanswerable else 1.0,
        },
        "failures": failures,
        "questions": {"answerable": len(answerable), "unanswerable": len(unanswerable)},
    }


def check_thresholds(result: dict[str, Any], thresholds: dict[str, dict[str, float]]) -> list[str]:
    """List every metric below its threshold.

    Args:
        result: Output of `evaluate`.
        thresholds: Section (`retrieval`, `answers`) to metric to minimum.

    Returns:
        Human-readable failures; empty when the gate passes.
    """
    problems = []
    for section, minimums in thresholds.items():
        for metric, minimum in minimums.items():
            value = result[section].get(metric)
            if value is None:
                problems.append(f"{section}.{metric}: not measured")
            elif value < minimum:
                problems.append(f"{section}.{metric} = {value:.4f}, below {minimum:.4f}")
    return problems


def main(argv: Sequence[str] | None = None) -> int:
    """Run the gate.

    Args:
        argv: Command-line arguments; defaults to `sys.argv[1:]`.

    Returns:
        0 when every metric meets its threshold, 1 otherwise.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--thresholds", type=Path, default=THRESHOLDS_PATH)
    parser.add_argument("--json", type=Path, help="also write the result here")
    args = parser.parse_args(argv)

    settings = Settings()
    pipeline = build_pipeline(settings)
    use_labels = settings.chunker == LABELLED_CHUNKER
    result = evaluate(pipeline, load_golden(), Path(settings.corpus_dir), use_labels)
    result["config"] = {
        "chunker": settings.chunker,
        "retriever": settings.retriever,
        "top_k": settings.top_k,
        "embedder": pipeline.embedder.id,
        "generator": pipeline.generator.id,
        "relevance": "expected_chunk_ids" if use_labels else "evidence spans",
    }

    out = sys.stdout
    out.write(f"Pipeline: {json.dumps(result['config'])}\n")
    out.write(f"Questions: {json.dumps(result['questions'])}\n\n")
    for section in ("retrieval", "answers"):
        for metric, value in result[section].items():
            out.write(f"  {section}.{metric:<20} {value:.4f}\n")
    if result["failures"]:
        out.write("\nPer-question problems:\n")
        for f in result["failures"]:
            out.write(f"  {f['id']}: {f['problem']}\n")

    thresholds = tomllib.loads(args.thresholds.read_text(encoding="utf-8"))
    problems = check_thresholds(result, thresholds)
    if args.json:
        args.json.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    if problems:
        out.write("\nQUALITY GATE FAILED\n")
        for p in problems:
            out.write(f"  {p}\n")
        return 1
    out.write("\nQuality gate passed.\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
