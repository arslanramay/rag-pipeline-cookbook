import json
from pathlib import Path

import pytest

from evals import compare, run
from evals.dataset import (
    Evidence,
    GoldenItem,
    covers,
    evidence_span,
    load_golden,
    relevance_groups,
)
from evals.metrics import hit_rate_at_k, ndcg_at_k, recall_at_k, reciprocal_rank, summarize
from rag.chunking import chunk_documents, make_chunker
from rag.types import Chunk, Document
from tests.conftest import make_doc

# --- metrics ---------------------------------------------------------------------------

RANKED = ["x", "a", "y", "b"]
TWO_GROUPS = [{"a"}, {"b", "b2"}]


def test_recall_counts_groups_not_ids() -> None:
    assert recall_at_k(RANKED, TWO_GROUPS, 2) == 0.5
    assert recall_at_k(RANKED, TWO_GROUPS, 4) == 1.0
    # Two chunks satisfying the same evidence still count once.
    assert recall_at_k(["b", "b2"], TWO_GROUPS, 2) == 0.5
    assert recall_at_k(RANKED, [], 4) == 0.0


def test_hit_rate_and_reciprocal_rank() -> None:
    assert hit_rate_at_k(RANKED, TWO_GROUPS, 1) == 0.0
    assert hit_rate_at_k(RANKED, TWO_GROUPS, 2) == 1.0
    assert reciprocal_rank(RANKED, TWO_GROUPS) == 0.5
    assert reciprocal_rank(["x"], TWO_GROUPS) == 0.0
    assert reciprocal_rank(["x"], []) == 0.0


def test_ndcg_matches_hand_computation() -> None:
    import math

    dcg = 1 / math.log2(3) + 1 / math.log2(5)  # hits at ranks 2 and 4
    ideal = 1 / math.log2(2) + 1 / math.log2(3)

    assert ndcg_at_k(RANKED, TWO_GROUPS, 5) == pytest.approx(dcg / ideal)
    assert ndcg_at_k(["a", "b"], TWO_GROUPS, 5) == pytest.approx(1.0)
    assert ndcg_at_k(["b", "b2", "a"], TWO_GROUPS, 5) == pytest.approx(
        (1 + 1 / math.log2(4)) / ideal
    )  # b2 earns nothing: its group was already satisfied
    assert ndcg_at_k(RANKED, [], 5) == 0.0


def test_summarize_averages_over_questions() -> None:
    result = summarize([["a"], ["x"]], [[{"a"}], [{"b"}]])

    assert result["recall_at_1"] == 0.5 and result["mrr"] == 0.5
    assert summarize([], []) == {}


# --- dataset ---------------------------------------------------------------------------


def test_golden_set_is_well_formed() -> None:
    items = load_golden()

    assert len(items) >= 25
    assert len({i.id for i in items}) == len(items)
    assert sum(1 for i in items if not i.answerable) >= 3


def test_every_quote_occurs_exactly_once(corpus_docs: list[Document]) -> None:
    docs = {d.id: d for d in corpus_docs}
    for item in load_golden():
        for ev in item.evidence:
            evidence_span(docs[ev.doc], ev.quote)  # raises if missing or repeated


def test_expected_chunk_ids_agree_with_quotes(corpus_docs: list[Document]) -> None:
    """The hand-written ids and the quote-derived groups must never drift apart."""
    docs = {d.id: d for d in corpus_docs}
    chunks = chunk_documents(make_chunker(run.LABELLED_CHUNKER), corpus_docs)
    for item in load_golden():
        groups = relevance_groups(item, chunks, docs)
        assert [sorted(g) for g in groups] == [[cid] for cid in item.expected_chunk_ids], item.id


def test_evidence_span_rejects_missing_and_repeated_quotes() -> None:
    doc = make_doc("same same", "d.md")
    with pytest.raises(ValueError, match="not found"):
        evidence_span(doc, "other")
    with pytest.raises(ValueError, match="more than once"):
        evidence_span(doc, "same")


def test_covers_needs_at_least_half_the_quote() -> None:
    chunk = Chunk(
        id="c",
        doc_id="d",
        doc_version="v",
        text="",
        start=0,
        end=10,
        context="",
        context_start=0,
        context_end=10,
    )

    assert covers(chunk, (5, 15))
    assert not covers(chunk, (6, 16))


def test_load_golden_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "g.jsonl"
    path.write_text('{"id": "a", "question": "q", "evidence": []}\n\n', encoding="utf-8")

    assert load_golden(path) == [GoldenItem("a", "q", (), ())]
    assert GoldenItem("b", "q", (Evidence("d", "x"),), ()).answerable


# --- gate and comparison -----------------------------------------------------------------


def test_quality_gate_passes_on_default_pipeline(
    clean_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out_file = clean_env / "eval.json"

    code = run.main(["--json", str(out_file)])

    printed = capsys.readouterr().out
    assert code == 0, printed
    assert "Quality gate passed." in printed
    result = json.loads(out_file.read_text(encoding="utf-8"))
    assert result["config"]["relevance"] == "expected_chunk_ids"
    assert result["questions"] == {"answerable": 27, "unanswerable": 3}


def test_quality_gate_fails_below_threshold(
    clean_env: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    strict = clean_env / "strict.toml"
    strict.write_text("[retrieval]\nrecall_at_5 = 1.01\nmissing_metric = 0.1\n", encoding="utf-8")

    code = run.main(["--thresholds", str(strict)])

    printed = capsys.readouterr().out
    assert code == 1
    assert "QUALITY GATE FAILED" in printed
    assert "retrieval.recall_at_5" in printed
    assert "retrieval.missing_metric: not measured" in printed


def test_quality_gate_uses_quote_spans_for_other_chunkers(
    clean_env: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("RAG_CHUNKER", "fixed")
    lenient = clean_env / "lenient.toml"
    lenient.write_text("[retrieval]\nrecall_at_5 = 0.5\n", encoding="utf-8")

    assert run.main(["--thresholds", str(lenient)]) == 0
    assert '"relevance": "evidence spans"' in capsys.readouterr().out


def test_compare_writes_tables_for_every_combination(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert compare.main(["--write", str(tmp_path)]) == 0

    markdown = (tmp_path / "comparison.md").read_text(encoding="utf-8")
    data = json.loads((tmp_path / "comparison.json").read_text(encoding="utf-8"))
    assert len(data["grid"]) == 12
    assert len(data["sizes"]) == len(compare.SIZES) * len(compare.SIZED_CHUNKERS)
    assert [r["min_support"] for r in data["support"]] == list(compare.SUPPORT_LEVELS)
    assert "| `markdown` | hybrid |" in markdown
    assert data["meta"]["python"] in markdown
    assert markdown in capsys.readouterr().out
