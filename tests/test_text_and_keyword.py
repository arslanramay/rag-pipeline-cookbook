import math

import pytest

from rag.keyword import BM25Index
from rag.text import stem, tokenize


def test_tokenize_lowercases_drops_stopwords_and_keeps_negation() -> None:
    # "an" is a stopword, so the code AN-4031 is matched on its number.
    assert tokenize("The tokens are NOT valid; error AN-4031.") == [
        "token",
        "not",
        "valid",
        "error",
        "4031",
    ]


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("plans", "plan"),
        ("policies", "policy"),
        ("invoices", "invoice"),
        ("status", "status"),
        ("access", "access"),
        ("gas", "gas"),
        ("refunded", "refunded"),
    ],
)
def test_stem_only_removes_plurals(word: str, expected: str) -> None:
    assert stem(word) == expected


def test_bm25_score_matches_hand_computation() -> None:
    texts = ["refund refund policy", "billing policy", "sync conflicts"]
    index = BM25Index(texts, k1=1.5, b=0.75)

    # "refund": df=1 of N=3, tf=2 in a 3-token document; average length 7/3.
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    norm = 1 - 0.75 + 0.75 * 3 / (7 / 3)
    expected = idf * 2 * 2.5 / (2 + 1.5 * norm)

    assert index.score("refund", 0) == pytest.approx(expected)
    assert index.score("refund", 1) == 0.0


def test_bm25_rare_terms_outrank_common_ones() -> None:
    texts = ["policy policy policy", "policy webhook", "policy"]
    index = BM25Index(texts)

    assert index.idf("webhook") > index.idf("policy")
    assert index.search("webhook policy", k=3)[0][0] == 1


def test_bm25_search_skips_non_matching_and_limits_k() -> None:
    index = BM25Index(["alpha", "beta", "alpha beta"])

    hits = index.search("alpha", k=1)

    assert len(hits) == 1 and hits[0][0] in {0, 2}
    assert index.search("gamma", k=5) == []


def test_bm25_unseen_term_gets_highest_idf_and_empty_index_is_safe() -> None:
    index = BM25Index(["alpha", "alpha beta"])
    assert index.idf("zeta") > index.idf("beta") > index.idf("alpha")

    empty = BM25Index([])
    assert empty.search("anything", 3) == []
