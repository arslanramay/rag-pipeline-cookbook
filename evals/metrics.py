"""Ranking metrics for retrieval.

Every metric takes the retrieved chunk ids (best first) and the *relevance groups*
for one question. A group is the set of chunk ids that would each satisfy one piece
of required evidence. Most questions need one piece of evidence; a question that
needs two facts from two places has two groups.

Groups, rather than a flat list of relevant ids, keep the metrics fair across
chunkers. With overlapping fixed-size chunks the same sentence can sit in two
chunks; retrieving either one should count once, not as half the evidence.

| Metric | Question it answers |
|---|---|
| hit rate@k | Did anything useful make the top k? |
| recall@k | What share of the needed evidence made the top k? |
| MRR | How high was the first useful chunk? (1 = first, 0.5 = second, ...) |
| nDCG@k | Recall that rewards useful chunks for ranking higher |
"""

import math
from collections.abc import Sequence, Set

Groups = Sequence[Set[str]]


def recall_at_k(ranked: Sequence[str], groups: Groups, k: int) -> float:
    """Share of evidence groups with at least one chunk in the top `k`.

    Args:
        ranked: Retrieved ids, best first.
        groups: Relevance groups for the question.
        k: Cut-off.

    Returns:
        A value from 0 to 1; 0 when there are no groups.
    """
    if not groups:
        return 0.0
    top = set(ranked[:k])
    return sum(1 for g in groups if g & top) / len(groups)


def hit_rate_at_k(ranked: Sequence[str], groups: Groups, k: int) -> float:
    """1 if any evidence group has a chunk in the top `k`, else 0.

    Args:
        ranked: Retrieved ids, best first.
        groups: Relevance groups for the question.
        k: Cut-off.

    Returns:
        1.0 or 0.0.
    """
    top = set(ranked[:k])
    return 1.0 if any(g & top for g in groups) else 0.0


def reciprocal_rank(ranked: Sequence[str], groups: Groups) -> float:
    """1 / rank of the first chunk that satisfies any group; 0 if none does.

    Averaged over questions this is MRR. It only looks as far as `ranked` goes, so
    MRR over a top-10 list is MRR@10.

    Args:
        ranked: Retrieved ids, best first.
        groups: Relevance groups for the question.

    Returns:
        A value from 0 to 1.
    """
    relevant = set().union(*groups) if groups else set()
    for rank, chunk_id in enumerate(ranked, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], groups: Groups, k: int) -> float:
    """Normalised discounted cumulative gain with binary relevance.

    A chunk earns a gain of 1 when it satisfies a group no earlier chunk satisfied,
    discounted by `log2(rank + 1)`. The ideal ranking puts one new group at each of
    the first ranks.

    Args:
        ranked: Retrieved ids, best first.
        groups: Relevance groups for the question.
        k: Cut-off.

    Returns:
        A value from 0 to 1; 0 when there are no groups.
    """
    if not groups:
        return 0.0
    satisfied: set[int] = set()
    dcg = 0.0
    for rank, chunk_id in enumerate(ranked[:k], start=1):
        new = {i for i, g in enumerate(groups) if i not in satisfied and chunk_id in g}
        if new:
            satisfied |= new
            dcg += 1.0 / math.log2(rank + 1)
    ideal = sum(1.0 / math.log2(r + 1) for r in range(1, min(len(groups), k) + 1))
    return dcg / ideal


def summarize(
    ranked_lists: Sequence[Sequence[str]], group_lists: Sequence[Groups]
) -> dict[str, float]:
    """Mean of every metric over a set of questions.

    Args:
        ranked_lists: Retrieved ids per question.
        group_lists: Relevance groups per question, same order.

    Returns:
        Metric name to mean value, rounded to 4 places.
    """
    n = len(ranked_lists)
    if n == 0:
        return {}
    pairs = list(zip(ranked_lists, group_lists, strict=True))
    values = {
        "recall_at_1": sum(recall_at_k(r, g, 1) for r, g in pairs),
        "recall_at_3": sum(recall_at_k(r, g, 3) for r, g in pairs),
        "recall_at_5": sum(recall_at_k(r, g, 5) for r, g in pairs),
        "hit_rate_at_5": sum(hit_rate_at_k(r, g, 5) for r, g in pairs),
        "mrr": sum(reciprocal_rank(r, g) for r, g in pairs),
        "ndcg_at_5": sum(ndcg_at_k(r, g, 5) for r, g in pairs),
    }
    return {name: round(total / n, 4) for name, total in values.items()}
