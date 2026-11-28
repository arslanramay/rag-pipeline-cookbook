"""BM25 keyword search, implemented in full so you can see every term of the formula.

BM25 scores a chunk higher when it contains the query's rare words, more than once,
and is not unusually long. It finds exact identifiers (`AN-4031`, `X-Acme-Signature`)
that embeddings often blur, which is why hybrid search pairs the two.

For a query term t and a chunk d:

    idf(t)     = ln(1 + (N - df(t) + 0.5) / (df(t) + 0.5))
    score(t,d) = idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len(d) / avg_len))

This is the Lucene form of IDF, which stays positive even for words in most chunks.
"""

import math
from collections import Counter
from collections.abc import Sequence

from rag.text import tokenize


class BM25Index:
    """An in-memory BM25 index over a list of texts.

    Args:
        texts: The documents to index; results refer to them by position.
        k1: How quickly repeated terms stop adding score. 1.2 to 2.0 is typical.
        b: How much long documents are penalised, from 0 (not at all) to 1 (fully).
    """

    def __init__(self, texts: Sequence[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._tfs = [Counter(tokenize(t)) for t in texts]
        self._lengths = [sum(tf.values()) for tf in self._tfs]
        self.n_docs = len(texts)
        self.avg_len = sum(self._lengths) / self.n_docs if self.n_docs else 0.0
        self._df: Counter[str] = Counter()
        for tf in self._tfs:
            self._df.update(tf.keys())

    def idf(self, term: str) -> float:
        """Inverse document frequency; unseen terms get the highest value.

        Args:
            term: A token as produced by `tokenize`.

        Returns:
            The IDF weight.
        """
        df = self._df.get(term, 0)
        return math.log(1 + (self.n_docs - df + 0.5) / (df + 0.5))

    def score(self, query: str, index: int) -> float:
        """BM25 score of one indexed text for a query.

        Args:
            query: The query text.
            index: Position of the text in the indexed list.

        Returns:
            The score; 0 when no query term occurs in the text.
        """
        tf = self._tfs[index]
        length_norm = 1 - self.b + self.b * self._lengths[index] / (self.avg_len or 1.0)
        total = 0.0
        for term in set(tokenize(query)):
            f = tf.get(term, 0)
            if f:
                total += self.idf(term) * f * (self.k1 + 1) / (f + self.k1 * length_norm)
        return total

    def search(self, query: str, k: int) -> list[tuple[int, float]]:
        """The `k` best-scoring texts that share at least one term with the query.

        Args:
            query: The query text.
            k: How many results to return at most.

        Returns:
            (position, score) pairs, best first. Ties keep index order.
        """
        scored = [(i, self.score(query, i)) for i in range(self.n_docs)]
        hits = [(i, s) for i, s in scored if s > 0]
        hits.sort(key=lambda pair: (-pair[1], pair[0]))
        return hits[:k]
