"""Tokenising shared by BM25, the hashing embedder and the no-answer guard.

One tokeniser for every lexical component keeps their behaviour comparable: when BM25
and the hashing embedder disagree, it is because of how they weight terms, not because
they split text differently.
"""

import re

_TOKEN = re.compile(r"[a-z0-9]+")

# A short list on purpose. Long stopword lists remove words like "not" and "no",
# which matter a great deal in questions about policies. (Kept as a string because a
# sixty-item list literal is harder to scan, hence the noqa.)
STOPWORDS = frozenset(
    """
    a an and are as at be by can could do does for from had has have how i if in into
    is it its me my of on or our so than that the their them then there these they this
    to was we were what when where which who why will with would you your
    """.split()  # noqa: SIM905
)


def stem(token: str) -> str:
    """Reduce English plurals to their singular form (Harman's S-stemmer, 1991).

    Without it, "plan" never matches "plans". It only touches plurals, so it rarely
    merges words with different meanings, unlike aggressive stemmers such as Porter.

    Args:
        token: A lowercase token.

    Returns:
        The stemmed token.
    """
    if len(token) <= 3:
        return token
    if token.endswith("ies") and not token.endswith(("eies", "aies")):
        return token[:-3] + "y"
    if token.endswith("es") and not token.endswith(("aes", "ees", "oes")):
        return token[:-1]
    if token.endswith("s") and not token.endswith(("us", "ss")):
        return token[:-1]
    return token


def tokenize(text: str) -> list[str]:
    """Lowercase, stemmed word and number tokens with stopwords removed.

    Args:
        text: Any text.

    Returns:
        Tokens in their original order, duplicates kept.
    """
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]
