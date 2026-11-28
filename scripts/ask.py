"""Ask the configured pipeline one question from the command line.

    python -m scripts.ask "Can I pay with PayPal?"

Prints the answer, its citations and every chunk the generator was shown, with the
retrieval score, so you can see why it answered the way it did.
"""

import argparse
import sys
from collections.abc import Sequence

from rag.config import Settings
from rag.factory import build_pipeline


def main(argv: Sequence[str] | None = None) -> int:
    """Answer one question.

    Args:
        argv: Command-line arguments; defaults to `sys.argv[1:]`.

    Returns:
        0. A refusal is a valid outcome, not an error.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("question")
    parser.add_argument("--top-k", type=int, default=None)
    args = parser.parse_args(argv)

    answer = build_pipeline(Settings()).ask(args.question, args.top_k)
    out = sys.stdout
    out.write(f"{answer.text}\n")
    if not answer.answered:
        out.write(f"(refused: {answer.reason})\n")
    for c in answer.citations:
        out.write(f"  [{c.number}] {c.chunk_id}\n")
    out.write("\nRetrieved:\n")
    for rank, hit in enumerate(answer.sources, start=1):
        out.write(f"  {rank}. {hit.chunk.id}  score={hit.score:.4f}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
