"""Show how each chunker splits the same document.

    python -m scripts.show_chunks                         # corpus/billing.md
    python -m scripts.show_chunks corpus/api.md --chunker markdown --full

Each chunk is printed with its id, its length and its text (shortened unless you pass
`--full`). Reading the output side by side is the quickest way to see why one
chunker retrieves better than another on your documents.
"""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from rag.chunking import CHUNKERS, make_chunker
from rag.loaders import load_file

DEFAULT_DOC = Path("corpus/billing.md")


def _shorten(text: str, width: int) -> str:
    flat = " ".join(text.split())
    if len(flat) <= width:
        return flat
    half = (width - 5) // 2
    return f"{flat[:half]} ... {flat[-half:]}"


def render(path: Path, chunkers: Sequence[str], full: bool = False, width: int = 100) -> str:
    """Describe how each chunker splits one file.

    Args:
        path: The file to split.
        chunkers: Names from `rag.chunking.CHUNKERS`.
        full: Print whole chunks instead of shortened ones.
        width: Characters per shortened chunk.

    Returns:
        The report text.
    """
    doc = load_file(path, path.parent)
    out = [f"{doc.id}: {len(doc.text)} characters\n"]
    for name in chunkers:
        chunks = make_chunker(name).chunk(doc)
        sizes = [len(c.text) for c in chunks]
        out.append(
            f"== {name}: {len(chunks)} chunks, {min(sizes)}-{max(sizes)} characters "
            f"(mean {sum(sizes) // len(sizes)})"
        )
        for c in chunks:
            body = c.text if full else _shorten(c.text, width)
            out.append(f"  [{c.id}] {len(c.text)} chars")
            out.append(f"    {body}")
            if c.context != c.text:
                ctx = c.context if full else _shorten(c.context, width)
                out.append(f"    context ({len(c.context)} chars): {ctx}")
        out.append("")
    return "\n".join(out)


def main(argv: Sequence[str] | None = None) -> int:
    """Print the report.

    Args:
        argv: Command-line arguments; defaults to `sys.argv[1:]`.

    Returns:
        0.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("path", type=Path, nargs="?", default=DEFAULT_DOC)
    parser.add_argument("--chunker", choices=CHUNKERS, action="append")
    parser.add_argument("--full", action="store_true", help="print whole chunks")
    args = parser.parse_args(argv)
    sys.stdout.write(render(args.path, args.chunker or CHUNKERS, args.full))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
