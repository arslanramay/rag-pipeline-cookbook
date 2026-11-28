"""Turn files into `Document`s.

Loaders only extract text. Cleaning, splitting and enrichment happen later, so a
loader bug and a chunking bug never look the same.
"""

import hashlib
from collections.abc import Callable
from pathlib import Path

from pypdf import PdfReader

from rag.types import Document


class UnsupportedFileError(ValueError):
    """Raised for a file type no loader handles."""


def _version(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _make(path: Path, root: Path, text: str) -> Document:
    return Document(
        id=path.relative_to(root).as_posix(),
        text=text,
        version=_version(text),
        source=path.relative_to(root).as_posix(),
    )


def _read_text(path: Path) -> str:
    # Normalise line endings so offsets mean the same thing on every platform.
    return path.read_text(encoding="utf-8").replace("\r\n", "\n")


def load_markdown(path: Path, root: Path) -> Document:
    """Load a Markdown file as-is; the heading-aware chunker needs the `#` markers.

    Args:
        path: The file to read.
        root: The corpus root; the document id is the path relative to it.

    Returns:
        The loaded document.
    """
    return _make(path, root, _read_text(path))


def load_text(path: Path, root: Path) -> Document:
    """Load a plain-text file.

    Args:
        path: The file to read.
        root: The corpus root; the document id is the path relative to it.

    Returns:
        The loaded document.
    """
    return _make(path, root, _read_text(path))


def load_pdf(path: Path, root: Path) -> Document:
    """Extract the text layer of a PDF, one blank line between pages.

    Scanned PDFs have no text layer and come back empty; they need OCR, which this
    project does not do.

    Args:
        path: The file to read.
        root: The corpus root; the document id is the path relative to it.

    Returns:
        The loaded document.
    """
    reader = PdfReader(path)
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    return _make(path, root, "\n\n".join(p for p in pages if p))


LOADERS: dict[str, Callable[[Path, Path], Document]] = {
    ".md": load_markdown,
    ".markdown": load_markdown,
    ".txt": load_text,
    ".pdf": load_pdf,
}


def load_file(path: Path, root: Path) -> Document:
    """Load one file with the loader for its suffix.

    Args:
        path: The file to read.
        root: The corpus root; the document id is the path relative to it.

    Returns:
        The loaded document.

    Raises:
        UnsupportedFileError: No loader handles the suffix.
    """
    loader = LOADERS.get(path.suffix.lower())
    if loader is None:
        raise UnsupportedFileError(f"no loader for {path.suffix!r} files: {path.name}")
    return loader(path, root)


def load_directory(root: Path) -> list[Document]:
    """Load every supported file under `root`, sorted by path so runs are repeatable.

    Files with other suffixes are skipped, not rejected: a corpus folder often holds
    images or notes that are not meant for retrieval. Empty documents are dropped.

    Args:
        root: The folder to walk.

    Returns:
        The loaded documents.
    """
    paths = sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in LOADERS)
    docs = [load_file(p, root) for p in paths]
    return [d for d in docs if d.text.strip()]
