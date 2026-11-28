"""Prompt files, versioned with the code that uses them."""

import hashlib
from functools import cache
from pathlib import Path

_DIR = Path(__file__).parent


@cache
def load_prompt(name: str) -> str:
    """Read `rag/prompts/<name>.md`.

    Args:
        name: File name without the suffix.

    Returns:
        The prompt text.
    """
    return (_DIR / f"{name}.md").read_text(encoding="utf-8").strip()


def prompt_version(name: str) -> str:
    """A short content hash, logged with each answer so results can be tied to a prompt.

    Args:
        name: File name without the suffix.

    Returns:
        The first 12 hex characters of the SHA-256 of the prompt.
    """
    return hashlib.sha256(load_prompt(name).encode("utf-8")).hexdigest()[:12]
