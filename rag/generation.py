"""Turn retrieved chunks into an answer with numbered citations, or refuse.

The generator sees the chunks as numbered sources and must cite them as `[n]`. The
reply is then checked here, in code, not trusted:

- `NO_ANSWER` from the model becomes a refusal (`model_declined`).
- Citation numbers that point at no source are removed.
- An answer left with no valid citation becomes a refusal (`uncited`). An answer you
  cannot trace to a source is the one you most need to catch.
"""

import re
from collections.abc import Sequence
from typing import Protocol

import httpx

from rag.chunking import sentence_spans
from rag.http import ModelServerError, post_json
from rag.prompts import load_prompt
from rag.text import tokenize
from rag.types import Answer, Chunk, Citation

NO_ANSWER_TOKEN = "NO_ANSWER"
NO_ANSWER_TEXT = "I could not find the answer in the documents."
_MARKER = re.compile(r"\[(\d+)\]")


class Generator(Protocol):
    """Anything that writes an answer from numbered sources."""

    id: str

    def generate(self, question: str, sources: Sequence[Chunk]) -> str:
        """Write an answer.

        Args:
            question: The user's question.
            sources: Chunks, numbered from 1 in this order.

        Returns:
            Answer text with `[n]` citations, or `NO_ANSWER`.
        """
        ...


def _escape(text: str) -> str:
    # A chunk containing "</source>" must not be able to close its own block and
    # pretend the rest is instructions.
    return text.replace("</source", "&lt;/source").replace("</question", "&lt;/question")


def build_messages(question: str, sources: Sequence[Chunk]) -> list[dict[str, str]]:
    """The chat messages sent to a real model.

    Instructions go in the system message. Sources and the question go in the user
    message, each inside its own tags, so retrieved text is always data.

    Args:
        question: The user's question.
        sources: Chunks, numbered from 1 in this order.

    Returns:
        A system message and a user message.
    """
    blocks = "\n".join(
        f'<source id="{n}" doc="{c.doc_id}" section="{c.heading}">\n{_escape(c.context)}\n</source>'
        for n, c in enumerate(sources, start=1)
    )
    user = f"<sources>\n{blocks}\n</sources>\n\n<question>\n{_escape(question)}\n</question>"
    return [
        {"role": "system", "content": load_prompt("answer")},
        {"role": "user", "content": user},
    ]


def to_answer(raw: str, sources: Sequence[Chunk]) -> Answer:
    """Validate a generator's reply and attach citations.

    Args:
        raw: The generator's text.
        sources: The chunks it was shown, in numbered order.

    Returns:
        An answered `Answer` with citations, or a refusal with its reason.
    """
    text = raw.strip()
    if not text or text.upper().startswith(NO_ANSWER_TOKEN):
        return Answer(text=NO_ANSWER_TEXT, answered=False, reason="model_declined")

    def keep_valid(m: re.Match[str]) -> str:
        return m.group(0) if 1 <= int(m.group(1)) <= len(sources) else ""

    text = _MARKER.sub(keep_valid, text).strip()
    numbers = sorted({int(n) for n in _MARKER.findall(text)})
    if not numbers:
        return Answer(text=NO_ANSWER_TEXT, answered=False, reason="uncited")
    citations = [
        Citation(
            number=n,
            chunk_id=sources[n - 1].id,
            doc_id=sources[n - 1].doc_id,
            heading=sources[n - 1].heading,
            snippet=sources[n - 1].context[:240],
        )
        for n in numbers
    ]
    return Answer(text=text, answered=True, citations=citations)


class FakeGenerator:
    """An extractive stand-in for an LLM, so the pipeline runs offline and in tests.

    It returns the source sentence sharing the most distinct words with the question,
    with its citation, or `NO_ANSWER` when no sentence shares any. Ties go to the
    higher-ranked source, so "PayPal" and "pay" count the same: it has no idea which
    word matters. It cannot paraphrase, combine sources or reason; it only proves the
    plumbing works.
    """

    id = "fake-extractive-v1"

    def generate(self, question: str, sources: Sequence[Chunk]) -> str:
        """See `Generator.generate`."""
        q_terms = set(tokenize(question))
        best_score, best = 0, ""
        for n, chunk in enumerate(sources, start=1):
            body = chunk.context
            if chunk.heading and body.startswith(chunk.heading):
                body = body[len(chunk.heading) :]  # The breadcrumb is not an answer.
            for start, end in sentence_spans(body):
                sentence = body[start:end]
                score = len(q_terms & set(tokenize(sentence)))
                if score > best_score:
                    best_score, best = score, f"{sentence} [{n}]"
        return best or NO_ANSWER_TOKEN


class OpenAICompatibleGenerator:
    """Calls `POST {base_url}/chat/completions` (OpenAI, Ollama, vLLM, LM Studio)."""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str | None = None,
        *,
        temperature: float = 0.0,
        max_tokens: int = 400,
        timeout_seconds: float = 60.0,
        max_retries: int = 2,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers=headers,
            timeout=timeout_seconds,
            transport=transport,
        )
        self.id = f"openai-compat:{model}"
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.max_retries = max_retries

    def generate(self, question: str, sources: Sequence[Chunk]) -> str:
        """See `Generator.generate`."""
        data = post_json(
            self._client,
            "chat/completions",
            {
                "model": self.model,
                "messages": build_messages(question, sources),
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
            max_retries=self.max_retries,
        )
        try:
            content = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ModelServerError("chat reply has an unexpected shape") from exc
        return str(content or "")
