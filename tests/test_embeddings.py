import json
from collections.abc import Callable
from typing import Any

import httpx
import numpy as np
import pytest
from numpy.typing import NDArray

from rag.embeddings import (
    HashingEmbedder,
    OpenAICompatibleEmbedder,
    SentenceTransformerEmbedder,
    normalize,
)
from rag.http import ModelServerError, post_json


def test_hashing_embedder_is_deterministic_and_unit_length() -> None:
    a = HashingEmbedder().embed_documents(["refund policy", "sync conflicts"])
    b = HashingEmbedder().embed_documents(["refund policy", "sync conflicts"])

    assert a.shape == (2, 1024)
    assert np.array_equal(a, b)
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0)


def test_hashing_embedder_trigrams_relate_word_forms() -> None:
    e = HashingEmbedder()
    query = e.embed_query("refund")

    plural = float(e.embed_query("refunds") @ query)  # same token after stemming
    related = float(e.embed_query("refunded") @ query)  # shares trigrams only
    unrelated = float(e.embed_query("webhook") @ query)

    assert plural == pytest.approx(1.0)
    assert related > 0.3 > unrelated


def test_hashing_embedder_handles_empty_input() -> None:
    e = HashingEmbedder(dim=8)
    assert e.embed_documents([]).shape == (0, 8)
    assert not np.any(e.embed_query("the of and"))  # only stopwords: zero vector, no NaN


def test_normalize_leaves_zero_rows_alone() -> None:
    out = normalize(np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32))
    assert np.allclose(out, [[0.6, 0.8], [0.0, 0.0]])


def _embeddings_transport(
    seen: list[dict[str, Any]], status: Callable[[int], int] = lambda _: 200
) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(
            {"path": request.url.path, "body": body, "auth": request.headers.get("authorization")}
        )
        code = status(len(seen))
        if code != 200:
            return httpx.Response(code)
        # Reply out of order on purpose: the client must sort by `index`.
        data = [{"index": i, "embedding": [float(i + 1), 1.0]} for i in range(len(body["input"]))]
        return httpx.Response(200, json={"data": list(reversed(data))})

    return httpx.MockTransport(handler)


def test_openai_embedder_batches_sorts_and_normalises() -> None:
    seen: list[dict[str, Any]] = []
    e = OpenAICompatibleEmbedder(
        "embed-model:1",
        "http://models.test/v1",
        "secret",
        batch_size=2,
        transport=_embeddings_transport(seen),
    )

    vectors = e.embed_documents(["a", "b", "c"])

    assert [s["body"]["input"] for s in seen] == [["a", "b"], ["c"]]
    assert seen[0]["path"] == "/v1/embeddings"
    assert seen[0]["body"]["model"] == "embed-model:1"
    assert seen[0]["auth"] == "Bearer secret"
    assert vectors.shape == (3, 2) and e.dim == 2
    assert np.allclose(vectors[1], np.array([2.0, 1.0]) / np.sqrt(5))
    assert e.id == "openai-compat:embed-model:1"
    assert e.embed_documents([]).shape == (0, 2)


def test_openai_embedder_rejects_malformed_reply() -> None:
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json={"data": [{"oops": 1}]}))
    e = OpenAICompatibleEmbedder("m", "http://models.test/v1", transport=transport)

    with pytest.raises(ModelServerError, match="unexpected shape"):
        e.embed_query("a")


def test_openai_embedder_rejects_wrong_vector_count() -> None:
    reply = {"data": [{"index": 0, "embedding": [1.0]}]}
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json=reply))
    e = OpenAICompatibleEmbedder("m", "http://models.test/v1", transport=transport)

    with pytest.raises(ModelServerError, match="wrong number"):
        e.embed_documents(["a", "b"])


def test_post_json_retries_retryable_status_then_succeeds() -> None:
    seen: list[dict[str, Any]] = []
    waits: list[float] = []
    client = httpx.Client(
        base_url="http://models.test/",
        transport=_embeddings_transport(seen, status=lambda n: 503 if n == 1 else 200),
    )

    data = post_json(client, "embeddings", {"input": ["x"]}, sleep=waits.append)

    assert len(seen) == 2 and len(waits) == 1
    assert 0 <= waits[0] <= 0.5
    assert data["data"][0]["embedding"] == [1.0, 1.0]


def test_post_json_does_not_retry_client_errors() -> None:
    seen: list[dict[str, Any]] = []
    client = httpx.Client(
        base_url="http://models.test/", transport=_embeddings_transport(seen, status=lambda _: 400)
    )

    with pytest.raises(ModelServerError, match="HTTP 400"):
        post_json(client, "embeddings", {"input": ["x"]}, sleep=lambda _: None)
    assert len(seen) == 1


def test_post_json_gives_up_after_max_retries_on_connection_errors() -> None:
    attempts: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        attempts.append(1)
        raise httpx.ConnectError("refused", request=request)

    client = httpx.Client(base_url="http://models.test/", transport=httpx.MockTransport(handler))
    with pytest.raises(ModelServerError, match="ConnectError"):
        post_json(client, "x", {}, max_retries=2, sleep=lambda _: None)
    assert len(attempts) == 3


def test_post_json_rejects_non_json_success() -> None:
    client = httpx.Client(
        base_url="http://models.test/",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, text="<html>")),
    )
    with pytest.raises(ModelServerError, match="not JSON"):
        post_json(client, "x", {})


class _StubSentenceModel:
    """Mimics the two SentenceTransformer methods the adapter uses (checked against v6.3)."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []

    def get_embedding_dimension(self) -> int:
        return 3

    def encode(self, texts: list[str], **kwargs: Any) -> NDArray[np.float64]:
        self.calls.append((texts, kwargs))
        out: NDArray[np.float64] = np.ones((len(texts), 3)) / np.sqrt(3)
        return out


def test_sentence_transformer_embedder_applies_prefixes_and_normalisation() -> None:
    model = _StubSentenceModel()
    e = SentenceTransformerEmbedder(
        "intfloat/e5-small-v2", query_prefix="query: ", document_prefix="passage: ", model=model
    )

    docs = e.embed_documents(["refunds"])
    query = e.embed_query("refund?")

    assert model.calls[0] == (
        ["passage: refunds"],
        {"normalize_embeddings": True, "convert_to_numpy": True},
    )
    assert model.calls[1][0] == ["query: refund?"]
    assert docs.dtype == np.float32 and docs.shape == (1, 3) and query.shape == (3,)
    assert e.dim == 3 and e.id == "sentence-transformers:intfloat/e5-small-v2"
    assert e.embed_documents([]).shape == (0, 3)
