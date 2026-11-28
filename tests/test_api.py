from collections.abc import Sequence

from fastapi.testclient import TestClient

from rag.api import create_app
from rag.http import ModelServerError
from rag.pipeline import RagPipeline
from rag.types import Chunk, Document
from tests.conftest import build_offline


def _client(pipeline: RagPipeline) -> TestClient:
    return TestClient(create_app(lambda: pipeline))


def test_healthz_reports_index_size(pipeline: RagPipeline) -> None:
    with _client(pipeline) as client:
        response = client.get("/healthz")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "chunks": len(pipeline.chunks)}


def test_ask_returns_answer_citations_and_sources(pipeline: RagPipeline) -> None:
    with _client(pipeline) as client:
        response = client.post(
            "/ask", json={"question": "How long are audit log entries kept?", "top_k": 3}
        )

    body = response.json()
    assert response.status_code == 200
    assert body["answered"] is True and body["reason"] is None
    assert "400 days" in body["answer"]
    assert body["citations"][0]["chunk_id"] == "security.md#audit-log"
    assert body["citations"][0]["number"] == 1
    assert len(body["sources"]) == 3


def test_ask_returns_refusal_with_reason(pipeline: RagPipeline) -> None:
    with _client(pipeline) as client:
        response = client.post("/ask", json={"question": "Does Acme Notes integrate with Slack?"})

    assert response.status_code == 200
    assert response.json()["answered"] is False
    assert response.json()["reason"] == "no_relevant_context"
    assert response.json()["citations"] == []


def test_ask_validates_input(pipeline: RagPipeline) -> None:
    with _client(pipeline) as client:
        empty = client.post("/ask", json={"question": ""})
        too_many = client.post("/ask", json={"question": "hi", "top_k": 99})
        missing = client.post("/ask", json={})

    assert [r.status_code for r in (empty, too_many, missing)] == [422, 422, 422]


class _DownGenerator:
    id = "down"

    def generate(self, question: str, sources: Sequence[Chunk]) -> str:
        raise ModelServerError("model server request failed: ConnectError")


def test_ask_maps_model_failure_to_502(corpus_docs: list[Document]) -> None:
    pipeline = build_offline(corpus_docs)
    pipeline.generator = _DownGenerator()

    with _client(pipeline) as client:
        response = client.post("/ask", json={"question": "Can I pay with PayPal?"})

    assert response.status_code == 502
    assert response.json()["detail"]["code"] == "model_unavailable"
    assert "ConnectError" not in response.text
