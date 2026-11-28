"""The HTTP API: `POST /ask` and `GET /healthz`.

The pipeline is synchronous (plain functions, a blocking HTTP client), so each request
runs it in a worker thread. That keeps the event loop free for other requests while
one waits on a model.
"""

import asyncio
import logging
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from rag.config import Settings
from rag.factory import build_pipeline
from rag.http import ModelServerError
from rag.pipeline import RagPipeline

logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    """A question, and optionally how many chunks to answer from."""

    question: str = Field(min_length=1, max_length=2000)
    top_k: int | None = Field(default=None, ge=1, le=20)


class CitationOut(BaseModel):
    """A source the answer cites."""

    number: int
    chunk_id: str
    doc_id: str
    heading: str
    snippet: str


class SourceOut(BaseModel):
    """A chunk the generator was shown, cited or not."""

    chunk_id: str
    doc_id: str
    score: float


class AskResponse(BaseModel):
    """The answer, or a refusal with the reason."""

    answer: str
    answered: bool
    reason: Literal["no_relevant_context", "model_declined", "uncited"] | None
    citations: list[CitationOut]
    sources: list[SourceOut]


class HealthResponse(BaseModel):
    """Liveness plus the size of the index."""

    status: Literal["ok"]
    chunks: int


def create_app(pipeline_factory: Callable[[], RagPipeline] | None = None) -> FastAPI:
    """Create the app. The pipeline is built and indexed once, at startup.

    Args:
        pipeline_factory: Builds the pipeline; defaults to one from `Settings()`.
            Tests pass their own.

    Returns:
        The FastAPI app.
    """
    factory = pipeline_factory or (lambda: build_pipeline(Settings()))

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.pipeline = await asyncio.to_thread(factory)
        logger.info("index_ready chunks=%d", len(app.state.pipeline.chunks))
        yield

    app = FastAPI(title="rag-pipeline-cookbook", version="0.1.0", lifespan=lifespan)

    def get_pipeline(request: Request) -> RagPipeline:
        pipeline: RagPipeline = request.app.state.pipeline
        return pipeline

    PipelineDep = Annotated[RagPipeline, Depends(get_pipeline)]

    @app.get("/healthz")
    async def healthz(pipeline: PipelineDep) -> HealthResponse:
        return HealthResponse(status="ok", chunks=len(pipeline.chunks))

    @app.post("/ask")
    async def ask(body: AskRequest, pipeline: PipelineDep) -> AskResponse:
        try:
            answer = await asyncio.to_thread(pipeline.ask, body.question, body.top_k)
        except ModelServerError as exc:
            logger.warning("model_server_error error=%s", exc)
            raise HTTPException(
                status_code=502,
                detail={"code": "model_unavailable", "message": "The model server failed."},
            ) from exc
        return AskResponse(
            answer=answer.text,
            answered=answer.answered,
            reason=answer.reason,
            citations=[CitationOut(**vars(c)) for c in answer.citations],
            sources=[
                SourceOut(chunk_id=s.chunk.id, doc_id=s.chunk.doc_id, score=round(s.score, 6))
                for s in answer.sources
            ],
        )

    return app
