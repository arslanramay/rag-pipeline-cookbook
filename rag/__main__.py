"""`python -m rag` serves the API with uvicorn on RAG_HOST:RAG_PORT."""

import logging

import uvicorn

from rag.api import create_app
from rag.config import Settings


def main() -> None:
    """Start the server."""
    settings = Settings()
    logging.basicConfig(
        level=settings.log_level, format="%(asctime)s %(levelname)s %(name)s %(message)s"
    )
    uvicorn.run(create_app(), host=settings.host, port=settings.port)


if __name__ == "__main__":
    main()
