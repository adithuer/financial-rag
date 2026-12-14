"""The HTTP API: the app and what its routes share for its whole life."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import httpx
from fastapi import Depends, FastAPI

from financial_rag.api.auth import require_api_key
from financial_rag.api.routes import ask, documents, health, openai
from financial_rag.config import Settings
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.query.llm import chat_model


def create_app(settings: Settings) -> FastAPI:
    """The app; its services are created at startup and closed at shutdown.

    app.state holds settings, engine, sessions, tei, reranker, llm (a client
    for the LLM server's URL) and model (the chat model).
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        engine = create_engine(settings)
        async with (
            httpx.AsyncClient(
                base_url=settings.embeddings.url,
                timeout=settings.embeddings.timeout_seconds,
            ) as tei,
            httpx.AsyncClient(
                base_url=settings.reranker.url,
                timeout=settings.reranker.timeout_seconds,
            ) as reranker,
            httpx.AsyncClient(base_url=settings.llm.url) as llm,
        ):
            app.state.settings = settings
            app.state.engine = engine
            app.state.sessions = create_sessionmaker(engine)
            app.state.tei = tei
            app.state.reranker = reranker
            app.state.llm = llm
            app.state.model = chat_model(settings.llm)
            try:
                yield
            finally:
                await engine.dispose()

    app = FastAPI(title="financial-rag", lifespan=lifespan)
    # /health stays open: Kubernetes probes it without the key.
    app.include_router(health.router)
    for router in (ask.router, documents.router, openai.router):
        app.include_router(router, dependencies=[Depends(require_api_key)])
    return app
