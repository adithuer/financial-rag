"""GET /health: whether the database and the LLM server answer."""

import asyncio
from collections.abc import Coroutine
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse
from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

router = APIRouter()

# Seconds each check may take.
TIMEOUT = 5


@router.get("/health")
async def health(request: Request) -> JSONResponse:
    """200 if both answer, else 503; each part is "ok" or "error: <reason>"."""
    state = request.app.state
    parts = {
        "database": await _check(_database(state.engine)),
        "llm": await _check(_llm(state.llm)),
    }
    ok = all(part == "ok" for part in parts.values())
    return JSONResponse(parts, status_code=200 if ok else 503)


async def _database(engine: AsyncEngine) -> None:
    async with engine.connect() as connection:
        await connection.execute(text("SELECT 1"))


async def _llm(client: httpx.AsyncClient) -> None:
    # The model list, which Ollama and vLLM both serve at <url>/models.
    response = await client.get("models")
    response.raise_for_status()


async def _check(check: Coroutine[Any, Any, None]) -> str:
    """The result: "ok" or the error. TimeoutError is an OSError."""
    try:
        async with asyncio.timeout(TIMEOUT):
            await check
    except (SQLAlchemyError, httpx.HTTPError, OSError) as error:
        return f"error: {type(error).__name__}: {error}"
    return "ok"
