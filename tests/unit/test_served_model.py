"""The LLM server's entry for the model that result files record."""

import asyncio
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import pytest

from financial_rag.cli import _served_model
from financial_rag.config import LlmSettings, Settings

MODEL = "qwen3:4b-instruct-2507-q4_K_M"
DIGEST = "0d1a6a9e3c4f"
# What the fake server answers, by path.
ANSWERS: dict[str, Any] = {
    "/v1/models": {"data": [{"id": MODEL, "object": "model", "created": 7}]},
    "/api/tags": {
        "models": [
            {"name": "gpt-oss:20b", "digest": "f38aa0c53da5"},
            {"name": MODEL, "digest": DIGEST},
        ]
    },
}


@pytest.fixture
def url() -> Iterator[str]:
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            body = json.dumps(ANSWERS[self.path]).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args: object) -> None:
            pass

    http = HTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=http.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{http.server_port}/v1"
    http.shutdown()
    http.server_close()


def settings(url: str, server: str, model: str = MODEL) -> Settings:
    llm = LlmSettings(
        server=server,  # type: ignore[arg-type]
        url=url,
        model=model,
        temperature=0,
        context_tokens=8192,
        answer_tokens=512,
        timeout_seconds=600,
    )
    return Settings.model_construct(llm=llm)


def test_ollama_adds_the_models_digest(url: str) -> None:
    entry = asyncio.run(_served_model(settings(url, "ollama")))

    assert entry == {"id": MODEL, "object": "model", "created": 7, "digest": DIGEST}


def test_vllm_adds_nothing(url: str) -> None:
    entry = asyncio.run(_served_model(settings(url, "vllm")))

    assert entry == {"id": MODEL, "object": "model", "created": 7}


def test_a_model_the_server_doesnt_serve_stops(url: str) -> None:
    with pytest.raises(ValueError, match="doesn't serve another"):
        asyncio.run(_served_model(settings(url, "ollama", "another")))
