import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import openai
import pytest

from financial_rag.config import LlmSettings
from financial_rag.query.llm import chat_model

COMPLETION = {
    "id": "1",
    "object": "chat.completion",
    "created": 0,
    "model": "qwen3:4b",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "Hello"},
            "finish_reason": "stop",
        }
    ],
    "usage": {"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6},
}


class FakeServer:
    """An OpenAI-compatible server on localhost that records each request."""

    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.status = 200
        server = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                length = int(self.headers["Content-Length"])
                server.requests.append(
                    {
                        "path": self.path,
                        "authorization": self.headers["Authorization"],
                        "body": json.loads(self.rfile.read(length)),
                    }
                )
                payload = json.dumps(COMPLETION).encode()
                self.send_response(server.status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args: Any) -> None:
                pass

        self.http = HTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.http.server_port}/v1"


@pytest.fixture
def server() -> Iterator[FakeServer]:
    fake = FakeServer()
    thread = threading.Thread(target=fake.http.serve_forever, daemon=True)
    thread.start()
    yield fake
    fake.http.shutdown()
    fake.http.server_close()


def settings(url: str) -> LlmSettings:
    return LlmSettings(
        url=url,
        model="qwen3:4b",
        temperature=0,
        context_tokens=8192,
        answer_tokens=512,
        timeout_seconds=600,
    )


def test_the_request_goes_to_chat_completions_with_the_settings(
    server: FakeServer,
) -> None:
    answer = chat_model(settings(server.url)).invoke("Hi")

    assert answer.content == "Hello"
    [request] = server.requests
    assert request["path"] == "/v1/chat/completions"
    assert request["authorization"] == "Bearer unused"
    body = request["body"]
    assert body["model"] == "qwen3:4b"
    assert body["temperature"] == 0
    assert body["max_completion_tokens"] == 512
    assert body["messages"] == [{"role": "user", "content": "Hi"}]


def test_the_answer_limit_is_sent_as_max_tokens_too(server: FakeServer) -> None:
    model = chat_model(settings(server.url)).bind(
        response_format={"type": "json_object"}
    )

    model.invoke("Hi")

    [request] = server.requests
    assert request["body"]["max_tokens"] == 512


def test_a_failed_request_is_not_repeated(server: FakeServer) -> None:
    server.status = 500

    with pytest.raises(openai.InternalServerError):
        chat_model(settings(server.url)).invoke("Hi")

    assert len(server.requests) == 1
