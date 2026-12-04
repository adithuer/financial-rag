import asyncio
import json
from typing import Any

import httpx
import pytest

from financial_rag.tei import count_tokens


class FakeTei:
    """Answers /tokenize with one token per word and keeps every request body."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.requests: list[dict[str, Any]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/tokenize"
        body = json.loads(request.content)
        self.requests.append(body)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": "fake error"})
        tokens = [
            [{"id": 0, "text": word} for word in text.split()]
            for text in body["inputs"]
        ]
        return httpx.Response(200, json=tokens)


def count(tei: FakeTei, texts: list[str]) -> list[int]:
    async def main() -> list[int]:
        transport = httpx.MockTransport(tei.handle)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://tei"
        ) as client:
            return await count_tokens(client, texts)

    return asyncio.run(main())


def test_batches_of_at_most_32_keep_the_order() -> None:
    tei = FakeTei()
    texts = [" ".join(["word"] * n) for n in range(1, 71)]

    assert count(tei, texts) == list(range(1, 71))
    assert [len(body["inputs"]) for body in tei.requests] == [32, 32, 6]


def test_special_tokens_are_not_counted() -> None:
    tei = FakeTei()
    count(tei, ["Total assets"])
    assert tei.requests[0]["add_special_tokens"] is False


def test_no_texts_send_no_request() -> None:
    tei = FakeTei()
    assert count(tei, []) == []
    assert tei.requests == []


def test_an_http_error_raises() -> None:
    with pytest.raises(httpx.HTTPStatusError):
        count(FakeTei(status=422), ["Total assets"])
