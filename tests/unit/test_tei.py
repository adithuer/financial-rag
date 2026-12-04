import asyncio
import json
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
import pytest

from financial_rag.tei import count_tokens, embed


class FakeTei:
    """Answers /tokenize with one token per word, and /embed with a vector that
    holds the text's number of words; keeps every request body."""

    def __init__(self, status: int = 200) -> None:
        self.status = status
        self.requests: list[dict[str, Any]] = []

    def handle(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.requests.append(body)
        if self.status != 200:
            return httpx.Response(self.status, json={"error": "fake error"})
        if request.url.path == "/tokenize":
            tokens = [
                [{"id": 0, "text": word} for word in text.split()]
                for text in body["inputs"]
            ]
            return httpx.Response(200, json=tokens)
        assert request.url.path == "/embed"
        vectors = [[float(len(text.split())), 0.0] for text in body["inputs"]]
        return httpx.Response(200, json=vectors)


def call[T](
    tei: FakeTei,
    function: Callable[[httpx.AsyncClient, list[str]], Awaitable[T]],
    texts: list[str],
) -> T:
    async def main() -> T:
        transport = httpx.MockTransport(tei.handle)
        async with httpx.AsyncClient(
            transport=transport, base_url="http://tei"
        ) as client:
            return await function(client, texts)

    return asyncio.run(main())


def count(tei: FakeTei, texts: list[str]) -> list[int]:
    return call(tei, count_tokens, texts)


def vectors(tei: FakeTei, texts: list[str]) -> list[list[float]]:
    return call(tei, embed, texts)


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


def test_embed_batches_of_at_most_32_keep_the_order() -> None:
    tei = FakeTei()
    texts = [" ".join(["word"] * n) for n in range(1, 71)]

    assert vectors(tei, texts) == [[float(n), 0.0] for n in range(1, 71)]
    assert [len(body["inputs"]) for body in tei.requests] == [32, 32, 6]


def test_embed_switches_truncation_off() -> None:
    tei = FakeTei()
    vectors(tei, ["Total assets"])
    assert tei.requests[0]["truncate"] is False


def test_embed_no_texts_send_no_request() -> None:
    tei = FakeTei()
    assert vectors(tei, []) == []
    assert tei.requests == []


def test_an_embed_error_raises_with_tei_s_message() -> None:
    with pytest.raises(httpx.HTTPStatusError, match="422 to /embed: .*fake error"):
        vectors(FakeTei(status=422), ["Total assets"])
