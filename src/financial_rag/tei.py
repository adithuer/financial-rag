"""The client for Text Embeddings Inference (TEI), the embeddings service in compose.yaml."""

from collections.abc import Sequence

import httpx

# TEI's default --max-client-batch-size; a larger batch is rejected.
MAX_BATCH = 32


async def count_tokens(client: httpx.AsyncClient, texts: Sequence[str]) -> list[int]:
    """The number of tokens in each text, without the special tokens the model adds.

    Pieces joined with whitespace then count as the sum of their counts, because
    bge-m3's tokenizer splits text at spaces first;
    tests/integration/test_token_counts.py checks this. TEI rejects an empty
    text. `client` has the service's URL as its base URL.
    """
    counts: list[int] = []
    for start in range(0, len(texts), MAX_BATCH):
        response = await client.post(
            "/tokenize",
            json={
                "inputs": list(texts[start : start + MAX_BATCH]),
                "add_special_tokens": False,
            },
        )
        _raise_for_status(response)
        counts += [len(tokens) for tokens in response.json()]
    return counts


async def embed(client: httpx.AsyncClient, texts: Sequence[str]) -> list[list[float]]:
    """Each text's vector, in order; TEI normalizes them to length 1 by default.

    Truncation is off: a text over TEI's input limit, 2,048 tokens with the
    model's two special tokens (--max-batch-tokens in compose.yaml), makes TEI
    reject the whole request, so nothing is cut off silently. TEI also rejects
    an empty text. `client` has the service's URL as its base URL.
    """
    vectors: list[list[float]] = []
    for start in range(0, len(texts), MAX_BATCH):
        response = await client.post(
            "/embed",
            json={"inputs": list(texts[start : start + MAX_BATCH]), "truncate": False},
        )
        _raise_for_status(response)
        vectors += response.json()
    return vectors


def _raise_for_status(response: httpx.Response) -> None:
    """Like raise_for_status, but with TEI's own message, such as which limit a
    text is over."""
    if response.is_error:
        raise httpx.HTTPStatusError(
            f"TEI answered {response.status_code} to {response.request.url.path}: "
            f"{response.text}",
            request=response.request,
            response=response,
        )
