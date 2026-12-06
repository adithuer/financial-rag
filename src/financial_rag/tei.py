"""The client for Text Embeddings Inference (TEI): the embeddings and reranker
services in compose.yaml."""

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


async def rerank(
    client: httpx.AsyncClient, question: str, texts: Sequence[str]
) -> list[float]:
    """Each text's score for the question, in the order of the texts: the
    higher, the more relevant.

    The reranker reads each question–text pair on its own and gives a score
    from 0 to 1, so scores from different requests can be compared.
    Truncation is off: a pair over TEI's input limit, 2,048 tokens with the
    model's four special tokens (--max-batch-tokens in compose.yaml), makes
    TEI reject the whole request. `client` has the reranker's URL as its base
    URL.
    """
    scores: list[float] = []
    for start in range(0, len(texts), MAX_BATCH):
        batch = list(texts[start : start + MAX_BATCH])
        response = await client.post(
            "/rerank", json={"query": question, "texts": batch, "truncate": False}
        )
        _raise_for_status(response)
        # TEI answers best first, each score with its text's place in the batch.
        by_index = {item["index"]: item["score"] for item in response.json()}
        scores += [by_index[i] for i in range(len(batch))]
    return scores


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
