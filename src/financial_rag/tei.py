"""The client for Text Embeddings Inference (TEI), the embeddings service in compose.yaml."""

from collections.abc import Sequence

import httpx

# TEI's default --max-client-batch-size; a larger batch is rejected.
MAX_BATCH = 32


async def count_tokens(client: httpx.AsyncClient, texts: Sequence[str]) -> list[int]:
    """The number of tokens in each text, without the special tokens the model adds.

    Pieces joined with whitespace then count as the sum of their counts, because
    bge-m3's tokenizer splits text at spaces first; tests/integration/test_tei.py
    checks this. TEI rejects an empty text. `client` has the service's URL as
    its base URL.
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
        response.raise_for_status()
        counts += [len(tokens) for tokens in response.json()]
    return counts
