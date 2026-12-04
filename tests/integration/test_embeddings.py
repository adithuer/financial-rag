"""Embeddings from the running embeddings service (make up), no Postgres."""

import asyncio
import math

import httpx
import pytest

from financial_rag.config import Settings
from financial_rag.db.models import EMBEDDING_DIM
from financial_rag.tei import embed

pytestmark = [pytest.mark.integration, pytest.mark.tei]

# The model's special tokens, <s> and </s>, count towards TEI's input limit.
LIMIT = 2048 - 2


def vectors(texts: list[str]) -> list[list[float]]:
    settings = Settings(
        postgres_user="unused", postgres_password="unused", postgres_db="unused"
    )

    async def main() -> list[list[float]]:
        async with httpx.AsyncClient(
            base_url=settings.embeddings.url,
            timeout=settings.embeddings.timeout_seconds,
        ) as client:
            return await embed(client, texts)

    return asyncio.run(main())


def words(n: int) -> str:
    """n tokens: bge-m3's tokenizer reads "revenue" as one token."""
    return " ".join(["revenue"] * n)


def test_a_text_at_the_limit_is_embedded() -> None:
    assert len(vectors([words(LIMIT)])) == 1


def test_a_longer_text_raises_instead_of_being_cut_off() -> None:
    with pytest.raises(httpx.HTTPStatusError, match="422 .* less than 2048 tokens"):
        vectors(["Total assets", words(LIMIT + 1)])


def test_vectors_have_the_column_s_size_and_length_1() -> None:
    (vector,) = vectors(["Total assets | 1,234 | 1,100"])
    assert len(vector) == EMBEDDING_DIM
    assert math.isclose(math.sqrt(sum(x * x for x in vector)), 1, abs_tol=1e-6)


def test_a_text_gets_the_same_vector_alone_and_in_a_batch() -> None:
    """So reprocessing a document gives the same vectors."""
    text = "Net income attributable to shareholders | 4,512 | 3,980"
    others = ["Total assets", words(800), "Umlaufvermögen"]
    (alone,) = vectors([text])
    assert vectors([*others, text])[-1] == alone
