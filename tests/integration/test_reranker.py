"""Scores from the running reranker service (make up), no Postgres."""

import asyncio

import httpx
import pytest

from financial_rag.config import Settings
from financial_rag.tei import rerank

pytestmark = [pytest.mark.integration, pytest.mark.tei]

# Question and text together, with the model's four special tokens
# (<s> question </s></s> text </s>), count towards TEI's input limit.
LIMIT = 2048 - 4
QUESTION = "What was total revenue in 2019?"


def scores(question: str, texts: list[str]) -> list[float]:
    settings = Settings(
        postgres_user="unused", postgres_password="unused", postgres_db="unused"
    )

    async def main() -> list[float]:
        async with httpx.AsyncClient(
            base_url=settings.reranker.url,
            timeout=settings.reranker.timeout_seconds,
        ) as client:
            return await rerank(client, question, texts)

    return asyncio.run(main())


def words(n: int) -> str:
    """n tokens: the reranker's tokenizer reads "revenue" as one token."""
    return " ".join(["revenue"] * n)


def test_a_relevant_text_scores_higher_than_an_unrelated_one() -> None:
    relevant = "Total revenue was $5,120 million in 2019 and $4,880 million in 2018."
    unrelated = "The board met four times during the year."
    unrelated_score, relevant_score = scores(QUESTION, [unrelated, relevant])
    assert relevant_score > unrelated_score
    assert 0 <= unrelated_score <= 1 and 0 <= relevant_score <= 1


def test_a_pair_at_the_limit_is_scored() -> None:
    # "revenue" is one token, so question and text have LIMIT tokens together.
    assert len(scores("revenue", [words(LIMIT - 1)])) == 1


def test_a_longer_pair_raises_instead_of_being_cut_off() -> None:
    with pytest.raises(httpx.HTTPStatusError, match="422 .* less than 2048 tokens"):
        scores("revenue", ["Total assets", words(LIMIT)])


def test_a_text_gets_the_same_score_alone_and_in_a_batch() -> None:
    """So a score doesn't depend on the other candidates."""
    text = "Net revenue | 5,120 | 4,880"
    (alone,) = scores(QUESTION, [text])
    batch = scores(QUESTION, ["Total assets", words(800), text])
    assert batch[-1] == pytest.approx(alone, abs=1e-5)
