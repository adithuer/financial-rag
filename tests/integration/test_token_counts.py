"""Token counts from the running embeddings service (make up), no Postgres."""

import asyncio

import httpx
import pytest

from financial_rag.config import Settings
from financial_rag.tei import count_tokens

pytestmark = [pytest.mark.integration, pytest.mark.tei]

# Pieces as the chunker joins them: Markdown rows, numbers in US, Swiss and
# French formats, accents, repeated spaces, dot leaders and a footnote mark.
PIECES = [
    "in CHF 1'000",
    "|  | 31.12.2024 | 31.12.2023 |",
    "| Flüssige Mittel | 184'520.35 | 152'310.80 |",
    "| Total de l'actif | 3 845 | 48 312,65 |",
    "| Revenue . . . . . . . . . . | $ 366,854 | $(1,234) |",
    "| Net income (loss) per share, diluted | 0.29 | (0.68) |",
    "| Noncontrolling interest (1) | - | 2,640 |",
    "The following table summarizes our contractual obligations (in thousands):",
    "Umlaufvermögen    und    Anlagevermögen",
]


def counts(texts: list[str]) -> list[int]:
    settings = Settings(
        postgres_user="unused", postgres_password="unused", postgres_db="unused"
    )

    async def main() -> list[int]:
        async with httpx.AsyncClient(base_url=settings.embeddings.url) as client:
            return await count_tokens(client, texts)

    return asyncio.run(main())


@pytest.mark.parametrize("separator", ["\n", "\n\n", " "])
def test_joined_pieces_count_as_the_sum_of_their_counts(separator: str) -> None:
    *pieces, joined = counts([*PIECES, separator.join(PIECES)])
    assert joined == sum(pieces)
    assert all(count > 0 for count in pieces)
