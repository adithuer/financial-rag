import asyncio
from collections.abc import Sequence

import pytest

from financial_rag.config import ChunkingSettings
from financial_rag.ingestion.chunking import chunk_document
from financial_rag.ingestion.parsing.model import (
    Box,
    Cell,
    ParsedDocument,
    Table,
    TextBlock,
)
from financial_rag.query.companies import name_keys
from financial_rag.query.search import rrf, whole_table, without_names


@pytest.mark.parametrize(
    ("name", "question", "expected"),
    [
        # The longest key is cut as a whole, and every occurrence goes.
        (
            "Apple Inc.",
            "What was Apple Inc.'s revenue in 2019, and how did Apple's margin change?",
            "What was 's revenue in 2019, and how did 's margin change?",
        ),
        # Only whole words.
        ("Apple Inc.", "Apple sells pineapple juice", "sells pineapple juice"),
        # What lies between the words of a match goes with them.
        ("Coca-Cola Company", "Coca-Cola's debt", "'s debt"),
        # Accents don't matter for the match; other words keep theirs.
        ("Nestlé S.A.", "Nestle's sales in Zürich", "'s sales in Zürich"),
        # Dots inside a word, as normalize reads them; other numbers stay.
        (
            "STMicroelectronics N.V.",
            "Did STMicroelectronics N.V. grow 3.5%?",
            "Did grow 3.5%?",
        ),
        ("Hartford (The)", "What did The Hartford pay?", "What did pay?"),
        ("Under Armour", "Under Armour’s inventory", "’s inventory"),
    ],
)
def test_names_are_cut_out(name: str, question: str, expected: str) -> None:
    assert without_names(question, name_keys(name)) == expected


def test_names_of_several_companies_are_cut_out() -> None:
    keys = name_keys("Visa Inc.") | name_keys("American Express")
    question = "Visa's volume compared with American Express in 2007"
    assert without_names(question, keys) == "'s volume compared with in 2007"


def test_without_keys_the_question_is_unchanged() -> None:
    question = "What was the revenue in 2019?"
    assert without_names(question, set()) == question


def test_rrf_adds_up_each_ids_reciprocal_ranks() -> None:
    fused = rrf([[1, 2, 3], [3, 1]], k=60)

    assert [chunk_id for chunk_id, _ in fused] == [1, 3, 2]
    assert [score for _, score in fused] == pytest.approx(
        [1 / 61 + 1 / 62, 1 / 63 + 1 / 61, 1 / 62]
    )


def test_rrf_orders_ties_by_id() -> None:
    assert rrf([[2], [1]], k=60) == rrf([[1], [2]], k=60) == [(1, 1 / 61), (2, 1 / 61)]


def test_rrf_keeps_ids_from_only_one_ranking() -> None:
    assert rrf([[5, 4], []], k=60) == [(5, 1 / 61), (4, 1 / 62)]


async def words(texts: Sequence[str]) -> list[int]:
    """One token per word; adds up like TEI's counts."""
    return [len(text.split()) for text in texts]


def table_chunks(max_tokens: int, caption: bool, context: bool = False) -> list[str]:
    """The chunker's table chunks for a caption and a table with a heading row
    and 10 rows; with `context`, with all context lines and, with a caption, a
    heading above it. Without one, the heading would be the table's caption."""
    rows = [["Segment", "2024"]] + [[f"Segment {i}", str(i * 10)] for i in range(10)]
    table = Table(
        num_rows=len(rows),
        num_cols=2,
        cells=[
            Cell(
                row=r,
                col=c,
                row_span=1,
                col_span=1,
                text=cell,
                page=1,
                box=None,
                header=r == 0,
            )
            for r, row in enumerate(rows)
            for c, cell in enumerate(row)
        ],
    )
    block = TextBlock(
        label="text",
        text="Revenue by segment (in millions)",
        page=1,
        box=Box(left=0, top=0, right=1, bottom=1),
        furniture=False,
    )
    items: list[TextBlock | Table] = [block, table] if caption else [table]
    if context and caption:
        items.insert(0, block.model_copy(update={"label": "section_header"}))
    document = ParsedDocument(pages=[], items=items)
    settings = ChunkingSettings(
        text_tokens=512,
        max_tokens=max_tokens,
        tables="whole",
        context=["company", "year", "heading"] if context else [],
    )
    chunks = asyncio.run(
        chunk_document(document, settings, words, company="Visa Inc.", year=2008)
    )
    return [chunk.text for chunk in chunks if chunk.kind == "table"]


@pytest.mark.parametrize("context", [False, True])
@pytest.mark.parametrize("caption", [True, False])
def test_the_parts_of_a_table_make_the_table_chunked_whole(
    caption: bool, context: bool
) -> None:
    # Caption 5 words, heading and the line under it 10, each row 6: four rows
    # per part. Context lines don't count.
    max_tokens = (15 if caption else 10) + 4 * 6
    parts = table_chunks(max_tokens=max_tokens, caption=caption, context=context)
    [whole] = table_chunks(max_tokens=1000, caption=caption, context=context)

    assert len(parts) == 3
    assert whole_table(parts) == whole


def test_a_table_in_one_chunk_stays_as_it_is() -> None:
    [whole] = table_chunks(max_tokens=1000, caption=True)

    assert whole_table([whole]) == whole
