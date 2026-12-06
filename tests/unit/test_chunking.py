import asyncio
from collections.abc import Sequence
from typing import Literal

import pytest

from financial_rag.config import ChunkingSettings, ContextField
from financial_rag.ingestion.chunking import (
    Chunk,
    CountTokens,
    chunk_document,
    header_rows,
    tables_with_captions,
)
from financial_rag.ingestion.parsing.model import (
    Box,
    Cell,
    ParsedDocument,
    Table,
    TextBlock,
)

BOX = Box(left=0, top=0, right=1, bottom=1)


def block(
    text: str, label: str = "text", page: int = 1, furniture: bool = False
) -> TextBlock:
    return TextBlock(label=label, text=text, page=page, box=BOX, furniture=furniture)


def heading(text: str, page: int = 1) -> TextBlock:
    return block(text, label="section_header", page=page)


async def words(texts: Sequence[str]) -> list[int]:
    """One token per started 10 characters of each word; adds up like TEI's counts."""
    return [sum(-(-len(word) // 10) for word in text.split()) for text in texts]


def chunk(
    items: list[TextBlock | Table],
    limit: int = 100,
    count: CountTokens = words,
    max_tokens: int = 100,
    tables: Literal["whole", "rows"] = "whole",
    context: list[ContextField] | None = None,
    company: str | None = None,
    year: int | None = None,
) -> list[Chunk]:
    document = ParsedDocument(pages=[], items=items)
    settings = ChunkingSettings(
        text_tokens=limit, max_tokens=max_tokens, tables=tables, context=context or []
    )
    return asyncio.run(chunk_document(document, settings, count, company, year))


def texts(chunks: list[Chunk]) -> list[str]:
    return [chunk.text for chunk in chunks]


def test_page_headers_footers_and_empty_blocks_are_left_out() -> None:
    chunks = chunk(
        [
            block("Muster AG", label="page_header", furniture=True),
            block("Total assets rose."),
            block("  "),
            block("12", label="page_footer", furniture=True),
        ]
    )
    assert texts(chunks) == ["Total assets rose."]


def test_a_heading_starts_a_new_chunk() -> None:
    chunks = chunk(
        [heading("Leases"), block("We lease."), heading("Debt"), block("We borrow.")]
    )
    assert texts(chunks) == ["Leases\n\nWe lease.", "Debt\n\nWe borrow."]


def test_consecutive_headings_stay_together() -> None:
    chunks = chunk([heading("Notes"), heading("5. Leases"), block("We lease.")])
    assert texts(chunks) == ["Notes\n\n5. Leases\n\nWe lease."]


def test_blocks_fill_a_chunk_up_to_the_limit() -> None:
    chunks = chunk([heading("Leases"), block("a b"), block("c"), block("d e")], limit=4)
    # The heading isn't repeated in the section's next chunk.
    assert texts(chunks) == ["Leases\n\na b\n\nc", "d e"]


def test_a_long_block_is_split_at_sentence_ends() -> None:
    chunks = chunk([block("Intro"), block("One two. Three four! Five six?")], limit=4)
    assert texts(chunks) == ["Intro\n\nOne two.", "Three four! Five six?"]


def test_a_long_sentence_is_split_at_spaces() -> None:
    chunks = chunk([block("a b c d e")], limit=3)
    assert texts(chunks) == ["a b c", "d e"]


def test_a_word_over_the_limit_raises() -> None:
    with pytest.raises(ValueError, match="A word on page 3 has 6 tokens"):
        chunk([block("short " + "x" * 60, page=3)], limit=5)


def test_tables_do_not_end_a_chunk() -> None:
    table = Table(num_rows=1, num_cols=1, cells=[])
    chunks = chunk([block("Before."), table, block("(1) After.")])
    assert texts(chunks) == ["Before.\n\n(1) After."]


def test_pages_positions_and_kind() -> None:
    chunks = chunk(
        [heading("Leases", page=1), block("We lease.", page=2), heading("Debt", page=2)]
    )
    assert [chunk.model_dump(exclude={"text"}) for chunk in chunks] == [
        {
            "position": 0,
            "kind": "text",
            "page": 1,
            "page_to": 2,
            "table_index": None,
            "searchable": True,
            "context": "",
        },
        {
            "position": 1,
            "kind": "text",
            "page": 2,
            "page_to": 2,
            "table_index": None,
            "searchable": True,
            "context": "",
        },
    ]


def test_counts_that_do_not_add_up_raise() -> None:
    async def uneven(texts: Sequence[str]) -> list[int]:
        """Counts a blank line as 5 tokens, so joined blocks count more than their sum."""
        return [
            n + 5 * text.count("\n\n") for n, text in zip(await words(texts), texts)
        ]

    with pytest.raises(ValueError, match="didn't add up"):
        chunk([block("a b"), block("c d")], limit=4, count=uneven)


def header_cell(row: int, col: int, text: str, header: bool, row_span: int = 1) -> Cell:
    return Cell(
        row=row,
        col=col,
        row_span=row_span,
        col_span=1,
        text=text,
        page=1,
        box=None,
        header=header,
    )


def table_with(cells: list[Cell], num_rows: int = 8) -> Table:
    return Table(num_rows=num_rows, num_cols=3, cells=cells)


def test_header_rows_are_the_leading_flagged_rows() -> None:
    table = table_with(
        [
            header_cell(0, 1, "Year Ended December", header=True),
            header_cell(1, 0, "$ in millions", header=True),
            header_cell(1, 1, "2016", header=True),
            header_cell(2, 0, "Equity securities", header=False),
            # A flag further down doesn't extend the heading.
            header_cell(3, 1, "Total", header=True),
        ]
    )
    assert header_rows(table) == 2


def test_a_flagged_cell_without_text_does_not_count() -> None:
    table = table_with([header_cell(0, 0, " ", header=True)])
    assert header_rows(table) == 0


def test_a_heading_spanning_two_rows_counts_for_both() -> None:
    table = table_with(
        [
            header_cell(0, 0, "Segment", header=True, row_span=2),
            header_cell(2, 0, "Retail", header=False),
        ]
    )
    assert header_rows(table) == 2


def test_at_most_five_header_rows() -> None:
    table = table_with(
        [header_cell(row, 1, f"h{row}", header=True) for row in range(7)]
    )
    assert header_rows(table) == 5


def test_a_table_without_flags_has_no_header_rows() -> None:
    table = table_with([header_cell(0, 0, "Cash", header=False)])
    assert header_rows(table) == 0


def captions(items: list[TextBlock | Table]) -> list[str | None]:
    document = ParsedDocument(pages=[], items=items)
    return [
        None if caption is None else caption.text
        for caption, _ in tables_with_captions(document)
    ]


def a_table() -> Table:
    return Table(num_rows=1, num_cols=1, cells=[])


def test_a_table_takes_the_block_right_before_it_whatever_its_label() -> None:
    items: list[TextBlock | Table] = [
        block("in CHF", label="caption"),
        a_table(),
        block("The following table summarizes our leases (in thousands):"),
        a_table(),
        heading("Board of Directors"),
        a_table(),
    ]
    assert captions(items) == [
        "in CHF",
        "The following table summarizes our leases (in thousands):",
        "Board of Directors",
    ]


def test_page_headers_footers_and_empty_blocks_before_a_table_are_skipped() -> None:
    items: list[TextBlock | Table] = [
        block("Contractual obligations are as follows:", page=1),
        block("12", label="page_footer", page=1, furniture=True),
        block("Muster AG", label="page_header", page=2, furniture=True),
        block(" ", page=2),
        a_table(),
    ]
    assert captions(items) == ["Contractual obligations are as follows:"]


def test_a_table_after_a_table_or_at_the_start_has_no_caption() -> None:
    assert captions([a_table(), a_table()]) == [None, None]


def test_the_caption_also_stays_in_its_text_chunk() -> None:
    items: list[TextBlock | Table] = [heading("Leases"), block("in CHF"), a_table()]
    assert texts(chunk(items)) == ["Leases\n\nin CHF"]


def cell_at(
    row: int,
    col: int,
    text: str,
    header: bool = False,
    row_span: int = 1,
    col_span: int = 1,
    page: int = 1,
) -> Cell:
    return Cell(
        row=row,
        col=col,
        row_span=row_span,
        col_span=col_span,
        text=text,
        page=page,
        box=None,
        header=header,
    )


def grid_table(
    rows: list[list[str]], heading_rows: int = 0, pages: list[int] | None = None
) -> Table:
    """One cell per non-empty string; the first `heading_rows` rows are flagged.

    `pages` gives each row's page; all rows are on page 1 without it.
    """
    return Table(
        num_rows=len(rows),
        num_cols=len(rows[0]),
        cells=[
            cell_at(r, c, text, header=r < heading_rows, page=pages[r] if pages else 1)
            for r, row in enumerate(rows)
            for c, text in enumerate(row)
            if text
        ],
    )


def table_chunks(chunks: list[Chunk]) -> list[Chunk]:
    return [chunk for chunk in chunks if chunk.kind == "table"]


def test_a_table_that_fits_is_one_markdown_chunk_after_its_caption() -> None:
    rows = [["", "2024", "2023"], ["Cash", "100", "90"], ["Total", "100", "90"]]
    chunks = chunk([block("in CHF"), grid_table(rows, heading_rows=1)])

    assert [c.kind for c in chunks] == ["text", "table"]
    table = chunks[1]
    assert table.text == (
        "in CHF\n\n"
        "|  | 2024 | 2023 |\n"
        "| --- | --- | --- |\n"
        "| Cash | 100 | 90 |\n"
        "| Total | 100 | 90 |"
    )
    assert table.model_dump(exclude={"text"}) == {
        "position": 1,
        "kind": "table",
        "page": 1,
        "page_to": 1,
        "table_index": 0,
        "searchable": True,
        "context": "",
    }


def test_merged_headings_are_copied_and_heading_rows_flattened() -> None:
    table = Table(
        num_rows=3,
        num_cols=3,
        cells=[
            cell_at(0, 1, "Year Ended December", header=True, col_span=2),
            cell_at(1, 0, "$ in millions", header=True),
            cell_at(1, 1, "2016", header=True),
            cell_at(1, 2, "2015", header=True),
            cell_at(2, 0, "Equity securities"),
            cell_at(2, 1, "$2,573"),
            cell_at(2, 2, "$3,781"),
        ],
    )
    [chunk_] = chunk([table])
    assert chunk_.text == (
        "| $ in millions | Year Ended December 2016 | Year Ended December 2015 |\n"
        "| --- | --- | --- |\n"
        "| Equity securities | $2,573 | $3,781 |"
    )


def test_a_heading_spanning_two_rows_is_written_once() -> None:
    table = Table(
        num_rows=3,
        num_cols=2,
        cells=[
            cell_at(0, 0, "Segment", header=True, row_span=2),
            cell_at(0, 1, "2024", header=True),
            cell_at(1, 1, "USD", header=True),
            cell_at(2, 0, "Retail"),
            cell_at(2, 1, "5"),
        ],
    )
    [chunk_] = chunk([table])
    assert chunk_.text.splitlines()[0] == "| Segment | 2024 USD |"


def test_a_label_spanning_two_rows_is_copied_into_both() -> None:
    table = Table(
        num_rows=2,
        num_cols=2,
        cells=[
            cell_at(0, 0, "Leases", row_span=2),
            cell_at(0, 1, "5"),
            cell_at(1, 1, "6"),
        ],
    )
    [chunk_] = chunk([table])
    assert chunk_.text.splitlines()[2:] == ["| Leases | 5 |", "| Leases | 6 |"]


def test_a_table_without_heading_rows_gets_an_empty_heading_line() -> None:
    [chunk_] = chunk([grid_table([["Cash", "100"]])])
    assert chunk_.text == "|  |  |\n| --- | --- |\n| Cash | 100 |"


def test_pipes_are_escaped_and_line_breaks_become_spaces() -> None:
    [chunk_] = chunk([grid_table([["A|B", "two\nlines"]])])
    assert chunk_.text.splitlines()[2] == "| A\\|B | two lines |"


def test_rows_and_tables_without_text_are_left_out() -> None:
    rows = [["Cash", "100"], ["", ""], ["Total", "100"]]
    empty = Table(num_rows=1, num_cols=1, cells=[cell_at(0, 0, " ")])
    chunks = chunk([grid_table(rows), empty])
    assert [c.text.splitlines()[2:] for c in chunks] == [
        ["| Cash | 100 |", "| Total | 100 |"]
    ]
    # The empty table still has its number.
    assert chunk([empty, grid_table(rows)])[0].table_index == 1


def test_a_long_table_is_split_between_rows_and_each_part_repeats_its_top() -> None:
    # Caption 2 tokens, heading line 4 and the line below it 5, each row 5.
    rows = [["", "2024"], ["Cash", "100"], ["Bank", "200"], ["Total", "300"]]
    table = grid_table(rows, heading_rows=1, pages=[1, 1, 1, 2])
    parts = table_chunks(chunk([block("in CHF"), table], max_tokens=21))

    heading = "in CHF\n\n|  | 2024 |\n| --- | --- |\n"
    assert texts(parts) == [
        heading + "| Cash | 100 |\n| Bank | 200 |",
        heading + "| Total | 300 |",
    ]
    assert [(p.table_index, p.page, p.page_to) for p in parts] == [(0, 1, 1), (0, 2, 2)]


def test_a_row_that_does_not_fit_with_caption_and_heading_raises() -> None:
    rows = [["", "2024"], ["Cash", "100"], ["Long " * 8, "1"]]
    table = grid_table(rows, heading_rows=1, pages=[2, 2, 2])
    with pytest.raises(ValueError, match=r"Table 0 \(page 2\).*data row 2 need 23"):
        chunk([block("in CHF"), table], max_tokens=21)


def test_table_chunks_may_be_longer_than_text_chunks() -> None:
    rows = [["Cash", "100"], ["Bank", "200"]]
    [chunk_] = chunk([grid_table(rows)], limit=3, max_tokens=100)
    assert chunk_.kind == "table"


def test_text_and_tables_come_in_reading_order() -> None:
    first = grid_table([["Cash", "100"]])
    second = grid_table([["Loan", "50"]])
    chunks = chunk(
        [
            heading("Leases"),
            block("We lease:"),
            first,
            block("More text."),
            heading("Debt"),
            second,
        ]
    )
    # The text before and after the first table is one chunk, so it comes first.
    assert [(c.position, c.kind, c.table_index) for c in chunks] == [
        (0, "text", None),
        (1, "table", 0),
        (2, "text", None),
        (3, "table", 1),
    ]
    assert chunks[0].text == "Leases\n\nWe lease:\n\nMore text."
    assert chunks[3].text == "Debt\n\n|  |  |\n| --- | --- |\n| Loan | 50 |"


ROWS = [["", "2024"], ["Cash", "100"], ["Bank", "200"], ["Total", "300"]]


def test_row_mode_adds_a_chunk_per_data_row_after_the_table() -> None:
    table = grid_table(ROWS, heading_rows=1, pages=[1, 1, 1, 2])
    whole = table_chunks(chunk([block("in CHF"), table]))
    chunks = chunk([block("in CHF"), table, heading("Notes")], tables="rows")

    top = "in CHF\n\n|  | 2024 |\n| --- | --- |\n"
    assert [(c.position, c.kind, c.table_index, c.searchable) for c in chunks] == [
        (0, "text", None, True),
        (1, "table", 0, False),
        (2, "row", 0, True),
        (3, "row", 0, True),
        (4, "row", 0, True),
        (5, "text", None, True),
    ]
    # The table chunk is the one whole mode makes, only not searchable.
    assert chunks[1].text == whole[0].text
    assert texts(chunks[2:5]) == [
        top + "| Cash | 100 |",
        top + "| Bank | 200 |",
        top + "| Total | 300 |",
    ]
    assert [(c.page, c.page_to) for c in chunks[2:5]] == [(1, 1), (1, 1), (2, 2)]


def test_in_row_mode_every_part_of_a_long_table_is_not_searchable() -> None:
    table = grid_table(ROWS, heading_rows=1)
    chunks = chunk([block("in CHF"), table], max_tokens=21, tables="rows")
    assert [(c.kind, c.searchable) for c in chunks if c.kind != "text"] == [
        ("table", False),
        ("table", False),
        ("row", True),
        ("row", True),
        ("row", True),
    ]


def test_in_row_mode_a_table_without_data_rows_stays_searchable() -> None:
    table = grid_table([["", "2024"], ["", "CHF"]], heading_rows=2)
    [table_chunk] = chunk([table], tables="rows")
    assert (table_chunk.kind, table_chunk.searchable) == ("table", True)


def test_whole_mode_makes_no_row_chunks() -> None:
    chunks = chunk([grid_table(ROWS, heading_rows=1)])
    assert [(c.kind, c.searchable) for c in chunks] == [("table", True)]


ALL_FIELDS: list[ContextField] = ["company", "year", "heading"]


def test_context_lines_go_above_each_chunk() -> None:
    rows = [["", "2024"], ["Cash", "100"]]
    items = [heading("Leases"), block("We lease."), grid_table(rows, heading_rows=1)]
    chunks = chunk(items, context=ALL_FIELDS, company="3M Company", year=2018)

    lines = "Company: 3M Company\nYear: 2018\nSection: Leases"
    assert [c.context for c in chunks] == [lines, lines]
    assert texts(chunks) == [
        f"{lines}\n\nLeases\n\nWe lease.",
        f"{lines}\n\nWe lease.\n\n|  | 2024 |\n| --- | --- |\n| Cash | 100 |",
    ]


def test_only_fields_asked_for_and_with_a_value_are_written() -> None:
    items = [block("Before any heading.")]
    # No heading before the chunk, and no year.
    [no_year] = chunk(items, context=ALL_FIELDS, company="Visa Inc.")
    assert no_year.text == "Company: Visa Inc.\n\nBefore any heading."
    [year] = chunk(items, context=["year"], company="Visa Inc.", year=2008)
    assert year.context == "Year: 2008"
    [nothing] = chunk(items, context=["heading"])
    assert (nothing.context, nothing.text) == ("", "Before any heading.")


def test_the_lines_keep_their_order_whatever_the_settings_order() -> None:
    [first] = chunk(
        [heading("Debt"), block("We borrow.")],
        context=["heading", "company"],
        company="A",
    )
    assert first.context == "Company: A\nSection: Debt"


def test_the_heading_is_the_last_one_at_or_before_the_chunk() -> None:
    items = [
        block("Cover page."),
        heading("Leases"),
        block("a b"),
        block("c"),
        block("d e"),
        heading("Item 7.\nMD&A"),
        block("Up."),
    ]
    chunks = chunk(items, limit=4, context=["heading"])

    assert [c.text.removeprefix(c.context + "\n\n") for c in chunks] == [
        "Cover page.",
        "Leases\n\na b\n\nc",
        "d e",
        "Item 7.\nMD&A\n\nUp.",
    ]
    # A later chunk of a section gets its heading too; a heading is one line.
    assert [c.context for c in chunks] == [
        "",
        "Section: Leases",
        "Section: Leases",
        "Section: Item 7. MD&A",
    ]


def test_a_tables_parts_and_rows_get_the_tables_heading() -> None:
    rows = [["", "2024"], ["Cash", "100"], ["Bank", "200"], ["Total", "300"]]
    items = [
        heading("Debt"),
        block("in CHF"),
        grid_table(rows, heading_rows=1),
        heading("Equity"),
    ]
    # Two parts, as in the test of long tables, and a row chunk per data row.
    chunks = chunk(items, max_tokens=21, tables="rows", context=["heading"])

    tables = [c for c in chunks if c.kind != "text"]
    assert [c.kind for c in tables] == ["table", "table", "row", "row", "row"]
    assert {c.context for c in tables} == {"Section: Debt"}


def test_the_context_moves_no_chunk_boundary() -> None:
    # Counted, the lines would push every chunk over the limit of 4.
    items = [heading("Leases"), block("a b"), block("c"), block("d e")]
    plain = chunk(items, limit=4)
    with_context = chunk(
        items, limit=4, context=ALL_FIELDS, company="Longer Company Name", year=2018
    )

    assert all(c.context for c in with_context)
    assert [c.text.removeprefix(c.context + "\n\n") for c in with_context] == texts(
        plain
    )
    assert [c.model_dump(exclude={"text", "context"}) for c in with_context] == [
        c.model_dump(exclude={"text", "context"}) for c in plain
    ]
