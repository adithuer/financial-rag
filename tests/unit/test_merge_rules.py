"""The rules that decide whether a table continues on the next page.

Each test builds a Docling document in code and counts the tables, and their
rows, that TableExtractor.extract returns.
"""

import pytest
from docling_core.types.doc import DocItemLabel, DoclingDocument
from docling_docs import add_caption, add_table, add_text, new_document

from financial_rag.ingestion.parsing.parser import TableExtractor

HEADER = ["", "2024"]
FIRST = [HEADER, ["Kasse", "100"]]
SECOND = [HEADER, ["Bank", "200"]]
# One table: the header, Kasse and Bank; page 2's repeated header left out.
MERGED = [3]
APART = [2, 2]


def row_counts(
    doc: DoclingDocument, extractor: TableExtractor | None = None
) -> list[int]:
    """The number of rows of each table after merging."""
    tables = (extractor or TableExtractor()).extract(doc)
    return [table.num_rows for table in tables.values()]


def two_pages() -> DoclingDocument:
    """FIRST at the bottom of page 1, SECOND at the top of page 2."""
    doc = new_document(pages=2)
    add_table(doc, 1, FIRST, top=700)
    add_table(doc, 2, SECOND, top=60)
    return doc


def test_table_at_the_bottom_continues_at_the_top_of_the_next_page() -> None:
    assert row_counts(two_pages()) == MERGED


# Rule 1: last table on one page and first table on the next.


def test_tables_two_pages_apart_stay_apart() -> None:
    doc = new_document(pages=3)
    add_table(doc, 1, FIRST, top=700)
    add_table(doc, 3, SECOND, top=60)

    assert row_counts(doc) == APART


def test_tables_on_the_same_page_stay_apart() -> None:
    doc = new_document(pages=1)
    add_table(doc, 1, FIRST, top=100)
    add_table(doc, 1, SECOND, top=400)

    assert row_counts(doc) == APART


# Rule 2: widths differ by less than 10%.


@pytest.mark.parametrize(("check_width", "expected"), [(True, APART), (False, MERGED)])
def test_tables_of_different_width_stay_apart_unless_unchecked(
    check_width: bool, expected: list[int]
) -> None:
    doc = new_document(pages=2)
    add_table(doc, 1, FIRST, top=700)  # 200 points wide
    add_table(doc, 2, SECOND, top=60, cell_width=130)  # 260 points: 30% wider

    assert row_counts(doc, TableExtractor(check_width=check_width)) == expected


# Rule 3: only page footers and footnotes after the first part, only page
# headers before the second. Page headers and footers are on the furniture
# layer, which the rule never sees; test_parsed_document covers them.


def test_paragraph_after_the_first_part_keeps_the_tables_apart() -> None:
    doc = new_document(pages=2)
    add_table(doc, 1, FIRST, top=700)
    add_text(doc, 1, "Die Bilanz wurde am 15. März genehmigt.", top=760)
    add_table(doc, 2, SECOND, top=60)

    assert row_counts(doc) == APART


def test_footnote_after_the_first_part_is_allowed() -> None:
    doc = new_document(pages=2)
    add_table(doc, 1, FIRST, top=700)
    add_text(doc, 1, "1) Siehe Anhang", DocItemLabel.FOOTNOTE, top=780)
    add_table(doc, 2, SECOND, top=60)

    assert row_counts(doc) == MERGED


def test_caption_of_the_first_part_is_allowed() -> None:
    doc = new_document(pages=2)
    first = add_table(doc, 1, FIRST, top=700)
    add_caption(doc, first, "Bilanz")
    add_table(doc, 2, SECOND, top=60)

    assert row_counts(doc) == MERGED


def test_caption_on_the_second_part_starts_a_new_table() -> None:
    doc = new_document(pages=2)
    add_table(doc, 1, FIRST, top=700)
    second = add_table(doc, 2, SECOND, top=60)
    add_caption(doc, second, "Passiven")

    assert row_counts(doc) == APART


# Rule 4: same column count, or the same cell count in the rows at the page
# break. The width check is off, because a different column count also makes
# a different width here.

NO_WIDTH_CHECK = TableExtractor(check_width=False)


def test_different_column_count_keeps_the_tables_apart() -> None:
    doc = new_document(pages=2)
    add_table(doc, 1, [["", "2024", "2023"], ["Kasse", "100", "90"]], top=700)
    add_table(doc, 2, [["Bank", "200"]], top=60)

    assert row_counts(doc, NO_WIDTH_CHECK) == [2, 1]


def test_same_cell_count_at_the_break_joins_different_column_counts() -> None:
    doc = new_document(pages=2)
    # The last row of page 1 has two cells; its total spans two columns.
    first = [["", "2024", "2023"], ["Total", "300", ""]]
    add_table(doc, 1, first, top=700, col_spans={(1, 1): 2})
    add_table(doc, 2, [["Bank", "200"]], top=60)

    assert row_counts(doc, NO_WIDTH_CHECK) == [3]


# Rule 5 (off by default): the first part ends low on its page, the second
# starts high on its page.


@pytest.mark.parametrize(
    ("check_position", "first_top", "expected"),
    [
        (True, 700, MERGED),  # ends at 740 of 842 points: below 80%
        (True, 100, APART),  # ends at 140 of 842 points
        (False, 100, MERGED),
    ],
)
def test_position_on_the_page_is_checked_only_when_asked(
    check_position: bool, first_top: float, expected: list[int]
) -> None:
    doc = new_document(pages=2)
    add_table(doc, 1, FIRST, top=first_top)
    add_table(doc, 2, SECOND, top=60)

    extractor = TableExtractor(check_position=check_position)
    assert row_counts(doc, extractor) == expected


# Repeated header rows on the next page. An identical one is left out (see
# MERGED); test_parsed_document covers one that differs by a pulled-in caption.


def test_blank_first_row_on_the_next_page_is_kept() -> None:
    doc = new_document(pages=2)
    add_table(doc, 1, FIRST, top=700)
    add_table(doc, 2, [["", ""], ["Bank", "200"]], top=60)

    assert row_counts(doc) == [4]
