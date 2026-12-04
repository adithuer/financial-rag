"""to_parsed_document on Docling documents built in code."""

from docling_core.types.doc import DocItemLabel
from docling_docs import PAGE_HEIGHT, PAGE_WIDTH, add_table, add_text, new_document

from financial_rag.ingestion.parsing.model import Box, Cell, Page, Table, TextBlock
from financial_rag.ingestion.parsing.parser import to_parsed_document


def kinds(items: list[TextBlock | Table]) -> list[str]:
    return [type(item).__name__ for item in items]


def test_pages_keep_number_and_size() -> None:
    parsed = to_parsed_document(new_document(pages=2))

    assert parsed.pages == [
        Page(number=1, width=PAGE_WIDTH, height=PAGE_HEIGHT),
        Page(number=2, width=PAGE_WIDTH, height=PAGE_HEIGHT),
    ]


def test_text_blocks_come_in_reading_order_with_the_furniture() -> None:
    doc = new_document(pages=2)
    add_text(doc, 1, "Muster AG", DocItemLabel.PAGE_HEADER, top=20, furniture=True)
    add_text(doc, 1, "Bilanz per 31.12.2024", DocItemLabel.SECTION_HEADER, top=60)
    add_text(doc, 2, "Seite 2 von 2", DocItemLabel.PAGE_FOOTER, top=800, furniture=True)

    items = to_parsed_document(doc).items

    assert [
        (block.label, block.text, block.page, block.furniture)
        for block in items
        if isinstance(block, TextBlock)
    ] == [
        ("page_header", "Muster AG", 1, True),
        ("section_header", "Bilanz per 31.12.2024", 1, False),
        ("page_footer", "Seite 2 von 2", 2, True),
    ]
    assert kinds(items) == ["TextBlock"] * 3


def test_text_box_is_measured_from_the_top_left() -> None:
    doc = new_document(pages=1)
    # Docling stores this box from the bottom: from 742 down to 730.
    add_text(doc, 1, "Bilanz", top=100)

    [block] = to_parsed_document(doc).items

    assert isinstance(block, TextBlock)
    assert block.box == Box(left=50, top=100, right=300, bottom=112)


def test_table_cells_keep_text_position_page_and_header_flag() -> None:
    doc = new_document(pages=1)
    rows = [["in CHF", "2024"], ["Flüssige Mittel", "1'200"]]
    add_table(doc, 1, rows, top=100, header_rows=1)

    [table] = to_parsed_document(doc).items

    def cell(row: int, col: int, text: str) -> Cell:
        box = Box(
            left=50 + 100 * col,
            top=100 + 20 * row,
            right=150 + 100 * col,
            bottom=120 + 20 * row,
        )
        return Cell(
            row=row,
            col=col,
            row_span=1,
            col_span=1,
            text=text,
            page=1,
            box=box,
            header=row == 0,
        )

    assert table == Table(
        num_rows=2,
        num_cols=2,
        cells=[
            cell(0, 0, "in CHF"),
            cell(0, 1, "2024"),
            cell(1, 0, "Flüssige Mittel"),
            cell(1, 1, "1'200"),
        ],
    )


def test_table_split_over_two_pages_becomes_one_table() -> None:
    doc = new_document(pages=2)
    add_text(doc, 1, "Bilanz", DocItemLabel.SECTION_HEADER, top=60)
    header = ["", "2024"]
    add_table(doc, 1, [header, ["Aktiven", ""], ["Kasse", "100"]], top=700)
    add_text(doc, 1, "Seite 1", DocItemLabel.PAGE_FOOTER, top=800, furniture=True)
    add_table(doc, 2, [header, ["Total Aktiven", "100"]], top=60)
    add_text(doc, 2, "Der Anhang ist Bestandteil der Jahresrechnung.", top=200)

    items = to_parsed_document(doc).items

    # The merged table sits where its first part was.
    assert kinds(items) == ["TextBlock", "Table", "TextBlock", "TextBlock"]
    table = items[1]
    assert isinstance(table, Table)
    assert (table.num_rows, table.num_cols) == (4, 2)
    # Page 2's repeated header row is left out, its other rows follow on.
    assert [(c.row, c.col, c.text, c.page) for c in table.cells] == [
        (0, 1, "2024", 1),
        (1, 0, "Aktiven", 1),
        (2, 0, "Kasse", 1),
        (2, 1, "100", 1),
        (3, 0, "Total Aktiven", 2),
        (3, 1, "100", 2),
    ]


def test_tables_with_text_between_stay_apart() -> None:
    doc = new_document(pages=2)
    add_table(doc, 1, [["Aktiven", "2024"], ["Kasse", "100"]], top=700)
    add_text(doc, 2, "Passiven", DocItemLabel.SECTION_HEADER, top=60)
    add_table(doc, 2, [["Passiven", "2024"], ["Eigenkapital", "100"]], top=100)

    items = to_parsed_document(doc).items

    assert kinds(items) == ["Table", "TextBlock", "Table"]
    assert [item.num_rows for item in items if isinstance(item, Table)] == [2, 2]


def test_caption_pulled_into_the_table_comes_before_it() -> None:
    doc = new_document(pages=1)
    add_table(doc, 1, [["", "2024"], ["Kasse", "100"]], caption_above="in CHF")

    items = to_parsed_document(doc).items

    assert kinds(items) == ["TextBlock", "Table"]
    caption, table = items
    assert caption == TextBlock(
        label="caption",
        text="in CHF",
        page=1,
        box=Box(left=50, top=84, right=150, bottom=94),
        furniture=False,
    )
    assert isinstance(table, Table)
    assert [cell.text for cell in table.cells] == ["2024", "Kasse", "100"]


def test_caption_only_above_page_1_does_not_keep_the_repeated_header() -> None:
    # de_two_pages: page 2 repeats the header row, but not the unit line
    # printed above the table on page 1.
    doc = new_document(pages=2)
    header = ["", "2024"]
    add_table(doc, 1, [header, ["Kasse", "100"]], top=700, caption_above="TCHF")
    add_table(doc, 2, [header, ["Bank", "200"]], top=60)

    items = to_parsed_document(doc).items

    assert kinds(items) == ["TextBlock", "Table"]
    table = items[1]
    assert isinstance(table, Table)
    assert table.num_rows == 3
    assert [(c.row, c.text) for c in table.cells] == [
        (0, "2024"),
        (1, "Kasse"),
        (1, "100"),
        (2, "Bank"),
        (2, "200"),
    ]


def test_converting_twice_gives_the_same_result() -> None:
    # Taking a caption out of a table must not change Docling's document.
    doc = new_document(pages=1)
    add_table(doc, 1, [["", "2024"], ["Kasse", "100"]], caption_above="in CHF")

    assert to_parsed_document(doc) == to_parsed_document(doc)


def test_spanning_cell_keeps_its_span() -> None:
    doc = new_document(pages=1)
    rows = [["", "31.12.2024", ""], ["", "CHF", "%"], ["Kasse", "100", "5"]]
    add_table(doc, 1, rows, col_spans={(0, 1): 2})

    [table] = to_parsed_document(doc).items

    assert isinstance(table, Table)
    [heading] = [cell for cell in table.cells if cell.text == "31.12.2024"]
    assert (heading.row, heading.col, heading.row_span, heading.col_span) == (
        0,
        1,
        1,
        2,
    )
    assert heading.box == Box(left=150, top=100, right=350, bottom=120)
