"""Small Docling documents built in code, so parsing tests need no models.

Positions are given from the top of the page and stored the way Docling's PDF
pipeline stores them: items measured from the bottom-left, table cells from
the top-left.
"""

from docling_core.types.doc import (
    BoundingBox,
    ContentLayer,
    CoordOrigin,
    DocItemLabel,
    DoclingDocument,
    ProvenanceItem,
    Size,
    TableCell,
    TableData,
    TableItem,
)

PAGE_WIDTH = 595.0
PAGE_HEIGHT = 842.0
LEFT = 50.0
# Every table cell is this wide and high.
CELL_WIDTH = 100.0
CELL_HEIGHT = 20.0


def new_document(pages: int) -> DoclingDocument:
    doc = DoclingDocument(name="test")
    for number in range(1, pages + 1):
        doc.add_page(page_no=number, size=Size(width=PAGE_WIDTH, height=PAGE_HEIGHT))
    return doc


def from_bottom(top: float, height: float, width: float) -> BoundingBox:
    """A box `top` points below the top of the page, measured from the bottom-left."""
    return BoundingBox(
        l=LEFT,
        t=PAGE_HEIGHT - top,
        r=LEFT + width,
        b=PAGE_HEIGHT - top - height,
        coord_origin=CoordOrigin.BOTTOMLEFT,
    )


def add_text(
    doc: DoclingDocument,
    page: int,
    text: str,
    label: DocItemLabel = DocItemLabel.TEXT,
    top: float = 100.0,
    furniture: bool = False,
) -> None:
    """A line of text, 250 points wide and 12 high."""
    doc.add_text(
        label=label,
        text=text,
        prov=ProvenanceItem(
            page_no=page,
            bbox=from_bottom(top, height=12, width=250),
            charspan=(0, len(text)),
        ),
        content_layer=ContentLayer.FURNITURE if furniture else ContentLayer.BODY,
    )


def add_table(
    doc: DoclingDocument,
    page: int,
    rows: list[list[str]],
    top: float = 100.0,
    col_spans: dict[tuple[int, int], int] | None = None,
    cell_width: float = CELL_WIDTH,
    caption_above: str | None = None,
    header_rows: int = 0,
) -> TableItem:
    """A table with one cell per non-empty string; an empty string leaves the position empty.

    `col_spans` maps (row, column) to the number of columns that cell spans.
    The cells of the first `header_rows` rows are marked as column headings.
    `caption_above` is a line printed above the table that Docling pulled into
    the empty top-left cell: on its own line, 6 points above the first row.
    """
    spans = col_spans or {}
    cells = []
    if caption_above:
        cells.append(
            TableCell(
                text=caption_above,
                start_row_offset_idx=0,
                end_row_offset_idx=1,
                start_col_offset_idx=0,
                end_col_offset_idx=1,
                bbox=BoundingBox(
                    l=LEFT,
                    t=top - 16,
                    r=LEFT + cell_width,
                    b=top - 6,
                    coord_origin=CoordOrigin.TOPLEFT,
                ),
            )
        )
    for r, row in enumerate(rows):
        for c, text in enumerate(row):
            if not text:
                continue
            span = spans.get((r, c), 1)
            cells.append(
                TableCell(
                    text=text,
                    start_row_offset_idx=r,
                    end_row_offset_idx=r + 1,
                    start_col_offset_idx=c,
                    end_col_offset_idx=c + span,
                    col_span=span,
                    column_header=r < header_rows,
                    bbox=BoundingBox(
                        l=LEFT + cell_width * c,
                        t=top + CELL_HEIGHT * r,
                        r=LEFT + cell_width * (c + span),
                        b=top + CELL_HEIGHT * (r + 1),
                        coord_origin=CoordOrigin.TOPLEFT,
                    ),
                )
            )
    num_cols = len(rows[0])
    return doc.add_table(
        data=TableData(num_rows=len(rows), num_cols=num_cols, table_cells=cells),
        prov=ProvenanceItem(
            page_no=page,
            bbox=from_bottom(
                top, height=CELL_HEIGHT * len(rows), width=cell_width * num_cols
            ),
            charspan=(0, 0),
        ),
    )


def add_caption(doc: DoclingDocument, table: TableItem, text: str) -> None:
    """A caption under the table, attached the way Docling attaches one:
    as the table's child, and listed in its `captions`."""
    below = table.prov[0].bbox.b  # measured from the bottom
    caption = doc.add_text(
        label=DocItemLabel.CAPTION,
        text=text,
        prov=ProvenanceItem(
            page_no=table.prov[0].page_no,
            bbox=BoundingBox(
                l=LEFT,
                t=below - 2,
                r=LEFT + 250,
                b=below - 14,
                coord_origin=CoordOrigin.BOTTOMLEFT,
            ),
            charspan=(0, len(text)),
        ),
        parent=table,
    )
    table.captions.append(caption.get_ref())
