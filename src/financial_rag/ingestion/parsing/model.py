"""What the parser hands to the rest of the pipeline; no Docling types in here.

Page numbers start at 1. Boxes are in PDF points, measured from the top-left
corner of their page.
"""

from pydantic import BaseModel


class Box(BaseModel):
    left: float
    top: float
    right: float
    bottom: float


class Page(BaseModel):
    number: int
    width: float
    height: float


class TextBlock(BaseModel):
    # Docling's label, for example "title", "section_header", "text",
    # "page_header", "page_footer", "caption" or "footnote".
    label: str
    text: str
    page: int
    box: Box
    # On the page header or footer layer, which can hold the letterhead.
    furniture: bool


class Cell(BaseModel):
    row: int
    col: int
    row_span: int
    col_span: int
    text: str
    page: int
    # Docling allows a cell without one.
    box: Box | None
    # Docling marks it as a column heading (its column_header flag).
    header: bool


class Table(BaseModel):
    """One table, merged from its parts if it continues across pages.

    Its heading rows are the leading rows with a cell Docling marks as a column
    heading. Empty positions have no cell.
    """

    num_rows: int
    num_cols: int
    cells: list[Cell]


class ParsedDocument(BaseModel):
    pages: list[Page]
    # In reading order; a merged table sits where its first part was.
    items: list[TextBlock | Table]
