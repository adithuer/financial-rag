"""Chunks from a parsed document: text grouped by heading, tables as Markdown.

Token counts come from the embedding model's tokenizer. Texts joined with
whitespace count as the sum of their counts (tests/integration/test_token_counts.py),
so each piece is counted once, and every chunk once more at the end.
"""

import re
from bisect import bisect_right
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel

from financial_rag.config import ChunkingSettings, ContextField
from financial_rag.ingestion.parsing.model import Cell, ParsedDocument, Table, TextBlock

# tei.count_tokens without its client: the tokens of each text, without the
# model's special tokens.
type CountTokens = Callable[[Sequence[str]], Awaitable[list[int]]]

# Docling's labels for headings.
HEADINGS = {"title", "section_header"}

# Whitespace after ".", "!" or "?". A false end, as in "U.S. Steel", only
# matters where a chunk happens to end.
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")

# A table never has more heading rows.
MAX_HEADER_ROWS = 5

# The lines chunking.context can write above a chunk, in this order.
_CONTEXT_LABELS: dict[ContextField, str] = {
    "company": "Company",
    "year": "Year",
    "heading": "Section",
}


class Chunk(BaseModel):
    """A chunk as the chunker makes it; step 15 stores it with its document."""

    position: int
    kind: Literal["text", "table", "row"]
    page: int
    page_to: int
    table_index: int | None
    searchable: bool
    # The lines chunking.context asks for, also at the start of `text`; empty
    # without them. chunk_document adds them last.
    context: str = ""
    text: str


@dataclass(frozen=True)
class _Piece:
    """A text block, or a part of one that is too long for a chunk."""

    text: str
    tokens: int
    page: int
    heading: bool
    # The first piece of its block; it follows the piece before after a blank line.
    first: bool
    # Its block's place in the document's body, for the reading order.
    order: int


@dataclass(frozen=True)
class _TableText:
    """A table's lines before it is split: every part repeats the caption and heading."""

    caption: str | None
    # The heading line and the line below it that Markdown needs.
    heading: str
    rows: list[str]
    # The pages of the caption and the heading rows, and of each row.
    heading_pages: set[int]
    row_pages: list[set[int]]


async def chunk_document(
    document: ParsedDocument,
    settings: ChunkingSettings,
    count: CountTokens,
    company: str | None = None,
    year: int | None = None,
) -> list[Chunk]:
    """The document's text and tables as chunks, in reading order.

    Text: page headers and footers are left out; every other text block is in
    exactly one chunk of at most `settings.text_tokens`. A heading starts a new
    chunk, unless the chunk holds only headings so far. Tables don't end a chunk.

    Tables: Markdown chunks of at most `settings.max_tokens`, each with the
    caption and the heading line. A longer table is split between rows; a row
    that doesn't fit with them raises ValueError. With `settings.tables` set to
    "rows", each data row also gets a chunk with the caption and the heading
    line, and only the rows are searchable.

    Context: the lines `settings.context` asks for go above each chunk's text
    after the limits are checked, so they don't move any chunk's boundaries.
    The heading is the last one at or before the chunk's first block; all parts
    and rows of a table get the table's.
    """
    body = _body(document)
    text = await _text_chunks(body, settings.text_tokens, count)
    tables = await _table_chunks(_tables(body), settings, count)
    # Sorted by their first item; the parts of one block or table keep their order.
    ordered = sorted(text + tables, key=lambda pair: pair[0])
    chunks = [
        chunk.model_copy(update={"position": position})
        for position, (_, chunk) in enumerate(ordered)
    ]
    await _check(chunks, settings, count)
    headings = _headings(body)
    return [
        _with_context(
            chunk,
            _context(settings.context, company, year, _heading_at(headings, order)),
        )
        for (order, _), chunk in zip(ordered, chunks, strict=True)
    ]


def _headings(body: list[TextBlock | Table]) -> list[tuple[int, str]]:
    """Each heading's place in the body, with its text on one line."""
    return [
        (order, " ".join(item.text.split()))
        for order, item in enumerate(body)
        if isinstance(item, TextBlock) and item.label in HEADINGS
    ]


def _heading_at(headings: list[tuple[int, str]], order: int) -> str | None:
    """The last heading at or before this place in the body."""
    i = bisect_right(headings, order, key=lambda heading: heading[0])
    return headings[i - 1][1] if i else None


def _context(
    fields: Sequence[ContextField],
    company: str | None,
    year: int | None,
    heading: str | None,
) -> str:
    """One line per field asked for that has a value, as "Company: 3M Company"."""
    values = {
        "company": company,
        "year": None if year is None else str(year),
        "heading": heading,
    }
    return "\n".join(
        f"{label}: {values[field]}"
        for field, label in _CONTEXT_LABELS.items()
        if field in fields and values[field]
    )


def _with_context(chunk: Chunk, context: str) -> Chunk:
    if not context:
        return chunk
    return chunk.model_copy(
        update={"context": context, "text": f"{context}\n\n{chunk.text}"}
    )


def tables_with_captions(
    document: ParsedDocument,
) -> list[tuple[TextBlock | None, Table]]:
    """Each table with the text block right before it: its caption, its title or
    the sentence that introduces it, which can state the table's unit.

    Page headers and footers in between are skipped. A table right after
    another table, or at the start, has none. The block stays in its text chunk.
    """
    return [(caption, table) for _, caption, table in _tables(_body(document))]


def _tables(body: list[TextBlock | Table]) -> list[tuple[int, TextBlock | None, Table]]:
    """Each table with its place in the body and the text block right before it."""
    return [
        (order, before if isinstance(before, TextBlock) else None, item)
        for order, (before, item) in enumerate(zip([None, *body], body))
        if isinstance(item, Table)
    ]


def _body(document: ParsedDocument) -> list[TextBlock | Table]:
    """The tables and the text blocks with text, without page headers and footers."""
    return [
        item
        for item in document.items
        if isinstance(item, Table) or (not item.furniture and item.text.strip())
    ]


async def _text_chunks(
    body: list[TextBlock | Table], limit: int, count: CountTokens
) -> list[tuple[int, Chunk]]:
    """The text chunks, each with its first block's place in the body.

    Positions are set once text and tables are in reading order.
    """
    blocks = [
        (order, item) for order, item in enumerate(body) if isinstance(item, TextBlock)
    ]
    return [
        (
            group[0].order,
            Chunk(
                position=0,
                kind="text",
                page=min(piece.page for piece in group),
                page_to=max(piece.page for piece in group),
                table_index=None,
                searchable=True,
                text=_join(group),
            ),
        )
        for group in _pack(await _pieces(blocks, limit, count), limit)
    ]


async def _pieces(
    blocks: list[tuple[int, TextBlock]], limit: int, count: CountTokens
) -> list[_Piece]:
    """The blocks as pieces of at most `limit` tokens.

    A longer block is split into sentences, a longer sentence into words; a
    longer word raises ValueError.
    """
    texts = [block.text.strip() for _, block in blocks]
    parts = [
        [(text, tokens)] for text, tokens in zip(texts, await count(texts), strict=True)
    ]
    for split in (_sentences, str.split):
        parts = await _split_long(parts, limit, split, count)
    pieces = []
    for (order, block), block_parts in zip(blocks, parts, strict=True):
        for i, (text, tokens) in enumerate(block_parts):
            if tokens > limit:
                raise ValueError(
                    f"A word on page {block.page} has {tokens} tokens, more than "
                    f"chunking.text_tokens ({limit}): {text[:50]!r}"
                )
            heading = block.label in HEADINGS
            pieces.append(
                _Piece(text, tokens, block.page, heading, first=i == 0, order=order)
            )
    return pieces


async def _split_long(
    parts: list[list[tuple[str, int]]],
    limit: int,
    split: Callable[[str], list[str]],
    count: CountTokens,
) -> list[list[tuple[str, int]]]:
    """Split each part of more than `limit` tokens with `split`, and count the new parts."""
    split_up = [split(text) for block in parts for text, n in block if n > limit]
    counts = iter(await count([text for texts in split_up for text in texts]))
    replacements = iter(
        [[(text, next(counts)) for text in texts] for texts in split_up]
    )
    return [
        [
            new
            for text, n in block
            for new in (next(replacements) if n > limit else [(text, n)])
        ]
        for block in parts
    ]


def _sentences(text: str) -> list[str]:
    return [sentence for sentence in _SENTENCE_END.split(text) if sentence]


def _pack(pieces: list[_Piece], limit: int) -> list[list[_Piece]]:
    """Group the pieces in order; a heading after other text, or a piece that
    doesn't fit, starts the next group."""
    groups: list[list[_Piece]] = []
    group: list[_Piece] = []
    tokens = 0
    for piece in pieces:
        after_text = any(not other.heading for other in group)
        if group and ((piece.heading and after_text) or tokens + piece.tokens > limit):
            groups.append(group)
            group, tokens = [], 0
        group.append(piece)
        tokens += piece.tokens
    if group:
        groups.append(group)
    return groups


def _join(group: list[_Piece]) -> str:
    """Blocks are separated by a blank line, the parts of a split block by a space."""
    text = group[0].text
    for piece in group[1:]:
        text += ("\n\n" if piece.first else " ") + piece.text
    return text


async def _table_chunks(
    tables: list[tuple[int, TextBlock | None, Table]],
    settings: ChunkingSettings,
    count: CountTokens,
) -> list[tuple[int, Chunk]]:
    """The table chunks, each with its table's place in the body; in row mode,
    the table's row chunks follow its own.

    `table_index` counts every table, so a table without text leaves a gap. A
    table without data rows stays searchable in row mode, or nothing would find it.
    """
    limit = settings.max_tokens
    texts = [_table_text(caption, table) for _, caption, table in tables]
    # Every caption, heading and row of the document, counted in one go.
    pieces = [
        piece
        for text in texts
        if text is not None
        for piece in ([text.caption] if text.caption else [])
        + [text.heading, *text.rows]
    ]
    counts = iter(await count(pieces))
    chunks = []
    for table_index, ((order, _, table), text) in enumerate(
        zip(tables, texts, strict=True)
    ):
        if text is None:
            continue
        repeated = (next(counts) if text.caption else 0) + next(counts)
        rows = [next(counts) for _ in text.rows]
        by_rows = settings.tables == "rows" and bool(text.rows)
        for part, row_indexes in enumerate(
            _split_rows(repeated, rows, limit, table, table_index)
        ):
            pages = set().union(*(text.row_pages[i] for i in row_indexes))
            if part == 0:
                pages |= text.heading_pages
            chunks.append(
                (
                    order,
                    Chunk(
                        position=0,
                        kind="table",
                        page=min(pages),
                        page_to=max(pages),
                        table_index=table_index,
                        searchable=not by_rows,
                        text=_table_part(text, row_indexes),
                    ),
                )
            )
        if by_rows:
            # Each fits: _split_rows checked caption, heading and every row.
            for i, pages in enumerate(text.row_pages):
                chunks.append(
                    (
                        order,
                        Chunk(
                            position=0,
                            kind="row",
                            page=min(pages),
                            page_to=max(pages),
                            table_index=table_index,
                            searchable=True,
                            text=_table_part(text, [i]),
                        ),
                    )
                )
    return chunks


def _split_rows(
    repeated: int, rows: list[int], limit: int, table: Table, table_index: int
) -> list[list[int]]:
    """The row indexes of each part: as many rows as fit next to the repeated lines.

    Raises ValueError if the caption and heading, or they and one row, don't fit.
    """
    where = f"Table {table_index} (page {min(cell.page for cell in table.cells)})"
    if repeated > limit:
        raise ValueError(
            f"{where}: its caption and heading need {repeated} tokens, "
            f"more than chunking.max_tokens ({limit})"
        )
    parts: list[list[int]] = [[]]
    tokens = repeated
    for i, row in enumerate(rows):
        if repeated + row > limit:
            raise ValueError(
                f"{where}: its caption, heading and data row {i + 1} need "
                f"{repeated + row} tokens, more than chunking.max_tokens ({limit})"
            )
        if parts[-1] and tokens + row > limit:
            parts.append([])
            tokens = repeated
        parts[-1].append(i)
        tokens += row
    return parts


def _table_text(caption: TextBlock | None, table: Table) -> _TableText | None:
    """The table's caption, heading and data rows as Markdown; None without any text.

    A cell spanning rows or columns is copied into every position it covers.
    The heading rows become one line: each column's texts from top to bottom,
    a text repeated below itself written once. Rows without text are left out.
    """
    if not any(cell.text.strip() for cell in table.cells):
        return None
    grid = _grid(table)
    texts = [[_cell_text(cell) for cell in row] for row in grid]
    heading_count = header_rows(table)
    columns = []
    for col in range(table.num_cols):
        column: list[str] = []
        for row in texts[:heading_count]:
            if row[col] and (not column or column[-1] != row[col]):
                column.append(row[col])
        columns.append(" ".join(column))
    heading_pages = {
        cell.page for row in grid[:heading_count] for cell in row if cell is not None
    }
    if caption is not None:
        heading_pages.add(caption.page)
    data = [
        (texts[r], {cell.page for cell in grid[r] if cell is not None})
        for r in range(heading_count, table.num_rows)
        if any(texts[r])
    ]
    return _TableText(
        caption=caption.text.strip() if caption else None,
        heading=_line(columns) + "\n" + _line(["---"] * table.num_cols),
        rows=[_line(row) for row, _ in data],
        heading_pages=heading_pages,
        row_pages=[pages for _, pages in data],
    )


def _grid(table: Table) -> list[list[Cell | None]]:
    """The cell at each position; a spanning cell fills every position it covers."""
    grid: list[list[Cell | None]] = [
        [None] * table.num_cols for _ in range(table.num_rows)
    ]
    for cell in table.cells:
        for row in range(cell.row, min(cell.row + cell.row_span, table.num_rows)):
            for col in range(cell.col, min(cell.col + cell.col_span, table.num_cols)):
                grid[row][col] = cell
    return grid


def _cell_text(cell: Cell | None) -> str:
    """The cell's text on one line, with | escaped for Markdown."""
    return "" if cell is None else " ".join(cell.text.split()).replace("|", "\\|")


def _line(cells: list[str]) -> str:
    return "| " + " | ".join(cells) + " |"


def _table_part(text: _TableText, row_indexes: list[int]) -> str:
    """Caption, a blank line, the heading line and the part's rows."""
    lines = [text.heading, *(text.rows[i] for i in row_indexes)]
    table = "\n".join(lines)
    return f"{text.caption}\n\n{table}" if text.caption else table


async def _check(
    chunks: list[Chunk], settings: ChunkingSettings, count: CountTokens
) -> None:
    """Count every chunk once more, so none is over the limit even if counts don't add up."""
    for chunk, tokens in zip(
        chunks, await count([c.text for c in chunks]), strict=True
    ):
        limit = settings.text_tokens if chunk.kind == "text" else settings.max_tokens
        if tokens > limit:
            raise ValueError(
                f"Chunk {chunk.position} (page {chunk.page}) has {tokens} tokens, "
                f"more than {limit}: the counts of its parts didn't add up"
            )


def header_rows(table: Table) -> int:
    """The number of leading rows with a cell Docling marks as a column heading.

    A heading cell without text doesn't count; one spanning rows counts for each.
    """
    headed = {
        row
        for cell in table.cells
        if cell.header and cell.text.strip()
        for row in range(cell.row, cell.row + cell.row_span)
    }
    count = 0
    while count < min(MAX_HEADER_ROWS, table.num_rows) and count in headed:
        count += 1
    return count
