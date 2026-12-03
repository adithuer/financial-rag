"""Parser evaluation: our tables as HTML, scored with ParseBench's table metric,
FinQA's numbers looked up in our tables, and merges at labelled page breaks."""

import html
import re
from collections import Counter
from importlib.metadata import version
from itertools import product
from pathlib import Path
from statistics import mean
from typing import Literal

import pypdfium2  # type: ignore[import-untyped]  # ships no type information
from docling.exceptions import ConversionError
from parse_bench.evaluation.metrics.parse.table_next import table_next_metrics
from parse_bench.test_cases.loader import load_test_case
from parse_bench.test_cases.schema import ParseTestCase
from pydantic import BaseModel

from financial_rag.evaluation.benchmarks import (
    FINQA,
    HF_DATASETS,
    PAGE_BREAKS,
    FinqaPage,
    PageBreak,
    TablePage,
)
from financial_rag.ingestion.parsing.model import ParsedDocument, Table
from financial_rag.ingestion.parsing.parser import Parser
from financial_rag.numbers import parse_number

SUBSETS = ("tables", "financial_tables")


class PageResult(BaseModel):
    """One ParseBench-2 page as the parser read it."""

    id: str
    subset: Literal["tables", "financial_tables"]
    # table_next, from 0 to 1.
    score: float
    # The PDF holds at least one character; without, only OCR can read it.
    has_text: bool
    # Docling failed on it; scored as empty output, as ParseBench does.
    failed: bool


class FinqaPageResult(BaseModel):
    """One FinQA page: whether the numbers of its table are where ours has them."""

    id: str
    # The numbers compared, and those at the same row label and column in ours.
    numbers: int
    in_place: int
    # Compared numbers whose row label none of our rows has.
    row_not_found: int
    # Numbers in a FinQA row shorter than its table: FinQA left out the empty
    # cells of a spanning cell, so their columns are unknown.
    not_compared: int
    # Docling failed on it; compared as a page without tables.
    failed: bool


class BreakResult(BaseModel):
    """A labelled page break: whether the parser merged the tables on both sides."""

    pdf: str
    page: int
    # The label and its reason.
    continues: bool
    reason: str
    merged: bool
    # Docling failed on the PDF; counted as not merged.
    failed: bool


def table_html(table: Table) -> str:
    """The table as an HTML table, one <tr> per row.

    A position without a cell becomes an empty <td>; left out, it would move the
    cells after it one column to the left. A position that a span covers gets none.
    """
    starts = {(cell.row, cell.col): cell for cell in table.cells}
    covered = {
        position
        for cell in table.cells
        for position in product(
            range(cell.row, cell.row + cell.row_span),
            range(cell.col, cell.col + cell.col_span),
        )
    }
    rows = []
    for row in range(table.num_rows):
        tds = []
        for col in range(table.num_cols):
            cell = starts.get((row, col))
            if cell is None:
                if (row, col) not in covered:
                    tds.append("<td></td>")
                continue
            spans = ""
            if cell.row_span > 1:
                spans += f' rowspan="{cell.row_span}"'
            if cell.col_span > 1:
                spans += f' colspan="{cell.col_span}"'
            tds.append(f"<td{spans}>{html.escape(cell.text)}</td>")
        rows.append(f"<tr>{''.join(tds)}</tr>")
    return "<table>\n" + "\n".join(rows) + "\n</table>"


def tables_markdown(document: ParsedDocument) -> str:
    """Every table of the document in reading order; table_next reads nothing else."""
    return "\n\n".join(
        table_html(item) for item in document.items if isinstance(item, Table)
    )


def score_tables(pdf: Path, test_json: Path, markdown: str) -> float | None:
    """ParseBench's table_next for one page, with the arguments its runner passes.

    None when the expected page has no table, so table_next gives no score.
    """
    case = load_test_case(pdf, test_json)
    if not isinstance(case, ParseTestCase):
        raise TypeError(f"Not a ParseBench parse test: {test_json}")
    metrics = table_next_metrics(
        case.expected_markdown,
        markdown,
        max_top_title_rows=case.max_top_title_rows,
        allow_splitting_ambiguous_merged_tables=(
            case.allow_splitting_ambiguous_merged_tables
        ),
        trm_unsupported=case.trm_unsupported,
        allow_merged_sub_rows=case.allow_merged_sub_rows,
    )
    # The score first, then its content and row-order parts.
    return metrics[0].value if metrics else None


def has_text(pdf: Path) -> bool:
    """Whether any page of the PDF holds a character in its text layer."""
    document = pypdfium2.PdfDocument(pdf)
    try:
        return any(page.get_textpage().count_chars() > 0 for page in document)
    finally:
        document.close()


def evaluate_page(parser: Parser, root: Path, page: TablePage) -> PageResult:
    """Parse one page (Docling's output is cached) and score its tables."""
    pdf, test_json = root / page.pdf, root / page.test_json
    try:
        markdown = tables_markdown(parser.parse(pdf.read_bytes()))
        failed = False
    except ConversionError:
        markdown, failed = "", True
    score = score_tables(pdf, test_json, markdown)
    if score is None:
        raise ValueError(f"No expected table in {test_json}")
    return PageResult(
        id=page.id,
        subset=page.subset,
        score=score,
        has_text=has_text(pdf),
        failed=failed,
    )


def row_label(text: str) -> str:
    """A row label as compared: lowercase letters and digits only.

    Drops what differs between FinQA's text and ours: spaces ("PricePaid"),
    punctuation, dot leaders, and the � Docling reads for some of them.
    """
    return re.sub(r"[^a-z0-9]", "", text.lower())


def table_rows(table: Table) -> list[list[str]]:
    """The table's text as rows of num_cols cells; a cell sits at its first position."""
    rows = [[""] * table.num_cols for _ in range(table.num_rows)]
    for cell in table.cells:
        rows[cell.row][cell.col] = cell.text
    return rows


def values_in_place(
    page: FinqaPage, tables: list[Table], failed: bool = False
) -> FinqaPageResult:
    """Each number in FinQA's table, looked up in ours by row label and column.

    The k-th FinQA row with a label is matched with the k-th row with that label
    across our tables, in reading order. A number is in place if our cell in the
    same column of that row is the same number.
    """
    ours: dict[str, list[list[str]]] = {}
    for table in tables:
        for cells in table_rows(table):
            ours.setdefault(row_label(cells[0]), []).append(cells)
    width = max(len(row) for row in page.table)
    seen: Counter[str] = Counter()
    numbers = in_place = row_not_found = not_compared = 0
    for row in page.table:
        label = row_label(row[0])
        matches = ours.get(label, [])
        mine = matches[seen[label]] if seen[label] < len(matches) else None
        seen[label] += 1
        for col, text in enumerate(row[1:], start=1):
            number = parse_number(text)
            if number is None:
                continue
            if len(row) < width:
                not_compared += 1
                continue
            numbers += 1
            if mine is None:
                row_not_found += 1
            elif col < len(mine) and parse_number(mine[col]) == number:
                in_place += 1
    return FinqaPageResult(
        id=page.id,
        numbers=numbers,
        in_place=in_place,
        row_not_found=row_not_found,
        not_compared=not_compared,
        failed=failed,
    )


def evaluate_finqa_page(parser: Parser, root: Path, page: FinqaPage) -> FinqaPageResult:
    """Parse one FinQA page (Docling's output is cached) and compare its values."""
    try:
        document = parser.parse((root / page.pdf).read_bytes())
    except ConversionError:
        return values_in_place(page, [], failed=True)
    tables = [item for item in document.items if isinstance(item, Table)]
    return values_in_place(page, tables)


def merged_across(document: ParsedDocument, page: int) -> bool:
    """Whether a table has cells on both the page and the next: the parser merged
    the last table on the page with the first on the next."""
    return any(
        {page, page + 1} <= {cell.page for cell in item.cells}
        for item in document.items
        if isinstance(item, Table)
    )


def evaluate_break(parser: Parser, root: Path, page_break: PageBreak) -> BreakResult:
    """Parse the PDF (Docling's output is cached) and see whether it merged there."""
    try:
        document = parser.parse((root / page_break.pdf).read_bytes())
        merged, failed = merged_across(document, page_break.page), False
    except ConversionError:
        merged, failed = False, True
    return BreakResult(
        pdf=page_break.pdf,
        page=page_break.page,
        continues=page_break.continues,
        reason=page_break.reason,
        merged=merged,
        failed=failed,
    )


def _merge_lines(breaks: list[BreakResult]) -> list[str]:
    """The report's section on merges: counts, then each break the parser gets wrong."""
    right = [b for b in breaks if b.merged and b.continues]
    wrong = [b for b in breaks if b.merged and not b.continues]
    missed = [b for b in breaks if not b.merged and b.continues]
    lines = [
        "## Merges across page breaks: TAT-DQA, labelled",
        "",
        "| Breaks | Continue | Merged | Right | Wrong | Missed | Failed |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| {len(breaks)} | {sum(b.continues for b in breaks)} "
            f"| {sum(b.merged for b in breaks)} | {len(right)} | {len(wrong)} "
            f"| {len(missed)} | {sum(b.failed for b in breaks)} |"
        ),
        "",
        (
            f"Labels: {PAGE_BREAKS}. Continue: the first table after the break is "
            "the rest of the last one before it. Right: merged where it continues; "
            "wrong: merged where it doesn't; missed: not merged where it continues. "
            "Few labelled breaks continue, so misses can hardly be measured here; "
            "the fixture tests check a real continuation."
        ),
        "",
    ]
    if wrong or missed:
        lines += [
            "| PDF | Break after page | Error | Label's reason |",
            "| --- | ---: | --- | --- |",
        ]
        lines += [
            f"| {b.pdf.removeprefix('t2-ragbench/data/TAT-DQA/')} | {b.page} "
            f"| {error} | {b.reason} |"
            for error, group in (("wrong merge", wrong), ("missed", missed))
            for b in group
        ]
        lines.append("")
    return lines


def _mean(results: list[PageResult]) -> str:
    return f"{mean(r.score for r in results):.3f}" if results else "–"


def parser_report(
    results: list[PageResult],
    finqa: list[FinqaPageResult],
    breaks: list[BreakResult],
    ocr: bool,
) -> str:
    """The parser evaluation as Markdown: table_next per subset, FinQA's values,
    merges at the labelled page breaks."""
    revision = next(
        d.revision for d in HF_DATASETS if d.repo_id == "llamaindex/ParseBench-2"
    )
    lines = [
        "# Parser evaluation",
        "",
        (
            f"Docling {version('docling')}, OCR {'on' if ocr else 'off'}; "
            f"scored with parse-bench {version('parse-bench')} "
            f"on ParseBench-2 at {revision[:8]}."
        ),
        "",
        "## Table structure: ParseBench-2, table_next",
        "",
        (
            "| Subset | Pages | Score | With text | Score | Without text | Score "
            "| Failed |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for subset in SUBSETS:
        pages = [r for r in results if r.subset == subset]
        with_text = [r for r in pages if r.has_text]
        without = [r for r in pages if not r.has_text]
        lines.append(
            f"| {subset} | {len(pages)} | {_mean(pages)} "
            f"| {len(with_text)} | {_mean(with_text)} "
            f"| {len(without)} | {_mean(without)} "
            f"| {sum(r.failed for r in pages)} |"
        )
    lines += [
        "",
        (
            "Score: the mean table_next per page, from 0 to 1. A page Docling fails "
            "on scores as empty output, as ParseBench scores it. Without text: the "
            "PDF holds no character, so only OCR can read it."
        ),
        "",
    ]
    numbers = sum(r.numbers for r in finqa)
    in_place = sum(r.in_place for r in finqa)
    rate = f"{in_place / numbers:.3f}" if numbers else "–"
    lines += [
        "## Values in the right place: FinQA dev",
        "",
        "| Pages | Numbers | In place | Rate | Row not found | Not compared | Failed |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        (
            f"| {len(finqa)} | {numbers} | {in_place} | {rate} "
            f"| {sum(r.row_not_found for r in finqa)} "
            f"| {sum(r.not_compared for r in finqa)} "
            f"| {sum(r.failed for r in finqa)} |"
        ),
        "",
        (
            f"Each number in FinQA's tables as printed (table_ori, FinQA at "
            f"{FINQA.revision[:8]}) is looked up in ours by its row label, compared "
            "as lowercase letters and digits only, and its column; the k-th row "
            "with a label matches our k-th. Not compared: numbers in a FinQA row "
            "shorter than its table, which lost the positions of its spanning "
            "cells. FinQA's pages come from FinTabNet, which the TableFormer paper "
            "trained on; Docling's released table model may have seen them and "
            "read them better than unseen reports, so they are reported apart "
            "from ParseBench."
        ),
        "",
    ]
    lines += _merge_lines(breaks)
    return "\n".join(lines)
