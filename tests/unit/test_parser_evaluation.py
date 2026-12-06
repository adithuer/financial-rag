"""Our tables as HTML, scored with ParseBench's table_next, FinQA's numbers
looked up in our tables, and merges at page breaks; no Docling needed."""

import json
from pathlib import Path

import pypdfium2
import pytest
from docling.exceptions import ConversionError

from financial_rag.evaluation.benchmarks import (
    FinqaPage,
    PageBreak,
    TablePage,
    row_label,
)
from financial_rag.evaluation.parser import (
    BreakResult,
    FinqaPageResult,
    PageResult,
    evaluate_break,
    evaluate_finqa_page,
    evaluate_page,
    has_text,
    merged_across,
    parser_report,
    score_tables,
    table_html,
    tables_markdown,
    values_in_place,
)
from financial_rag.ingestion.parsing.model import (
    Box,
    Cell,
    Page,
    ParsedDocument,
    Table,
    TextBlock,
)

# As ParseBench writes its expected tables: header rows in <thead>, as <th>.
EXPECTED = """Statement of income

<table>
  <thead>
    <tr><th></th><th colspan="2">Year ended</th></tr>
    <tr><th>(in millions)</th><th>2024</th><th>2023</th></tr>
  </thead>
  <tbody>
    <tr><td>Revenue</td><td>1,234</td><td>1,100</td></tr>
    <tr><td>Research &amp; development</td><td>(500)</td><td>(450)</td></tr>
    <tr><td>Operating income</td><td>734</td><td>650</td></tr>
  </tbody>
</table>
"""

ROWS = [
    ["(in millions)", "2024", "2023"],
    ["Revenue", "1,234", "1,100"],
    ["Research & development", "(500)", "(450)"],
    ["Operating income", "734", "650"],
]


def cell(
    row: int, col: int, text: str, row_span: int = 1, col_span: int = 1, page: int = 1
) -> Cell:
    return Cell(
        row=row,
        col=col,
        row_span=row_span,
        col_span=col_span,
        text=text,
        page=page,
        box=None,
        header=False,
    )


def table(rows: list[list[str]]) -> Table:
    """The expected table as our parser builds it: "Year ended" spans two columns."""
    cells = [cell(0, 1, "Year ended", col_span=2)]
    cells += [
        cell(r, c, text)
        for r, row in enumerate(rows, start=1)
        for c, text in enumerate(row)
        if text
    ]
    return Table(num_rows=len(rows) + 1, num_cols=len(rows[0]), cells=cells)


def document(*items: TextBlock | Table) -> ParsedDocument:
    return ParsedDocument(
        pages=[Page(number=1, width=595, height=842)], items=list(items)
    )


def write_page(root: Path, expected_markdown: str) -> tuple[Path, Path]:
    """A page as ParseBench-2 stores it: the PDF and its test.json."""
    (root / "tables").mkdir()
    test_json = root / "tables" / "page.test.json"
    test_json.write_text(json.dumps({"expected_markdown": expected_markdown}))
    # Never opened: ParseBench's loader only takes its name.
    return root / "tables" / "page.pdf", test_json


def test_table_html_writes_spans_and_empty_positions() -> None:
    spanned = Table(
        num_rows=3,
        num_cols=3,
        cells=[
            cell(0, 1, "Year ended", col_span=2),
            cell(1, 0, "R&D"),
            cell(1, 1, "1,234"),
            cell(1, 2, "n/a", row_span=2),
            cell(2, 0, "Cost"),
        ],
    )

    assert table_html(spanned) == (
        "<table>\n"
        '<tr><td></td><td colspan="2">Year ended</td></tr>\n'
        '<tr><td>R&amp;D</td><td>1,234</td><td rowspan="2">n/a</td></tr>\n'
        "<tr><td>Cost</td><td></td></tr>\n"
        "</table>"
    )


def test_tables_markdown_has_only_the_tables_in_reading_order() -> None:
    first, second = table(ROWS), table(ROWS[:2])
    text = TextBlock(
        label="text",
        text="Statement of income",
        page=1,
        box=Box(left=0, top=0, right=100, bottom=10),
        furniture=False,
    )

    markdown = tables_markdown(document(text, first, second))

    assert markdown == f"{table_html(first)}\n\n{table_html(second)}"


def test_the_expected_table_scores_one(tmp_path: Path) -> None:
    pdf, test_json = write_page(tmp_path, EXPECTED)

    score = score_tables(pdf, test_json, tables_markdown(document(table(ROWS))))

    assert score == 1.0


def test_a_shifted_column_scores_lower(tmp_path: Path) -> None:
    pdf, test_json = write_page(tmp_path, EXPECTED)
    # Each year's values one column to the right: 2024's under 2023.
    shifted = [ROWS[0] + [""]] + [[label, "", *values] for label, *values in ROWS[1:]]

    score = score_tables(pdf, test_json, tables_markdown(document(table(shifted))))

    # 2024's values under 2023 are critical errors; the content score halves.
    assert score is not None
    assert score <= 0.5


def test_a_page_without_an_expected_table_has_no_score(tmp_path: Path) -> None:
    pdf, test_json = write_page(tmp_path, "Statement of income")

    assert score_tables(pdf, test_json, tables_markdown(document(table(ROWS)))) is None


FIXTURE_PDF = Path(__file__).resolve().parents[1] / "fixtures" / "pdfs" / "de_basic.pdf"


def blank_pdf(path: Path) -> None:
    """A one-page PDF without any text, like a scan."""
    document = pypdfium2.PdfDocument.new()
    document.new_page(595, 842)
    document.save(path)
    document.close()


def test_has_text(tmp_path: Path) -> None:
    blank_pdf(tmp_path / "blank.pdf")

    assert has_text(FIXTURE_PDF) is True
    assert has_text(tmp_path / "blank.pdf") is False


class FakeParser:
    """Returns the expected table or the given document, or fails as Docling does
    on a broken PDF."""

    def __init__(
        self, fails: bool = False, result: ParsedDocument | None = None
    ) -> None:
        self.fails = fails
        self.result = result or document(table(ROWS))

    def parse(self, pdf: bytes) -> ParsedDocument:
        if self.fails:
            raise ConversionError("Conversion failed")
        return self.result


def a_page(root: Path) -> TablePage:
    """A page whose PDF has no text; the fake parser reads its table anyway."""
    write_page(root, EXPECTED)
    blank_pdf(root / "tables" / "page.pdf")
    return TablePage(
        id="tables/page",
        subset="tables",
        pdf="tables/page.pdf",
        pdf_sha256="0" * 64,
        test_json="tables/page.test.json",
    )


def test_evaluate_page(tmp_path: Path) -> None:
    result = evaluate_page(FakeParser(), tmp_path, a_page(tmp_path))  # type: ignore[arg-type]

    assert result == PageResult(
        id="tables/page", subset="tables", score=1.0, has_text=False, failed=False
    )


def test_a_page_docling_fails_on_scores_as_empty_output(tmp_path: Path) -> None:
    page = a_page(tmp_path)

    result = evaluate_page(FakeParser(fails=True), tmp_path, page)  # type: ignore[arg-type]

    assert result.failed is True
    assert result.score == 0.0


# A FinQA table as printed: the header row has no label.
FINQA_TABLE = [
    ["", "2008", "2007"],
    ["Revenue", "$2,457", "$3,822"],
    ["Cost of sales", "(1,234)", "(1,100)"],
    ["Margin", "12.3%", "—"],
]


def finqa_page(rows: list[list[str]]) -> FinqaPage:
    return FinqaPage(
        id="V/2008/page_17.pdf",
        pdf="finqa/page.pdf",
        pdf_sha256="0" * 64,
        table=tuple(tuple(row) for row in rows),
    )


def grid(rows: list[list[str]]) -> Table:
    """A table without spans, as many columns as its longest row."""
    return Table(
        num_rows=len(rows),
        num_cols=max(len(row) for row in rows),
        cells=[
            cell(r, c, text)
            for r, row in enumerate(rows)
            for c, text in enumerate(row)
            if text
        ],
    )


@pytest.mark.parametrize(
    ("text", "label"),
    [
        ("Visa Inc. (1)", "visainc1"),
        ("Visa Inc.(1)", "visainc1"),
        # FinQA joins some words.
        ("Average PricePaid per Share", "averagepricepaidpershare"),
        ("Average Price Paid per Share", "averagepricepaidpershare"),
        ("Revenue . . . . . . .", "revenue"),
        ("Receivables - trade and other���", "receivablestradeandother"),
        ("", ""),
    ],
)
def test_row_label(text: str, label: str) -> None:
    assert row_label(text) == label


def test_every_number_in_place_as_docling_writes_it() -> None:
    ours = grid(
        [
            ["", "2008", "2007"],
            ["Revenue . . . . .", ". $ 2,457", "$ 3,822"],
            ["Cost of sales", "(1,234)", "(1,100)"],
            ["MARGIN", "12.3 %", "-"],
        ]
    )

    result = values_in_place(finqa_page(FINQA_TABLE), [ours])

    assert result == FinqaPageResult(
        id="V/2008/page_17.pdf",
        numbers=7,
        in_place=7,
        row_not_found=0,
        not_compared=0,
        failed=False,
    )


def test_a_shifted_column_has_no_number_in_place() -> None:
    # Each value one column to the right, as in a table Docling misread.
    shifted = grid([[row[0], "", *row[1:]] for row in FINQA_TABLE])

    result = values_in_place(finqa_page(FINQA_TABLE), [shifted])

    assert (result.numbers, result.in_place) == (7, 0)


def test_a_row_whose_label_we_lack_is_not_found() -> None:
    renamed = [row.copy() for row in FINQA_TABLE]
    renamed[1][0] = "Net revenue"

    result = values_in_place(finqa_page(FINQA_TABLE), [grid(renamed)])

    assert (result.numbers, result.in_place, result.row_not_found) == (7, 5, 2)


def test_a_repeated_label_matches_our_rows_in_order() -> None:
    rows = [["Total", "1"], ["Other", "2"], ["Total", "3"]]

    result = values_in_place(finqa_page(rows), [grid(rows)])

    assert (result.numbers, result.in_place) == (3, 3)


def test_rows_are_looked_up_in_every_table_of_the_page() -> None:
    first, second = grid(FINQA_TABLE[:2]), grid(FINQA_TABLE[2:])

    result = values_in_place(finqa_page(FINQA_TABLE), [first, second])

    assert (result.numbers, result.in_place) == (7, 7)


def test_a_short_finqa_row_is_not_compared() -> None:
    # Each year spans its value and unit; FinQA left out the spans' empty cells,
    # so 2007 is in its third column, but in our fourth.
    finqa = [["", "2008", "2007"], ["Growth", "1", "%", "2", "%"]]
    ours = grid([["", "2008", "", "2007", ""], ["Growth", "1", "%", "2", "%"]])

    result = values_in_place(finqa_page(finqa), [ours])

    assert (result.numbers, result.in_place, result.not_compared) == (2, 2, 2)


def test_evaluate_finqa_page(tmp_path: Path) -> None:
    page = finqa_page(ROWS)
    (tmp_path / "finqa").mkdir()
    (tmp_path / page.pdf).write_bytes(b"%PDF")

    # The fake parser's table has ROWS below its "Year ended" row.
    read = evaluate_finqa_page(FakeParser(), tmp_path, page)  # type: ignore[arg-type]
    failed = evaluate_finqa_page(FakeParser(fails=True), tmp_path, page)  # type: ignore[arg-type]

    assert (read.numbers, read.in_place, read.failed) == (8, 8, False)
    assert (failed.numbers, failed.row_not_found, failed.failed) == (8, 8, True)


def split_table(merged: bool) -> list[Table]:
    """Revenue on page 1 and cost on page 2: one merged table, or one per page."""
    top = [cell(0, 0, "Revenue"), cell(0, 1, "1,234")]
    if merged:
        bottom = [cell(1, 0, "Cost", page=2), cell(1, 1, "(500)", page=2)]
        return [Table(num_rows=2, num_cols=2, cells=top + bottom)]
    bottom = [cell(0, 0, "Cost", page=2), cell(0, 1, "(500)", page=2)]
    return [
        Table(num_rows=1, num_cols=2, cells=top),
        Table(num_rows=1, num_cols=2, cells=bottom),
    ]


def test_merged_across() -> None:
    merged = document(*split_table(merged=True))
    apart = document(*split_table(merged=False))

    assert merged_across(merged, 1) is True
    # Only the break after page 1 has a merged table.
    assert merged_across(merged, 2) is False
    assert merged_across(apart, 1) is False


REASON = "Page 2 repeats the column headings."


def test_evaluate_break(tmp_path: Path) -> None:
    (tmp_path / "tatdqa").mkdir()
    (tmp_path / "tatdqa" / "a.pdf").write_bytes(b"%PDF")
    page_break = PageBreak(
        pdf="tatdqa/a.pdf", pdf_sha256="0" * 64, page=1, continues=True, reason=REASON
    )
    merges = FakeParser(result=document(*split_table(merged=True)))
    keeps_apart = FakeParser(result=document(*split_table(merged=False)))

    merged = evaluate_break(merges, tmp_path, page_break)  # type: ignore[arg-type]
    apart = evaluate_break(keeps_apart, tmp_path, page_break)  # type: ignore[arg-type]
    failed = evaluate_break(FakeParser(fails=True), tmp_path, page_break)  # type: ignore[arg-type]

    assert merged == BreakResult(
        pdf="tatdqa/a.pdf",
        page=1,
        continues=True,
        reason=REASON,
        merged=True,
        failed=False,
    )
    assert (apart.merged, apart.failed) == (False, False)
    assert (failed.merged, failed.failed) == (False, True)


def break_result(name: str, continues: bool, merged: bool) -> BreakResult:
    return BreakResult(
        pdf=f"t2-ragbench/data/TAT-DQA/train/raw/{name}.pdf",
        page=1,
        continues=continues,
        reason=f"Reason {name}.",
        merged=merged,
        failed=False,
    )


def test_parser_report() -> None:
    results = [
        PageResult(
            id="tables/a", subset="tables", score=1.0, has_text=True, failed=False
        ),
        PageResult(
            id="tables/b", subset="tables", score=0.0, has_text=False, failed=True
        ),
        PageResult(
            id="financial_tables/c",
            subset="financial_tables",
            score=0.5,
            has_text=True,
            failed=False,
        ),
    ]

    finqa = [
        FinqaPageResult(
            id="V/2008/page_17.pdf",
            numbers=7,
            in_place=6,
            row_not_found=1,
            not_compared=2,
            failed=False,
        ),
        FinqaPageResult(
            id="C/2017/page_3.pdf",
            numbers=1,
            in_place=0,
            row_not_found=1,
            not_compared=0,
            failed=True,
        ),
    ]

    breaks = [
        break_result("right", continues=True, merged=True),
        break_result("wrong", continues=False, merged=True),
        break_result("missed", continues=True, merged=False),
        break_result("apart", continues=False, merged=False),
    ]

    report = parser_report(results, finqa, breaks, ocr=False)

    assert "OCR off" in report
    assert "ParseBench-2 at 1eb046be" in report
    assert "| tables | 2 | 0.500 | 1 | 1.000 | 1 | 0.000 | 1 |" in report
    assert "| financial_tables | 1 | 0.500 | 1 | 0.500 | 0 | – | 0 |" in report
    assert "| 2 | 8 | 6 | 0.750 | 2 | 2 | 1 |" in report
    assert "FinQA at 0f16e286" in report
    # Breaks, continue, merged, right, wrong, missed, failed.
    assert "| 4 | 2 | 2 | 1 | 1 | 1 | 0 |" in report
    # Only the breaks the parser gets wrong are listed.
    assert "| train/raw/wrong.pdf | 1 | wrong merge | Reason wrong. |" in report
    assert "| train/raw/missed.pdf | 1 | missed | Reason missed. |" in report
    assert "right.pdf" not in report
    assert "apart.pdf" not in report
