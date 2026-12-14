"""Render the synthetic test fixtures and their expected results from data files.

Each tests/fixtures/source/<name>.yaml becomes tests/fixtures/pdfs/<name>.pdf and
tests/fixtures/expected/<name>.json, so the expected facts match the PDF by
construction. Each fixture with a company also gets a row in
tests/fixtures/metadata.csv, the CSV `financial-rag import --metadata` reads.
The data is checked first; if any fixture contradicts itself or
another one, nothing is written. Run it with `make fixtures`, which adds the
`fixtures` dependency group (WeasyPrint).
"""

import json
import os
import re
from collections.abc import Container
from datetime import date
from decimal import Decimal
from html import escape
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, model_validator
from weasyprint import HTML

from financial_rag.ingestion.metadata import ANNUAL, DocumentMetadata, write_metadata
from financial_rag.ingestion.reference import read_concepts

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tests" / "fixtures" / "source"
PDFS = ROOT / "tests" / "fixtures" / "pdfs"
EXPECTED = ROOT / "tests" / "fixtures" / "expected"
METADATA = ROOT / "tests" / "fixtures" / "metadata.csv"
CONCEPTS = ROOT / "reference_data" / "concepts.yaml"

# The two roots of the concept tree; the balance check compares them.
ASSETS = "total_assets"
LIABILITIES_AND_EQUITY = "total_liabilities_and_equity"

# DejaVu Sans is installed on most Linux machines; another font changes the layout.
CSS = """
@page {
  size: A4; margin: 20mm 22mm;
  @top-left { font: 7.5pt "DejaVu Sans"; vertical-align: bottom; padding-bottom: 5mm; }
  @bottom-right { font: 7.5pt "DejaVu Sans"; vertical-align: top; padding-top: 5mm; }
}
body { font-family: "DejaVu Sans"; font-size: 9pt; }
.letterhead { font-size: 8pt; margin-bottom: 12mm; }
.letterhead p { margin: 0; }
.letterhead p:first-child { font-size: 11pt; font-weight: bold; }
p.intro { margin: 0 0 4mm; }
h1 { font-size: 13pt; margin: 0 0 5mm; }
h2 { font-size: 11pt; margin: 0 0 3mm; }
.new-page { break-before: page; }
table { width: 100%; border-collapse: collapse; margin-bottom: 6mm; }
caption { text-align: left; font-size: 8pt; padding-bottom: 1.5mm; }
th, td { padding: 0.7mm 1.5mm; text-align: right; }
th:first-child, td:first-child { text-align: left; }
th { border-bottom: 0.8pt solid black; }
td:not(:first-child) { width: 25%; }
th.note, td.note { width: 8%; text-align: center; }
tr.heading td { font-weight: bold; padding-top: 3mm; }
tr.total td { font-weight: bold; border-top: 0.5pt solid black; }
p.text { font-size: 8pt; }
"""


class Row(BaseModel):
    """One table row. A row without values is a section heading."""

    model_config = ConfigDict(extra="forbid")

    label: str
    # In the table's unit, written as quoted strings so they stay exact.
    # None prints as a dash: the cell has no value.
    values: list[Decimal | None] = []
    # Printed bold with a line above.
    total: bool = False
    # The concept a person would assign, whether or not concepts.yaml lists
    # this label. Rows with values only.
    concept: str | None = None
    # Reference to a note in the notes column, such as "3"; never a fact.
    note: str | None = None

    @model_validator(mode="after")
    def concept_for_values(self) -> "Row":
        if self.values and self.concept is None:
            raise ValueError(f"row {self.label!r} has values but no concept")
        if not self.values and self.concept is not None:
            raise ValueError(f"heading {self.label!r} has a concept")
        return self


class Column(BaseModel):
    model_config = ConfigDict(extra="forbid")

    # Heading as printed, such as "31.12.2024".
    label: str
    period_end: date


class Table(BaseModel):
    model_config = ConfigDict(extra="forbid")

    table_type: Literal["balance_sheet"]
    # Subtitle above the table, such as "Actif".
    heading: str | None = None
    # Start the table on a new page.
    new_page: bool = False
    # Line above the table, such as "in CHF".
    caption: str
    currency: str
    # Multiplier to whole units: 1 for "in CHF", 1000 for "in CHF 1'000".
    scale: int
    # Digits after the decimal point, for every value in the table.
    decimals: int
    # Heading of a column between label and values with note numbers, such as
    # "Anhang"; none when the table has no such column.
    note_column: str | None = None
    # The value columns; the label column has no heading.
    columns: list[Column]
    rows: list[Row]

    @model_validator(mode="after")
    def values_fit(self) -> "Table":
        for row in self.rows:
            if row.note is not None and self.note_column is None:
                raise ValueError(f"row {row.label!r} has a note, the table no column")
            if row.values and len(row.values) != len(self.columns):
                raise ValueError(
                    f"row {row.label!r}: {len(row.values)} values, "
                    f"{len(self.columns)} columns"
                )
            for value in row.values:
                # More digits would be rounded in print, so the PDF and the
                # expected value would disagree. (Pydantic rejects NaN, so
                # the exponent is always an int.)
                if (
                    value is not None
                    and -int(value.as_tuple().exponent) > self.decimals
                ):
                    raise ValueError(
                        f"row {row.label!r}: {value} has more than "
                        f"{self.decimals} decimals"
                    )
        return self


class NumberFormat(BaseModel):
    """How a document prints its numbers; the default is Swiss: 1'234.50."""

    model_config = ConfigDict(extra="forbid")

    # Between groups of three digits, such as "'", "’" or a narrow no-break space.
    thousands: str = "'"
    decimal: str = "."
    # A hyphen or a minus sign (U+2212) before the number, or parentheses around it.
    negative: Literal["-", "−", "()"] = "-"


class Fixture(BaseModel):
    """What the PDF shows, top to bottom, and the true values behind it."""

    model_config = ConfigDict(extra="forbid")

    doc_type: Literal["balance_sheet", "account_sheet", "unknown"]
    language: Literal["de", "fr", "en"]
    # Empty only for unknown documents, where extraction stops (step 11).
    company: str | None = None
    report_date: date | None = None
    scope: Literal["consolidated", "single_entity"] | None = None
    # Validation checks (step 15) this document must fail; empty when clean.
    # Only the balance check, because that is the one the script can verify.
    failed_checks: list[Literal["balance"]] = []
    number_format: NumberFormat = NumberFormat()
    # Text at the top and bottom of every page; {page} and {pages} in the
    # footer become page numbers.
    page_header: str | None = None
    page_footer: str | None = None
    # Extra style rules for this document's design, such as larger type.
    css: str = ""
    # Lines at the top of the first page; an annual report page has none.
    letterhead: list[str] = []
    # Paragraphs between letterhead and title, such as place and date.
    intro: list[str] = []
    title: str
    tables: list[Table] = []
    # Paragraphs after the tables.
    text: list[str] = []

    @model_validator(mode="after")
    def header_known(self) -> "Fixture":
        missing = [
            field
            for field in ("company", "report_date", "scope")
            if getattr(self, field) is None
        ]
        if self.doc_type != "unknown" and missing:
            raise ValueError(f"{self.doc_type} needs {', '.join(missing)}")
        return self


def nearest_parent(
    code: str, present: Container[str], parents: dict[str, str | None]
) -> str | None:
    """The closest ancestor of code that has a value in the same column."""
    parent = parents.get(code)
    while parent is not None and parent not in present:
        parent = parents.get(parent)
    return parent


def check(fixtures: dict[str, Fixture]) -> list[str]:
    """Every problem in the data, using the rules of the step 15 checks.

    Subtotals and the balance hold within one unit of the table (rounding),
    and the same company, period and concept has the same value everywhere.
    """
    parents = {entry.code: entry.parent for entry in read_concepts(CONCEPTS)}
    problems: list[str] = []
    # (company, period_end, concept) -> first fixture with it, value in whole units.
    known: dict[tuple[str, date, str], tuple[str, Decimal]] = {}
    for name, fixture in fixtures.items():
        # Per period: the two roots in whole units, and the larger table scale.
        totals: dict[date, dict[str, Decimal]] = {}
        tolerance: dict[date, int] = {}
        for table in fixture.tables:
            codes = [row.concept for row in table.rows if row.concept is not None]
            for code in dict.fromkeys(codes):
                if code not in parents:
                    problems.append(f"{name}: {code} is not in concepts.yaml")
                if codes.count(code) > 1:
                    problems.append(f"{name}: {code} is on more than one row")
            for i, column in enumerate(table.columns):
                period = column.period_end
                values = {
                    row.concept: row.values[i]
                    for row in table.rows
                    if row.concept is not None and row.values[i] is not None
                }
                for parent, printed in values.items():
                    lines = [
                        value
                        for code, value in values.items()
                        if nearest_parent(code, values, parents) == parent
                    ]
                    if lines and abs(sum(lines) - printed) > 1:
                        problems.append(
                            f"{name}: {parent} {period}: printed {printed}, "
                            f"its lines add up to {sum(lines)}"
                        )
                for code, value in values.items():
                    scaled = value * table.scale
                    first, other = known.setdefault(
                        (fixture.company, period, code), (name, scaled)
                    )
                    if scaled != other:
                        problems.append(
                            f"{name}: {code} {period} is {scaled}, in {first} {other}"
                        )
                    if code in (ASSETS, LIABILITIES_AND_EQUITY):
                        totals.setdefault(period, {})[code] = scaled
                        tolerance[period] = max(tolerance.get(period, 0), table.scale)
        unbalanced = [
            f"{period}: {sides[ASSETS]} assets, "
            f"{sides[LIABILITIES_AND_EQUITY]} liabilities and equity"
            for period, sides in totals.items()
            if len(sides) == 2
            and abs(sides[ASSETS] - sides[LIABILITIES_AND_EQUITY]) > tolerance[period]
        ]
        if "balance" in fixture.failed_checks:
            if not unbalanced:
                problems.append(
                    f"{name}: marked to fail the balance check, but balances"
                )
        else:
            problems += [f"{name}: does not balance on {u}" for u in unbalanced]
    return problems


def format_number(value: Decimal | None, decimals: int, style: NumberFormat) -> str:
    """The value as the document prints it; a dash for no value."""
    if value is None:
        return "–"
    integer, _, fraction = f"{abs(value):,.{decimals}f}".partition(".")
    text = integer.replace(",", style.thousands)
    if fraction:
        text += style.decimal + fraction
    if value >= 0:
        return text
    return f"({text})" if style.negative == "()" else style.negative + text


def row_id(table_index: int, row_index: int) -> str:
    """HTML id of a body row; WeasyPrint reports the page each id lands on."""
    return f"t{table_index}-r{row_index}"


def render_table(table_index: int, table: Table, style: NumberFormat) -> str:
    head = "<th></th>"
    if table.note_column is not None:
        head += f'<th class="note">{escape(table.note_column)}</th>'
    head += "".join(f"<th>{escape(column.label)}</th>" for column in table.columns)
    rows = []
    for row_index, row in enumerate(table.rows):
        tds = f"<td>{escape(row.label)}</td>"
        if table.note_column is not None:
            tds += f'<td class="note">{escape(row.note or "")}</td>'
        # A heading has no values: its value cells stay empty.
        values = [format_number(v, table.decimals, style) for v in row.values]
        tds += "".join(f"<td>{v}</td>" for v in values or [""] * len(table.columns))
        css = "heading" if not row.values else "total" if row.total else ""
        rows.append(
            f'<tr id="{row_id(table_index, row_index)}" class="{css}">{tds}</tr>'
        )
    heading = f"<h2>{escape(table.heading)}</h2>" if table.heading else ""
    return (
        f'<div class="{"new-page" if table.new_page else ""}">{heading}'
        f"<table><caption>{escape(table.caption)}</caption>"
        f"<thead><tr>{head}</tr></thead>"
        f"<tbody>{''.join(rows)}</tbody></table></div>"
    )


def css_content(text: str) -> str:
    """A CSS `content` value; {page} and {pages} become page counters."""
    parts = re.split(r"\{(pages?)\}", text)
    # re.split puts the captured counter names at the odd positions.
    return " ".join(
        f"counter({part})"
        if i % 2
        else '"' + part.replace("\\", "\\\\").replace('"', '\\"') + '"'
        for i, part in enumerate(parts)
        if part
    )


def render(fixture: Fixture) -> str:
    margins = ""
    if fixture.page_header:
        margins += f"@top-left {{ content: {css_content(fixture.page_header)}; }}"
    if fixture.page_footer:
        margins += f"@bottom-right {{ content: {css_content(fixture.page_footer)}; }}"
    css = CSS + (f"@page {{ {margins} }}" if margins else "") + fixture.css

    letterhead = "".join(f"<p>{escape(line)}</p>" for line in fixture.letterhead)
    if letterhead:
        letterhead = f'<div class="letterhead">{letterhead}</div>'
    intro = "".join(f'<p class="intro">{escape(line)}</p>' for line in fixture.intro)
    tables = "".join(
        render_table(i, table, fixture.number_format)
        for i, table in enumerate(fixture.tables)
    )
    text = "".join(f'<p class="text">{escape(line)}</p>' for line in fixture.text)
    return (
        f'<!doctype html><html><head><meta charset="utf-8"><style>{css}</style>'
        f"</head><body>{letterhead}{intro}"
        f"<h1>{escape(fixture.title)}</h1>{tables}{text}</body></html>"
    )


def expected_table(
    table_index: int, table: Table, style: NumberFormat, pages: dict[str, int]
) -> dict[str, Any]:
    row_pages = [pages[row_id(table_index, i)] for i in range(len(table.rows))]
    return {
        "table_type": table.table_type,
        "caption": table.caption,
        "currency": table.currency,
        "scale": table.scale,
        "page_from": min(row_pages),
        "page_to": max(row_pages),
        "columns": [
            {"label": c.label, "period_end": c.period_end.isoformat()}
            for c in table.columns
        ],
        "rows": [{"label": row.label, "total": row.total} for row in table.rows],
        # One fact per printed value; a dash is no value and no fact.
        "facts": [
            {
                "row_index": row_index,
                "row_label": row.label,
                "col_label": column.label,
                "period_end": column.period_end.isoformat(),
                "printed": format_number(value, table.decimals, style),
                # Whole units, as a string so it stays exact.
                "value": str(value * table.scale),
                "concept": row.concept,
                "page": row_pages[row_index],
            }
            for row_index, row in enumerate(table.rows)
            # Headings have no values, so they add no fact.
            for column, value in zip(table.columns, row.values)
            if value is not None
        ],
    }


def expected(name: str, fixture: Fixture, pages: dict[str, int]) -> dict[str, Any]:
    return {
        "pdf": f"{name}.pdf",
        "doc_type": fixture.doc_type,
        "language": fixture.language,
        "company": fixture.company,
        "report_date": (
            fixture.report_date.isoformat() if fixture.report_date else None
        ),
        "scope": fixture.scope,
        "failed_checks": fixture.failed_checks,
        "tables": [
            expected_table(i, table, fixture.number_format, pages)
            for i, table in enumerate(fixture.tables)
        ],
    }


def main() -> None:
    # fontTools stamps each embedded font with the current time unless this is
    # set (reproducible-builds.org), so every run would change the PDF's hash.
    os.environ["SOURCE_DATE_EPOCH"] = "0"
    fixtures = {
        source.stem: Fixture.model_validate(
            yaml.safe_load(source.read_text(encoding="utf-8"))
        )
        for source in sorted(SOURCE.glob("*.yaml"))
    }
    problems = check(fixtures)
    if problems:
        raise SystemExit("Nothing written. Fix the data first:\n" + "\n".join(problems))

    PDFS.mkdir(exist_ok=True)
    EXPECTED.mkdir(exist_ok=True)
    for name, fixture in fixtures.items():
        document = HTML(string=render(fixture)).render()
        pdf = PDFS / f"{name}.pdf"
        document.write_pdf(pdf)

        # Page number (from 1) of every element with an id.
        pages = {
            anchor: number
            for number, page in enumerate(document.pages, start=1)
            for anchor in page.anchors
        }
        result = expected(name, fixture, pages)
        json_file = EXPECTED / f"{name}.json"
        json_file.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        facts = sum(len(table["facts"]) for table in result["tables"])
        print(f"{pdf.relative_to(ROOT)}: {len(document.pages)} page(s), {facts} facts")

    write_metadata(
        METADATA,
        {
            f"{name}.pdf": DocumentMetadata(
                company=fixture.company,
                title=fixture.title,
                report_year=fixture.report_date.year if fixture.report_date else None,
                # Every fixture is the balance sheet of an annual report.
                doc_type=ANNUAL if fixture.report_date else None,
            )
            for name, fixture in fixtures.items()
            if fixture.company is not None
        },
    )
    print(f"{METADATA.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
