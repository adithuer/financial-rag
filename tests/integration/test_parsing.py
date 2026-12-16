"""Docling itself parses every fixture, and the result matches its expected file.

Needs Docling's models (`make models`), but no Docker.
"""

import json
from pathlib import Path
from typing import Any

import pytest
from helpers import FIXTURES

from financial_rag.config import Settings
from financial_rag.ingestion.parsing.model import Table, TextBlock
from financial_rag.ingestion.parsing.parser import Parser

pytestmark = [pytest.mark.integration, pytest.mark.docling]

EXPECTED = FIXTURES.parent / "expected"

# Docling replaces these characters; the expected files keep them as in the PDF.
PLAIN = str.maketrans({"’": "'", "−": "-", " ": " ", " ": " "})


@pytest.fixture(scope="module")
def parser(tmp_path_factory: pytest.TempPathFactory) -> Parser:
    """One parser for all tests, because loading the models is slow.

    Its parsed_root starts empty, so no test reads output saved by an earlier run.
    """
    settings = Settings(
        postgres_user="unused", postgres_password="unused", postgres_db="unused"
    )
    return Parser(settings.docling_models, tmp_path_factory.mktemp("parsed"))


@pytest.mark.parametrize(
    "pdf", sorted(FIXTURES.glob("*.pdf")), ids=lambda pdf: pdf.stem
)
def test_fixture_matches_its_expected_file(parser: Parser, pdf: Path) -> None:
    text = (EXPECTED / f"{pdf.stem}.json").read_text(encoding="utf-8")
    expected = json.loads(text.translate(PLAIN))["tables"]

    items = parser.parse(pdf.read_bytes()).items

    positions = [i for i, item in enumerate(items) if isinstance(item, Table)]
    assert len(positions) == len(expected)
    for i, want in zip(positions, expected, strict=True):
        caption, table = items[i - 1], items[i]
        assert isinstance(caption, TextBlock)
        assert caption.text == want["caption"]
        assert isinstance(table, Table)
        check_table(table, want)


def test_models_for_ocr_load(tmp_path: Path) -> None:
    settings = Settings(
        postgres_user="unused", postgres_password="unused", postgres_db="unused"
    )
    Parser(settings.docling_models, tmp_path, ocr=True).load_models()


def check_table(table: Table, want: dict[str, Any]) -> None:
    """Compare pages, rows and values; row 0 is the header, so data starts at row 1."""
    pages = [cell.page for cell in table.cells]
    assert (min(pages), max(pages)) == (want["page_from"], want["page_to"])
    assert table.num_rows == 1 + len(want["rows"])
    # Docling marks the heading row's cells, and no others.
    assert {cell.row for cell in table.cells if cell.header} == {0}

    cells = {(cell.row, cell.col): cell for cell in table.cells}
    labels = [cells[row, 0].text for row in range(1, table.num_rows)]
    assert labels == [row["label"] for row in want["rows"]]

    # Columns are found by their heading: a table can also have a notes column.
    columns = {cell.text: cell.col for cell in table.cells if cell.row == 0}
    facts = want["facts"]
    found = [cells[f["row_index"] + 1, columns[f["col_label"]]] for f in facts]
    assert [(cell.text, cell.page) for cell in found] == [
        (fact["printed"], fact["page"]) for fact in facts
    ]
