"""The retrieval metrics of one question, on small hits with known results."""

import pytest

from financial_rag.evaluation.benchmarks import TableRow
from financial_rag.evaluation.retrieval import (
    first_rank,
    fitting,
    pages_found,
    recall,
    reciprocal_rank,
    rows_found,
)
from financial_rag.query.search import Hit

TABLE = """Payments volume (in billions)

| | 2007 | 2006 |
| --- | --- | --- |
| American Express | 637 | 647 |
| Total | $ 5,735 | (1,833) |
| Other | 6.4% | 7.0 |"""


def hit(document_id: int, text: str = "", page: int = 1, page_to: int = 1) -> Hit:
    return Hit(
        chunk_id=0,
        document_id=document_id,
        company_id=None,
        kind="table",
        page=page,
        page_to=page_to,
        table_index=None,
        score=0.0,
        text=text,
    )


def row(*cells: str) -> TableRow:
    return TableRow(row=1, cells=cells)


def test_first_rank_is_the_first_hit_from_the_document() -> None:
    hits = [hit(2), hit(1), hit(1)]
    assert first_rank(hits, 1) == 2
    assert first_rank(hits, 2) == 1
    assert first_rank(hits, 3) is None
    assert first_rank([], 1) is None


@pytest.mark.parametrize(
    ("rank", "k", "expected"),
    [(1, 1, True), (3, 3, True), (4, 3, False), (None, 5, False)],
)
def test_recall(rank: int | None, k: int, expected: bool) -> None:
    assert recall(rank, k) is expected


@pytest.mark.parametrize(
    ("rank", "expected"),
    [(1, 1.0), (4, 0.25), (10, 0.1), (11, 0.0), (None, 0.0)],
)
def test_reciprocal_rank_stops_at_rank_10(rank: int | None, expected: float) -> None:
    assert reciprocal_rank(rank) == expected


@pytest.mark.parametrize(
    ("tokens", "budget", "expected"),
    [
        ([100, 200, 300], 300, 2),  # an exact fit
        ([100, 200], 1_000, 2),
        ([400, 100], 300, 0),  # the first hit alone is too large
        ([100, 400, 50], 300, 1),  # a smaller hit after one that doesn't fit stays out
        ([], 300, 0),
    ],
)
def test_fitting(tokens: list[int], budget: int, expected: int) -> None:
    assert fitting(tokens, budget) == expected


def test_a_row_is_found_by_its_label_and_numbers() -> None:
    hits = [hit(1, TABLE)]
    assert rows_found(hits, 1, [row("american express", "637", "647")]) == 1
    # The same label with another number is another row.
    assert rows_found(hits, 1, [row("american express", "637", "999")]) == 0


def test_finqa_numbers_are_read_by_their_signed_value() -> None:
    hits = [hit(1, TABLE)]
    assert rows_found(hits, 1, [row("total", "$ 5735", "$ -1833 ( 1833 )")]) == 1
    # "%" may be in FinQA's cell and not in ours: values are compared.
    assert rows_found(hits, 1, [row("other", "6.4% ( 6.4 % )", "7.0%")]) == 1
    # The sign counts: our 1,833 isn't FinQA's -1833.
    positive = [hit(1, "| Total | $ 5,735 | 1,833 |")]
    assert rows_found(positive, 1, [row("total", "$ 5735", "$ -1833 ( 1833 )")]) == 0


@pytest.mark.parametrize(
    ("finqa", "ours"),
    [
        # "—" written as 2014, inside a label.
        (
            ("additions during period 2014depreciation", "68125000"),
            "| Additions during period-depreciation . | . . . 68,125,000 |",
        ),
        # "–" written as 2013, in a range.
        (
            ("years 2012 2013 2016", "9530", "1260"),
            "| Years 2012 - 2016 | 9,530 | 1,260 |",
        ),
        # A cell holding only a code has no value, like our "-".
        (
            ("settlements with taxing authorities", "2014", "-3876 ( 3876 )"),
            "| Settlements with taxing authorities | - | (3,876) |",
        ),
        # A printed repetition in the label goes; the real year 2014 stays.
        (
            ("3.50% ( 3.50 % ) notes due 2014", "$ 1000", "$ 2014", "$ 1029"),
            "| 3.50% Notes due 2014 | $ 1,000 | $ - | $ 1,029 |",
        ),
    ],
)
def test_finqa_code_points_and_repeated_numbers(
    finqa: tuple[str, ...], ours: str
) -> None:
    assert rows_found([hit(1, ours)], 1, [row(*finqa)]) == 1


def test_a_code_that_is_a_real_year_still_tells_rows_apart() -> None:
    lines = "| 2014 | $45 |\n| 2016 | $45 |\n| 3.50% Notes due 2019 | $ 1,000 |"
    hits = [hit(1, lines)]
    assert rows_found(hits, 1, [row("2014", "$ 45")]) == 1
    assert rows_found([hit(1, "| 2016 | $45 |")], 1, [row("2014", "$ 45")]) == 0
    # Read as a dash, 2014 isn't another year either.
    assert rows_found(hits, 1, [row("3.50% ( 3.50 % ) notes due 2014", "$ 1000")]) == 0


@pytest.mark.parametrize(
    ("label", "ours"),
    [
        # "( 1 )" is a footnote mark: after a word,
        ("visa inc. ( 1 )", "Visa Inc."),
        # and after a number with other digits.
        ("notes due 2019 ( 1 )", "Notes due 2019"),
    ],
)
def test_only_a_repeated_number_in_parentheses_goes(label: str, ours: str) -> None:
    finqa = row(label, "$ 500")
    assert rows_found([hit(1, f"| {ours} | $500 |")], 1, [finqa]) == 0
    assert rows_found([hit(1, f"| {ours} (1) | $500 |")], 1, [finqa]) == 1


def test_a_row_in_another_document_is_not_found() -> None:
    hits = [hit(2, TABLE)]
    assert rows_found(hits, 1, [row("american express", "637", "647")]) == 0


def test_numbers_of_two_lines_with_the_same_label_dont_combine() -> None:
    text = "| | 2019 | 2018 |\n| --- | --- | --- |\n| Total | 10 | 20 |\n| Total | 30 | 40 |"
    hits = [hit(1, text)]
    assert rows_found(hits, 1, [row("total", "30", "40")]) == 1
    assert rows_found(hits, 1, [row("total", "10", "40")]) == 0


def test_a_row_without_numbers_is_found_by_its_label() -> None:
    hits = [hit(1, "| Net revenue | – |\n| Costs | 5 |")]
    assert rows_found(hits, 1, [row("net revenue", "n/a")]) == 1


def test_only_table_lines_count() -> None:
    hits = [hit(1, "American Express 637 647 in prose")]
    assert rows_found(hits, 1, [row("american express", "637", "647")]) == 0


def test_an_escaped_bar_stays_in_its_cell() -> None:
    hits = [hit(1, "| Gain \\| loss | 5 |")]
    assert rows_found(hits, 1, [row("gain | loss", "5")]) == 1


def test_each_labelled_row_counts_once() -> None:
    hits = [hit(1, TABLE), hit(1, TABLE)]
    rows = [row("american express", "637", "647"), row("missing", "1")]
    assert rows_found(hits, 1, rows) == 1


def test_pages_found_in_a_hits_page_range() -> None:
    hits = [hit(2, page=6, page_to=6), hit(1, page=3, page_to=5)]
    assert pages_found(hits, 1, [3, 5]) == 2
    # Page 6 is only in a hit from another document; 2 is in none.
    assert pages_found(hits, 1, [2, 6]) == 0
    assert pages_found(hits, 1, []) == 0
