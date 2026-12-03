import pytest

from financial_rag.evaluation.companies import (
    EXAMPLES,
    CompanyResult,
    Match,
    Outcome,
    companies_report,
    outcome,
)
from financial_rag.query.companies import CompanyLookup, CompanyMatch

VISA = CompanyMatch(1, "Visa Inc.", "visa", 1.0)
AMEX = CompanyMatch(2, "American Express", "american express", 1.0)


@pytest.mark.parametrize(
    ("lookup", "expected"),
    [
        (CompanyLookup("none"), "none"),
        (CompanyLookup("found", (VISA,)), "right"),
        (CompanyLookup("found", (AMEX,)), "wrong"),
        (CompanyLookup("found", (VISA, AMEX)), "several, with the right one"),
        (CompanyLookup("candidates", (VISA, AMEX)), "several, with the right one"),
        (
            CompanyLookup(
                "candidates", (AMEX, CompanyMatch(3, "Amex Bank", "amex", 0.9))
            ),
            "several, without the right one",
        ),
    ],
)
def test_outcome(lookup: CompanyLookup, expected: Outcome) -> None:
    # Visa is the right company.
    assert outcome(lookup, 1) == expected


def result(
    number: int, result_outcome: Outcome, matches: tuple[Match, ...] = ()
) -> CompanyResult:
    return CompanyResult(
        id=f"finqa_dev_{number:03d}",
        question=f"Question | {number}\nabout Visa?",
        company="Visa Inc.",
        kind="found" if matches else "none",
        matches=matches,
        outcome=result_outcome,
        trigram=any(match.score < 1.0 for match in matches),
    )


def test_report_counts_every_outcome_and_the_trigram_matches() -> None:
    near = Match(name="Visa Inc.", key="visa", score=0.83)
    results = [
        result(1, "right", (Match(name="Visa Inc.", key="visa inc", score=1.0),)),
        result(2, "right", (near,)),
        result(3, "wrong", (Match(name="American Express", key="amex", score=1.0),)),
        result(4, "none"),
    ]

    report = companies_report("finqa", "dev", results)

    assert report.startswith("# Company lookup: finqa dev\n\n4 questions.")
    assert "| right | 2 | 50.0% |" in report
    assert "| wrong | 1 | 25.0% |" in report
    assert "| several, with the right one | 0 | 0.0% |" in report
    assert "| none | 1 | 25.0% |" in report
    assert "exact name or alias: 1 (1 right, 0 wrong," in report
    # Examples: one line per question, "|" escaped, the matched key shown.
    assert (
        "| finqa_dev_003: Question \\| 3 about Visa? | Visa Inc. "
        "| American Express (`amex`) |" in report
    )
    assert "| finqa_dev_004: Question \\| 4 about Visa? | Visa Inc. | – |" in report
    # No section for an outcome without questions, and none for "right".
    assert "## Several" not in report
    assert "## Right" not in report


def test_report_shows_the_first_examples_by_id() -> None:
    results = [result(number, "none") for number in range(EXAMPLES + 5, 0, -1)]

    report = companies_report("finqa", "dev", results)

    assert f"## None: {EXAMPLES + 5}" in report
    shown = [line for line in report.splitlines() if line.startswith("| finqa_dev_")]
    assert [line.split(":")[0] for line in shown] == [
        f"| finqa_dev_{number:03d}" for number in range(1, EXAMPLES + 1)
    ]
