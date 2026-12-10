"""Number Match and the strict score on answers with known results."""

from decimal import Decimal

import pytest

from financial_rag.evaluation.answers import (
    expected_number,
    expected_value,
    number_match,
    scale,
    score,
    strict_match,
)
from financial_rag.evaluation.benchmarks import Question
from financial_rag.query.rag import RagAnswer


def d(text: str) -> Decimal:
    return Decimal(text)


@pytest.mark.parametrize(
    ("shown", "unit", "expected"),
    [
        # The sign is wrong.
        ("-94", "USD millions", "94"),
        ("94", "USD millions", "-94"),
        # The ×1,000 errors: the wrong scale word, and the value at another scale.
        ("533", "USD thousands", "533000000"),
        ("533000", "USD", "533"),
        ("533000", "USD millions", "533"),
    ],
)
def test_the_strict_score_rejects_a_wrong_sign_and_a_1000_error(
    shown: str, unit: str, expected: str
) -> None:
    assert not strict_match(d(shown), unit, d(expected))
    # Number Match accepts every one of them.
    assert number_match(d(shown), d(expected))


@pytest.mark.parametrize(
    ("shown", "unit", "expected"),
    [
        # As written, at the scale the table prints (FinQA).
        ("688", "USD millions", "688.0"),
        ("1212", "shares", "1212.0"),
        ("-1.9", "millions", "-1.8999999999999773"),
        # Scaled by the unit (TAT-DQA's written-out amounts).
        ("533", "USD millions", "533000000.0"),
        ("58.2", "USD Million", "58200000.0"),
        ("0.533", "USD billions", "533000000.0"),
        ("73.576", "thousand", "73576.0"),
        # A percentage against FinQA's fraction and TAT-DQA's percent.
        ("93.5", "%", "0.935"),
        ("60.31", "%", "0.6030612244897959"),
        ("13.2", "%", "13.2"),
        ("13.2", "percent", "13.2"),
        # A year.
        ("2019", "", "2019.0"),
        # Zero has no sign.
        ("0.00", "%", "-0.001"),
        ("-0.00", "%", "0.0"),
    ],
)
def test_the_strict_score_accepts_each_allowed_reading(
    shown: str, unit: str, expected: str
) -> None:
    assert strict_match(d(shown), unit, d(expected))


def test_a_fraction_needs_the_percent_unit() -> None:
    assert not strict_match(d("93.5"), "", d("0.935"))
    assert not strict_match(d("93.5"), "USD", d("0.935"))


@pytest.mark.parametrize(
    ("shown", "accepted"),
    [
        # Within half a unit of the last digit shown: 24.69 ± 0.005, 24.7 ± 0.05.
        ("24.69", True),
        ("24.7", True),
        ("25", True),
        ("24.68", False),
        ("24.6", False),
        ("24.70", False),
    ],
)
def test_the_strict_score_allows_the_rounding_the_answer_shows(
    shown: str, accepted: bool
) -> None:
    assert strict_match(d(shown), "%", d("24.691358024691358")) is accepted


def test_the_scaled_readings_scale_the_tolerance() -> None:
    # 60.3% is 0.603 ± 0.0005; 533.5 million is 533,500,000 ± 50,000.
    assert strict_match(d("60.3"), "%", d("0.6034"))
    assert not strict_match(d("60.3"), "%", d("0.6036"))
    assert strict_match(d("533.5"), "USD millions", d("533540000"))
    assert not strict_match(d("533.5"), "USD millions", d("533560000"))


def test_a_wrong_number_fails_both_scores() -> None:
    assert not strict_match(d("18.6"), "USD millions", d("19.2"))
    assert not number_match(d("18.6"), d("19.2"))


@pytest.mark.parametrize(
    ("predicted", "expected", "matches"),
    [
        # Within 1%, after removing any power of ten.
        ("94", "94", True),
        ("94.9", "94", True),
        ("95", "94", False),
        ("0.935", "93.5", True),
        ("9.4", "94", True),
        ("94000", "-94", True),
        # 31.62 is 10^1.5: the power is rounded, so 3.162 is no match for 1.
        ("31.62", "1", False),
        # Both below the tolerance.
        ("0.001", "0.009", True),
        ("0", "0", True),
        # One zero, the other not.
        ("0", "5", False),
        ("5", "0", False),
    ],
)
def test_number_match(predicted: str, expected: str, matches: bool) -> None:
    assert number_match(d(predicted), d(expected)) is matches


@pytest.mark.parametrize(
    ("unit", "power"),
    [
        ("USD millions", 6),
        ("Million", 6),
        ("thousands of shares", 3),
        ("EUR billion", 9),
        ("USD", 0),
        ("%", 0),
        # Not a scale word on its own.
        ("millionaires", 0),
    ],
)
def test_scale(unit: str, power: int) -> None:
    assert scale(unit) == power


@pytest.mark.parametrize(
    ("answer", "number"),
    [
        ("127.4", d("127.4")),
        ("-1.8999999999999773", d("-1.8999999999999773")),
        ("0.0", d("0.0")),
        ("1.0", d("1.0")),
        # Left out: yes and no, and dates.
        ("0", None),
        ("1", None),
        ("2021-12-12", None),
        ("352-05-12", None),
    ],
)
def test_expected_number(answer: str, number: Decimal | None) -> None:
    assert expected_number(answer) == number


def benchmark_question(dataset: str, answer: str) -> Question:
    return Question.model_validate(
        {
            "id": "q",
            "dataset": dataset,
            "split": "dev",
            "question": "?",
            "answer": answer,
            "pdf": "x.pdf",
            "pdf_sha256": "0" * 64,
            "company": "Acme",
            "evidence": (),
        }
    )


@pytest.mark.parametrize(
    ("answer", "number"),
    [
        ("$11588.00", d("11588.00")),
        ("1.9%", d("1.9")),
        ("24.26", d("24.26")),
        # Text, for the judge.
        (
            "No. For AMCOR there has been a slight decline in gross margins by 0.8%.",
            None,
        ),
        ("Amcor is a global leader in packaging production.", None),
    ],
)
def test_a_financebench_answer_is_a_number_only_if_it_is_exactly_one(
    answer: str, number: Decimal | None
) -> None:
    assert expected_value(benchmark_question("financebench", answer)) == number


def test_other_datasets_keep_their_rule_for_expected_numbers() -> None:
    # "1" is a yes/no answer in FinQA.
    assert expected_value(benchmark_question("finqa", "1")) is None
    assert expected_value(benchmark_question("finqa", "1.0")) == d("1.0")


def answered(
    number: str | None = None,
    unit: str = "",
    formula: str | None = None,
    value: str | None = None,
) -> RagAnswer:
    return RagAnswer(
        kind="answer",
        text="",
        unit=unit,
        formula=formula,
        value=None if value is None else d(value),
        number=number,
    )


def test_a_formula_is_scored_by_its_value() -> None:
    # 1.639058... is shown as 1.64; FinQA's fraction 0.01639 matches as a %.
    answer = answered(
        unit="%", formula="(5829 - 5735) / 5735 * 100", value="1.639058413251961639"
    )

    assert score(answer, d("0.016390584132519616")) == ("formula", True, True)
    # Rounded to 2 decimals, 1.64 is 0.0164 ± 0.00005: 0.01645 is outside.
    assert score(answer, d("0.01646")) == ("formula", False, True)


def test_without_a_formula_the_number_is_scored_with_its_sign() -> None:
    assert score(answered("(1,212)", "USD millions"), d("-1212.0")) == (
        "number",
        True,
        True,
    )
    assert score(answered("(1,212)", "USD millions"), d("1212.0")) == (
        "number",
        False,
        True,
    )
    assert score(answered("$533", "USD millions"), d("533000000.0")) == (
        "number",
        True,
        True,
    )


def test_a_percent_sign_in_the_number_counts_as_the_unit() -> None:
    assert score(answered("93.5%", ""), d("0.935")) == ("number", True, True)
    assert score(answered("93.5", ""), d("0.935")) == ("number", False, True)


@pytest.mark.parametrize(
    ("number", "unit", "expected", "strict"),
    [
        # TAT-DQA writes the scale out; FinQA keeps the table's.
        ("533 million", "USD", "533000000.0", True),
        ("$533 million", "", "533.0", True),
        ("$1.2bn", "", "1200000000.0", True),
        ("(1,212) thousand", "USD", "-1212000.0", True),
        ("1.5 Billions", "", "1500000000.0", True),
        # The number's word comes first; the unit's isn't used.
        ("533 million", "USD thousands", "533000.0", False),
        # Still a x1,000 error, and still the sign.
        ("533 million", "USD", "533000.0", False),
        ("533 million", "USD", "-533000000.0", False),
    ],
)
def test_a_scale_word_after_the_number_counts_as_its_scale(
    number: str, unit: str, expected: str, strict: bool
) -> None:
    assert score(answered(number, unit), d(expected))[:2] == ("number", strict)


@pytest.mark.parametrize(
    "answer",
    [
        answered(None),
        answered("533 millions of dollars", "USD"),
        answered("F19"),
        # A formula the closed-book calculation couldn't calculate.
        answered(formula="1 / 0"),
    ],
)
def test_an_answer_without_a_readable_number_fails(answer: RagAnswer) -> None:
    assert score(answer, d("533")) == ("no number", False, False)


@pytest.mark.parametrize("kind", ["not_found", "sources_only"])
def test_no_answer_fails_both_scores(kind: str) -> None:
    answer = RagAnswer(kind=kind, number="533")  # type: ignore[arg-type]

    assert score(answer, d("533")) == ("no answer", False, False)
