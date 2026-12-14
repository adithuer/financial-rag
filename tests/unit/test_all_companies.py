"""The evaluation of the questions about all companies: split, expected answers
and scores."""

import json
from decimal import Decimal
from pathlib import Path

import pytest

from financial_rag.evaluation import all_companies
from financial_rag.evaluation.all_companies import (
    QUESTIONS,
    CompanyResult,
    Expected,
    Scope,
    arguments_correct,
    check_arguments,
    company_lines,
    expected_answer,
    listed_outside,
    load_sec_checks,
    metrics_arguments,
    read_sec_values,
    score,
    score_by_question,
    split_companies,
    value_correct,
)
from financial_rag.evaluation.benchmarks import FinancebenchSplits
from financial_rag.evaluation.sec import (
    SecCompany,
    SecValue,
    SecValues,
    companyfacts_file,
)
from financial_rag.query.extract import Extracted
from financial_rag.query.llm import NO_CALLS
from financial_rag.query.tools.check_companies import CheckAnswer, CompanyCheck
from financial_rag.query.tools.metrics import CompanyValue, MetricsAnswer, Value

M = Decimal(1_000_000)
QUESTION = {question.id: question for question in QUESTIONS}


def values(unclear: bool = False, **millions: int) -> SecValues:
    return SecValues(
        2022,
        "0000000000-23-000001",
        None,
        {metric: SecValue(value * M, "reported") for metric, value in millions.items()},
        unclear,
        [],
    )


def result(
    expected: Expected,
    group: str,
    value: Decimal | None = None,
    currency: str | None = "USD",
    question: str = "equity-negative",
) -> CompanyResult:
    return CompanyResult(question, "Acme", expected, group, value, currency)


def test_the_questions_have_unique_ids() -> None:
    assert len(QUESTION) == len(QUESTIONS) == 8


def test_dev_is_every_company_of_the_cik_file_outside_test() -> None:
    ciks = {name: SecCompany(cik=1, sec_name=name) for name in ("A", "B", "C", "X")}
    splits = FinancebenchSplits(dev=["A"], test=["C", "D"])

    assert split_companies(ciks, splits, "dev") == ["A", "B", "X"]
    assert split_companies(ciks, splits, "test") == ["C", "D"]


def test_sec_values_are_read_from_each_companys_file(tmp_path: Path) -> None:
    facts = {
        "facts": {
            "us-gaap": {
                "Assets": {
                    "units": {
                        "USD": [
                            {
                                "val": 5,
                                "end": "2022-12-31",
                                "fy": 2022,
                                "fp": "FY",
                                "form": "10-K",
                                "accn": "a",
                                "filed": "2023-02-01",
                            }
                        ]
                    }
                }
            }
        }
    }
    companyfacts_file(tmp_path, 7).write_text(json.dumps(facts), encoding="utf-8")
    ciks = {"Acme": SecCompany(cik=7, sec_name="ACME")}

    read = read_sec_values(tmp_path, ciks, ["Acme", "Unlisted"])

    assert read["Unlisted"] is None
    assert read["Acme"] is not None
    assert read["Acme"].values["total_assets"].value == 5


@pytest.mark.parametrize(
    ("question", "sec", "expected"),
    [
        ("equity-negative", values(equity_total=-1), Expected("match", -M, "reported")),
        ("equity-negative", values(equity_total=0), Expected("no_match", Decimal(0), "reported")),
        ("assets-above-100b", values(total_assets=100_000), Expected("no_match", 100_000 * M)),
        ("assets-above-100b", values(total_assets=100_001), Expected("match", 100_001 * M)),
        ("net-loss", values(equity_total=-1), Expected("no_value")),
        ("net-loss", None, Expected("no_value")),
        ("parent-equity-negative", values(True, equity_parent=-1), Expected("unclear", -M)),
        ("net-loss", values(True, net_income=-1), Expected("match", -M)),
    ],
    ids=[
        "match",
        "zero isn't negative",
        "at the limit",
        "above the limit",
        "metric missing",
        "no SEC company",
        "unclear equity",
        "unclear equity leaves net income",
    ],
)  # fmt: skip
def test_expected_answers(
    question: str, sec: SecValues | None, expected: Expected
) -> None:
    assert expected_answer(sec, QUESTION[question]) == expected


def test_precision_and_recall_of_the_matches() -> None:
    scored = score(
        [
            result(Expected("match", -M), "match"),
            result(Expected("match", -M), "no_match"),
            result(Expected("no_match", M), "match"),
            result(Expected("no_match", M), "no_match"),
        ]
    )

    assert (scored.true_positives, scored.false_positives) == (1, 1)
    assert scored.false_negatives == 1
    assert (scored.precision, scored.recall) == (0.5, 0.5)


@pytest.mark.parametrize("group", ["no_data", "not_found", "no_report"])
def test_missing_is_a_missed_match_and_never_a_correct_no(group: str) -> None:
    scored = score(
        [
            result(Expected("match", -M), group),
            result(Expected("no_match", M), group),
        ]
    )

    assert scored.false_negatives == 1
    assert scored.true_positives == scored.false_positives == 0
    assert scored.recall == 0
    assert scored.precision is None
    assert scored.missing == {group: 2}


def test_unclear_and_other_currency_miss_a_match() -> None:
    scored = score(
        [
            result(Expected("match", -M), "unclear"),
            result(Expected("match", -M), "other_currency"),
        ]
    )

    assert scored.false_negatives == 2
    assert not scored.missing


def test_matches_without_an_expected_answer_are_counted_apart() -> None:
    scored = score(
        [
            result(Expected("no_value"), "match"),
            result(Expected("unclear", -M), "match"),
            result(Expected("no_value"), "no_match"),
        ]
    )

    assert scored.matches_without_expected == 2
    assert scored.true_positives == scored.false_positives == 0
    assert scored.false_negatives == 0


@pytest.mark.parametrize(
    ("expected", "value", "currency", "correct"),
    [
        (100 * M, 101 * M, "USD", True),
        (100 * M, 102 * M, "USD", False),
        (50_000 * M, 50_050 * M, "USD", True),
        (50_000 * M, 50_051 * M, "USD", False),
        (-6_003 * M, -6_003 * M, "CHF", False),
        (-6_003 * M, 6_003 * M, "USD", False),
    ],
    ids=["1 million", "2 million", "0.1%", "above 0.1%", "currency", "sign"],
)
def test_a_value_is_correct_within_1_million_or_0_1_percent(
    expected: Decimal, value: Decimal, currency: str, correct: bool
) -> None:
    assert value_correct(expected, value, currency) is correct


def test_values_are_compared_where_both_have_one() -> None:
    scored = score(
        [
            result(Expected("match", -6_003 * M), "match", -6_003 * M),
            result(Expected("match", -6_003 * M), "match", -6_103 * M),
            result(Expected("match", -6_003 * M), "not_found"),
            result(Expected("no_value"), "no_match", 5 * M),
            result(Expected("unclear", -6_003 * M), "unclear", -6_003 * M),
        ]
    )

    assert (scored.values_compared, scored.values_correct) == (3, 2)


def test_each_question_is_scored_on_its_own() -> None:
    scores = score_by_question(
        [
            result(Expected("match", -M), "match", question="net-loss"),
            result(Expected("match", -M), "no_match", question="equity-negative"),
            result(Expected("no_match", M), "match", question="net-loss"),
        ]
    )

    assert list(scores) == ["net-loss", "equity-negative"]
    assert (scores["net-loss"].true_positives, scores["net-loss"].false_positives) == (
        1,
        1,
    )
    assert scores["equity-negative"].false_negatives == 1


def test_a_missing_sec_file_is_named(tmp_path: Path) -> None:
    ciks = {"Acme": SecCompany(cik=7, sec_name="ACME")}

    with pytest.raises(ValueError, match="sec-download") as error:
        read_sec_values(tmp_path, ciks, ["Acme"])

    assert str(companyfacts_file(tmp_path, 7)) in str(error.value)


@pytest.mark.parametrize(
    ("changed", "correct"),
    [
        ({}, True),
        ({"limit_millions": Decimal("0.0")}, True),
        ({"metric": "equity_parent"}, False),
        ({"fiscal_year": 2021}, False),
        ({"comparison": "<="}, False),
        ({"limit_millions": Decimal(1)}, False),
        ({"currency": "EUR"}, False),
    ],
    ids=["same", "same limit", "metric", "year", "comparison", "limit", "currency"],
)
def test_the_agents_query_metrics_arguments(
    changed: dict[str, object], correct: bool
) -> None:
    question = QUESTION["equity-negative"]
    arguments = metrics_arguments(question).model_copy(update=changed)

    assert arguments_correct(question, arguments) is correct


def test_check_each_companys_words_arent_judged() -> None:
    question = QUESTION["net-loss"]
    words = check_arguments(question).model_copy(update={"what": "Net loss"})
    limit = words.model_copy(update={"limit_millions": Decimal(5)})

    assert arguments_correct(question, words)
    assert not arguments_correct(question, limit)


SCOPE = Scope(
    "dev",
    ["Acme", "Globex", "Hooli"],
    (1, 2, 3),
    {
        "equity-negative": {
            "Acme": Expected("match", -6 * M),
            "Globex": Expected("no_match", 5 * M),
            "Hooli": Expected("no_value"),
        }
    },
)
QUESTION_ONE = QUESTION["equity-negative"]


def test_query_metrics_answers_become_lines() -> None:
    answer = MetricsAnswer(
        metrics_arguments(QUESTION_ONE),
        [
            CompanyValue("Acme", "match", Value(-6 * M, "USD", "reported", "10-K", 4)),
            CompanyValue("Globex", "no_data"),
        ],
    )

    lines = company_lines(SCOPE, QUESTION_ONE, answer)

    assert [
        (line.company, line.group, line.value, line.currency) for line in lines
    ] == [
        ("Acme", "match", -6 * M, "USD"),
        ("Globex", "no_data", None, None),
        ("Hooli", "not_listed", None, None),
    ]
    assert [(line.expected, line.expected_value) for line in lines] == [
        ("match", -6 * M),
        ("no_match", 5 * M),
        ("no_value", None),
    ]


def test_check_each_company_answers_become_lines() -> None:
    answer = CheckAnswer(
        check_arguments(QUESTION_ONE),
        [
            CompanyCheck("Acme", "match", Extracted("found", 1, -6 * M, "USD", 4)),
            CompanyCheck("Globex", "not_found", Extracted("not_found", 2)),
            CompanyCheck("Hooli", "no_report"),
        ],
        NO_CALLS,
    )

    lines = company_lines(SCOPE, QUESTION_ONE, answer)

    assert [(line.group, line.value, line.currency) for line in lines] == [
        ("match", -6 * M, "USD"),
        ("not_found", None, None),
        ("no_report", None, None),
    ]


def test_without_a_tool_every_company_is_missing() -> None:
    lines = company_lines(SCOPE, QUESTION_ONE, None)
    results = [
        CompanyResult(
            "equity-negative", line.company, Expected(line.expected), line.group
        )
        for line in lines
    ]

    assert {line.group for line in lines} == {"no_answer"}
    assert score(results).missing == {"no_answer": 2}
    assert score(results).false_negatives == 1


def test_total_equitys_method_is_kept_next_to_the_secs() -> None:
    scope = Scope(
        "dev",
        ["Acme"],
        (1,),
        {"equity-negative": {"Acme": Expected("match", -6 * M, "reported")}},
    )
    answer = MetricsAnswer(
        metrics_arguments(QUESTION_ONE),
        [CompanyValue("Acme", "match", Value(-6 * M, "USD", "parent", "10-K", None))],
    )

    [line] = company_lines(scope, QUESTION_ONE, answer)

    assert (line.method, line.expected_method) == ("parent", "reported")


def test_other_metrics_have_no_method() -> None:
    question = QUESTION["net-loss"]
    scope = Scope("dev", ["Acme"], (1,), {"net-loss": {"Acme": Expected("no_value")}})
    answer = MetricsAnswer(
        metrics_arguments(question),
        [CompanyValue("Acme", "match", Value(-M, "USD", "reported", "10-K", 3))],
    )

    [line] = company_lines(scope, question, answer)

    assert (line.method, line.expected_method) == (None, None)
    assert expected_answer(values(net_income=-1), question).method is None


def test_companies_outside_the_split_or_listed_twice_are_named() -> None:
    answer = MetricsAnswer(
        metrics_arguments(QUESTION_ONE),
        [
            CompanyValue("Acme", "no_data"),
            CompanyValue("Acme", "no_data"),
            CompanyValue("Globex", "no_data"),
            CompanyValue("Initech", "no_data"),
        ],
    )

    assert listed_outside(SCOPE, answer) == ["Acme", "Initech"]
    assert listed_outside(SCOPE, None) == []


CHECK = """
- company: Acme
  metric: equity_total
  sec_value: -6003000000
  sec_method: reported
  accession: 0000000000-23-000001
  printed: (6,003)
  page: 47
  label: right
  reason: Total equity on the balance sheet.
"""


def test_sec_checks_are_loaded(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(all_companies, "SEC_CHECKS", tmp_path)
    (tmp_path / "sec_values_dev.yaml").write_text(CHECK, encoding="utf-8")

    [check] = load_sec_checks("dev")

    assert (check.company, check.sec_value, check.label) == (
        "Acme",
        -6_003 * M,
        "right",
    )
    assert load_sec_checks("test") == []


def test_a_pair_checked_twice_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(all_companies, "SEC_CHECKS", tmp_path)
    (tmp_path / "sec_values_dev.yaml").write_text(CHECK + CHECK, encoding="utf-8")

    with pytest.raises(ValueError, match="checked more than once: Acme equity_total"):
        load_sec_checks("dev")


def test_an_unknown_label_is_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(all_companies, "SEC_CHECKS", tmp_path)
    (tmp_path / "sec_values_dev.yaml").write_text(
        CHECK.replace("label: right", "label: fine"), encoding="utf-8"
    )

    with pytest.raises(ValueError):
        load_sec_checks("dev")
