"""Step 23's report, on made-up runs written to files and read back."""

from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from financial_rag.config import Settings
from financial_rag.evaluation.all_companies import (
    AllCompaniesResult,
    AllCompaniesRunInfo,
    CompanyLine,
    SecCheck,
)
from financial_rag.evaluation.all_companies_report import (
    LoadedRun,
    all_companies_report,
    read_all_companies_runs,
)

REPO_CONFIG = Path(__file__).resolve().parents[2] / "conf" / "config.yaml"
M = Decimal(1_000_000)
EQUITY = {
    "metric": "equity_total",
    "fiscal_year": 2022,
    "comparison": "<",
    "limit_millions": "0",
    "currency": "USD",
}


@pytest.fixture
def settings(monkeypatch: pytest.MonkeyPatch) -> Settings:
    monkeypatch.setenv("CONFIG_FILE", str(REPO_CONFIG))
    for name in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
        monkeypatch.setenv(name, "test")
    return Settings()


def line(
    company: str,
    expected: str,
    expected_value: int | None,
    group: str,
    value: int | None = None,
    method: str | None = None,
) -> CompanyLine:
    return CompanyLine(
        company=company,
        expected=expected,  # type: ignore[arg-type]
        expected_value=None if expected_value is None else expected_value * M,
        group=group,
        value=None if value is None else value * M,
        currency=None if value is None else "USD",
        method=method,
        expected_method="reported" if expected_value is not None else None,
    )


def result(
    run: str, companies: list[CompanyLine], **changed: Any
) -> AllCompaniesResult:
    fields: dict[str, Any] = {
        "run": run,
        "question": "equity-negative",
        "tool": "query_metrics",
        "arguments": EQUITY,
        "arguments_correct": None,
        "kind": "all_companies",
        "problems": [],
        "tool_calls": [],
        "companies": companies,
        "outside": [],
        "llm_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "seconds": 1.0,
    }
    return AllCompaniesResult.model_validate(fields | changed)


def write(
    folder: Path,
    settings: Settings,
    name: str,
    results: list[AllCompaniesResult],
    load: dict[str, Any] | None = None,
) -> None:
    info = AllCompaniesRunInfo(
        run=name,
        split="dev",
        database="eval_financebench",
        llm=settings.llm,
        retrieval=settings.retrieval,
        companies=["Acme", "Globex"],
        started=datetime(2026, 12, 14, 10, tzinfo=UTC),
        finished=datetime(2026, 12, 14, 11, tzinfo=UTC),
        host="spark",
        commit="abc",
        uncommitted_changes=False,
        model={},
        load=load,
    )
    model = folder / settings.llm.model.replace("/", "_").replace(":", "_")
    model.mkdir(parents=True, exist_ok=True)
    (model / f"{name}.json").write_text(info.model_dump_json(), encoding="utf-8")
    (model / f"{name}.jsonl").write_text(
        "".join(r.model_dump_json() + "\n" for r in results), encoding="utf-8"
    )


@pytest.fixture
def runs(tmp_path: Path, settings: Settings) -> dict[str, dict[str, LoadedRun]]:
    # Written in another order than RUNS'.
    write(
        tmp_path,
        settings,
        "agent",
        [
            result(
                "agent",
                [
                    line("Acme", "match", -6_003, "no_data"),
                    line("Globex", "no_match", 8_735, "no_data"),
                ],
                arguments=EQUITY | {"metric": "equity_parent"},
                arguments_correct=False,
                tool_calls=["query_metrics"],
                outside=["Initech"],
                llm_calls=1,
                input_tokens=900,
                output_tokens=40,
            )
        ],
    )
    write(
        tmp_path,
        settings,
        "query-metrics",
        [
            result(
                "query-metrics",
                [
                    line("Acme", "match", -6_003, "match", -6_003, "reported"),
                    line("Globex", "no_match", 8_735, "no_match", 8_700, "parent"),
                ],
            )
        ],
        load={"reports": 2, "llm_calls": 10, "seconds": 100.0},
    )
    write(
        tmp_path,
        settings,
        "check-each-company",
        [
            result(
                "check-each-company",
                [line("Acme", "match", -6_003, "not_found"), line("Globex", "no_match", 8_735, "match", 8_735)],
                tool="check_each_company",
                llm_calls=2,
                input_tokens=None,
                output_tokens=None,
            )
        ],
    )  # fmt: skip
    return read_all_companies_runs(tmp_path)


def rows(report: str, start: str) -> list[str]:
    return [row for row in report.splitlines() if row.startswith(start)]


def test_runs_are_read_back_in_their_order(
    runs: dict[str, dict[str, LoadedRun]], settings: Settings
) -> None:
    assert list(runs) == [settings.llm.model]
    assert list(runs[settings.llm.model]) == [
        "query-metrics",
        "check-each-company",
        "agent",
    ]


def test_the_scores_and_cost_of_each_run(
    runs: dict[str, dict[str, LoadedRun]],
) -> None:
    report = all_companies_report("dev", runs)

    [metrics] = rows(report, "| query-metrics |")
    assert metrics == (
        "| query-metrics | 1.00 (1/1) | 1.00 (1/1) | 0.50 (1/2) | 0 | 0 | 0 | "
        "10 (10.0/question) | 0 | 0 | 101 (101.0/question) |"
    )
    [check] = rows(report, "| check-each-company |")
    assert check == (
        "| check-each-company | 0.00 (0/1) | 0.00 (0/1) | 1.00 (1/1) | "
        "not_found 1 | 0 | 0 | 2 (2.0/question) | – | – | 1 (1.0/question) |"
    )
    [agent] = rows(report, "| agent |")
    assert "| no_data 2 | 0 | 1 | 1 (1.0/question) | 900 | 40 |" in agent
    assert "10 LLM calls and 100 seconds; the load doesn't count tokens" in report


def test_the_agents_choices(runs: dict[str, dict[str, LoadedRun]]) -> None:
    report = all_companies_report("dev", runs)

    assert "Correct arguments: 0 of 1." in report
    [choice] = rows(report, "| equity-negative | query_metrics |")
    assert "| no | metric=equity_parent, fiscal_year=2022," in choice


def test_how_total_equity_was_found(runs: dict[str, dict[str, LoadedRun]]) -> None:
    report = all_companies_report("dev", runs)

    assert "| reported | 1 | 0 | 0 | 0 |" in report
    assert "| parent | 1 | 0 | 0 | 0 |" in report
    assert "- Globex: no_match 8,700 against the SEC's 8,735 (reported)" in report


def test_differences_from_the_sec_for_the_hand_check(
    runs: dict[str, dict[str, LoadedRun]],
) -> None:
    report = all_companies_report("dev", runs)

    assert rows(report, "| Acme | equity-negative |") == [
        "| Acme | equity-negative | match -6,003 | match -6,003 | not_found | no_data |"
    ]
    assert rows(report, "| Globex | equity-negative |") == [
        (
            "| Globex | equity-negative | no_match 8,735 | no_match 8,700 | "
            "match 8,735 | no_data |"
        )
    ]


def test_expected_answers_are_counted(runs: dict[str, dict[str, LoadedRun]]) -> None:
    report = all_companies_report("dev", runs)

    assert "| equity-negative | 1 | 1 | 0 | 0 |" in report


def test_without_runs(tmp_path: Path) -> None:
    runs = read_all_companies_runs(tmp_path / "missing")

    assert "No runs yet." in all_companies_report("dev", runs)


def test_a_broken_line_is_named(tmp_path: Path, settings: Settings) -> None:
    write(tmp_path, settings, "agent", [])
    [lines] = tmp_path.glob("*/agent.jsonl")
    lines.write_text("{}\n", encoding="utf-8")

    with pytest.raises(ValueError, match="line 1: not a result"):
        read_all_companies_runs(tmp_path)


def check(label: str, sec_value: int | None, printed: str | None) -> SecCheck:
    return SecCheck.model_validate(
        {
            "company": "Globex",
            "metric": "equity_total",
            "sec_value": None if sec_value is None else sec_value * M,
            "sec_method": "parent",
            "accession": "a",
            "printed": printed,
            "page": 52 if printed else None,
            "label": label,
            "reason": "The balance sheet shows non-controlling interests.",
        }
    )


def test_the_hand_checks_are_counted_and_listed() -> None:
    checks = [
        check("right", 1, "1"),
        check("right", 2, "2"),
        check("method", 8_735, "8,800"),
        check("missing_at_sec", None, "120"),
    ]

    report = all_companies_report("dev", {}, checks)

    assert (
        "4 of the SEC's values checked against the 10-K PDFs: right 2, "
        "wrong_value 0, scale 0, method 1, not_in_pdf 0, missing_at_sec 1, "
        "ambiguous 0."
    ) in report
    assert (
        "- Globex, equity_total: method. SEC 8,735, PDF 8,800, page 52. The "
        "balance sheet shows non-controlling interests."
    ) in report
    assert "- Globex, equity_total: missing_at_sec. SEC none, PDF 120, page 52." in (
        report
    )


def test_without_hand_checks() -> None:
    assert "## Hand checks: expected values\n\nNone yet." in all_companies_report(
        "dev", {}
    )
