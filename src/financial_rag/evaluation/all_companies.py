"""The evaluation of the questions about all companies (step 23).

Fixed questions for fiscal year 2022, each with the arguments that answer it
correctly. The SEC's 10-K values give each company's expected answer; the
system never sees them. A tool's answer for a company is scored on a common
view of both tools' groups, where a value the tool couldn't read is missing,
never "no".

Three runs answer the questions within a split's companies: query_metrics
after `metrics load`, check_each_company, both with the correct arguments,
and the agent with the question's wording.
"""

import json
import time
from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

import httpx
import yaml
from langchain_core.language_models import BaseChatModel
from pydantic import BaseModel, ConfigDict
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from financial_rag.config import LlmSettings, RetrievalSettings, Settings
from financial_rag.db.models import Company
from financial_rag.evaluation.benchmarks import FinancebenchSplits
from financial_rag.evaluation.sec import (
    SecCompany,
    SecValues,
    companyfacts_file,
    expected_values,
)
from financial_rag.ingestion.metrics import METRICS, load_metrics
from financial_rag.ingestion.metrics import LoadResult as MetricsLoad
from financial_rag.query.agent import answer_with_agent
from financial_rag.query.llm import NO_CALLS, Usage
from financial_rag.query.tools.check_companies import (
    CheckAnswer,
    CheckArguments,
    check_each_company,
)
from financial_rag.query.tools.metrics import (
    EQUITY,
    MILLION,
    Comparison,
    Metric,
    MetricsAnswer,
    MetricsArguments,
    matches,
    query_metrics,
)
from financial_rag.query.tools.reading import Reading

FISCAL_YEAR = 2022
CURRENCY = "USD"


@dataclass(frozen=True)
class AllCompaniesQuestion:
    id: str
    question: str
    # The arguments that answer the question correctly.
    metric: Metric
    comparison: Comparison
    limit_millions: Decimal


# Written before any run; no limit was chosen from the values.
QUESTIONS = (
    AllCompaniesQuestion(
        "equity-negative",
        "Which companies had negative equity in fiscal year 2022?",
        "equity_total",
        "<",
        Decimal(0),
    ),
    AllCompaniesQuestion(
        "total-equity-negative",
        "Which companies had negative total equity in fiscal year 2022?",
        "equity_total",
        "<",
        Decimal(0),
    ),
    AllCompaniesQuestion(
        "parent-equity-negative",
        "Which companies had negative shareholders' equity in fiscal year 2022?",
        "equity_parent",
        "<",
        Decimal(0),
    ),
    AllCompaniesQuestion(
        "total-equity-above-50b",
        "Which companies had total equity above 50,000 million USD in fiscal "
        "year 2022?",
        "equity_total",
        ">",
        Decimal(50_000),
    ),
    AllCompaniesQuestion(
        "net-loss",
        "Which companies had a net loss in fiscal year 2022?",
        "net_income",
        "<",
        Decimal(0),
    ),
    AllCompaniesQuestion(
        "net-income-above-10b",
        "Which companies had net income above 10,000 million USD in fiscal year 2022?",
        "net_income",
        ">",
        Decimal(10_000),
    ),
    AllCompaniesQuestion(
        "assets-above-100b",
        "Which companies had total assets above 100,000 million USD in fiscal "
        "year 2022?",
        "total_assets",
        ">",
        Decimal(100_000),
    ),
    AllCompaniesQuestion(
        "assets-below-20b",
        "Which companies had total assets below 20,000 million USD in fiscal "
        "year 2022?",
        "total_assets",
        "<",
        Decimal(20_000),
    ),
)


def split_companies(
    ciks: dict[str, SecCompany],
    splits: FinancebenchSplits,
    split: Literal["dev", "test"],
) -> list[str]:
    """The companies of a split, by name: test is the test half of the
    FinanceBench splits, dev every other company of the CIK file."""
    if split == "test":
        return sorted(splits.test)
    return sorted(set(ciks) - set(splits.test))


def read_sec_values(
    folder: Path, ciks: dict[str, SecCompany], companies: Iterable[str]
) -> dict[str, SecValues | None]:
    """Each company's values for FISCAL_YEAR from its companyfacts file;
    None for a company the CIK file doesn't list. Raises a ValueError that
    lists every missing file."""
    missing = [
        str(companyfacts_file(folder, ciks[name].cik))
        for name in companies
        if name in ciks and not companyfacts_file(folder, ciks[name].cik).exists()
    ]
    if missing:
        raise ValueError(
            "SEC files missing; run `financial-rag benchmarks sec-download` "
            "first:\n" + "\n".join(missing)
        )
    read: dict[str, SecValues | None] = {}
    for name in companies:
        if name not in ciks:
            read[name] = None
            continue
        file = companyfacts_file(folder, ciks[name].cik)
        read[name] = expected_values(
            json.loads(file.read_text(encoding="utf-8")), FISCAL_YEAR
        )
    return read


ExpectedGroup = Literal["match", "no_match", "no_value", "unclear"]


@dataclass(frozen=True)
class Expected:
    group: ExpectedGroup
    # The SEC's value; None for no value.
    value: Decimal | None = None
    # How the SEC's total equity was found, as company_metrics.method; only
    # for equity_total.
    method: str | None = None


def expected_answer(
    values: SecValues | None, question: AllCompaniesQuestion
) -> Expected:
    """The company's answer by its 10-K: unclear for an equity metric where
    total equity doesn't add up, as query_metrics decides it."""
    if values is None or question.metric not in values.values:
        return Expected("no_value")
    found = values.values[question.metric]
    value = found.value
    method = found.method if question.metric == "equity_total" else None
    if values.unclear and question.metric in EQUITY:
        return Expected("unclear", value, method)
    limit = question.limit_millions * MILLION
    if matches(value, question.comparison, limit):
        return Expected("match", value, method)
    return Expected("no_match", value, method)


Outcome = Literal["match", "no_match", "missing", "unclear", "other_currency"]
# Each tool group in the common view.
OUTCOMES: dict[str, Outcome] = {
    "match": "match",
    "no_match": "no_match",
    "unclear": "unclear",
    "other_currency": "other_currency",
    "no_data": "missing",
    "not_found": "missing",
    "no_report": "missing",
    # The agent ended without either tool: no company was read.
    "no_answer": "missing",
    # A company of the split the tool's answer doesn't list.
    "not_listed": "missing",
}


@dataclass(frozen=True)
class CompanyResult:
    question: str
    company: str
    expected: Expected
    # The tool's own group, as query_metrics or check_each_company gives it.
    group: str
    # The tool's value and its currency; None where it has none.
    value: Decimal | None = None
    currency: str | None = None

    @property
    def outcome(self) -> Outcome:
        return OUTCOMES[self.group]


def value_correct(expected: Decimal, value: Decimal, currency: str | None) -> bool:
    """Within 1 million or 0.1% of the SEC's value, whichever is larger, and in
    USD: the reports round to millions."""
    allowed = max(MILLION, abs(expected) / 1000)
    return currency == CURRENCY and abs(value - expected) <= allowed


@dataclass
class Score:
    # Over the companies whose expected answer is match or no match.
    true_positives: int = 0
    false_positives: int = 0
    false_negatives: int = 0
    # Companies with an SEC value and a tool value; how many are correct.
    values_compared: int = 0
    values_correct: int = 0
    # Tool group -> companies, among those expected to match or not, that
    # the tool couldn't read: missing in the common view.
    missing: Counter[str] = field(default_factory=Counter)
    # Tool matches on companies the SEC gives no answer for: no value or
    # unclear. Counted apart, neither right nor wrong.
    matches_without_expected: int = 0

    @property
    def precision(self) -> float | None:
        found = self.true_positives + self.false_positives
        return self.true_positives / found if found else None

    @property
    def recall(self) -> float | None:
        expected = self.true_positives + self.false_negatives
        return self.true_positives / expected if expected else None


def score(results: Iterable[CompanyResult]) -> Score:
    """Precision and recall of the matches, where a company the tool couldn't
    read is a missed match and never a correct "no"; correct values; what
    went missing."""
    scored = Score()
    for result in results:
        expected = result.expected
        if expected.value is not None and result.value is not None:
            scored.values_compared += 1
            if value_correct(expected.value, result.value, result.currency):
                scored.values_correct += 1
        if expected.group not in ("match", "no_match"):
            if result.outcome == "match":
                scored.matches_without_expected += 1
            continue
        if result.outcome == "missing":
            scored.missing[result.group] += 1
        if expected.group == "match":
            if result.outcome == "match":
                scored.true_positives += 1
            else:
                scored.false_negatives += 1
        elif result.outcome == "match":
            scored.false_positives += 1
    return scored


def score_by_question(results: Iterable[CompanyResult]) -> dict[str, Score]:
    """Each question's score, in the order the results give the questions."""
    grouped: dict[str, list[CompanyResult]] = defaultdict(list)
    for result in results:
        grouped[result.question].append(result)
    return {question: score(group) for question, group in grouped.items()}


RUNS = ("query-metrics", "check-each-company", "agent")


def metrics_arguments(question: AllCompaniesQuestion) -> MetricsArguments:
    """query_metrics' correct arguments for the question."""
    return MetricsArguments(
        metric=question.metric,
        fiscal_year=FISCAL_YEAR,
        comparison=question.comparison,
        limit_millions=question.limit_millions,
        currency=CURRENCY,
    )


def check_arguments(question: AllCompaniesQuestion) -> CheckArguments:
    """check_each_company's correct arguments: the metric in the words
    `metrics load` reads it with."""
    return CheckArguments(
        what=METRICS[question.metric],
        fiscal_year=FISCAL_YEAR,
        comparison=question.comparison,
        limit_millions=question.limit_millions,
        currency=CURRENCY,
    )


def arguments_correct(
    question: AllCompaniesQuestion, arguments: MetricsArguments | CheckArguments
) -> bool:
    """Whether the agent's arguments answer the question; check_each_company's
    `what` is free text and isn't judged."""
    if isinstance(arguments, MetricsArguments):
        return arguments == metrics_arguments(question)
    return arguments.model_copy(update={"what": METRICS[question.metric]}) == (
        check_arguments(question)
    )


class CompanyLine(BaseModel):
    """One company's expected answer and the tool's, as a results line holds it."""

    model_config = ConfigDict(frozen=True)

    company: str
    expected: ExpectedGroup
    expected_value: Decimal | None
    group: str
    value: Decimal | None
    currency: str | None
    # How total equity was found: query_metrics' and the SEC's, for
    # equity_total only.
    method: str | None = None
    expected_method: str | None = None


class AllCompaniesResult(BaseModel):
    """One question of one run: a line of the run's JSONL."""

    run: str
    question: str
    # query_metrics or check_each_company; None where the agent used neither.
    tool: str | None
    arguments: dict[str, Any] | None
    # Only for the agent: whether it chose the correct arguments.
    arguments_correct: bool | None
    # The answer's kind; all_companies when a tool answered.
    kind: str
    problems: list[str]
    # The names of the agent's tool calls, in order.
    tool_calls: list[str]
    companies: list[CompanyLine]
    # Companies the tool listed outside the split or more than once; never
    # any if each company is listed exactly once.
    outside: list[str]
    llm_calls: int
    input_tokens: int | None
    output_tokens: int | None
    seconds: float

    def company_results(self) -> list[CompanyResult]:
        return [
            CompanyResult(
                self.question,
                line.company,
                Expected(line.expected, line.expected_value, line.expected_method),
                line.group,
                line.value,
                line.currency,
            )
            for line in self.companies
        ]


class AllCompaniesRunInfo(BaseModel):
    """What a run was, written next to its results when it finishes."""

    run: str
    split: str
    database: str
    llm: LlmSettings
    retrieval: RetrievalSettings
    companies: list[str]
    started: datetime
    finished: datetime
    host: str
    commit: str | None
    uncommitted_changes: bool | None
    # The server's entry for the model in /v1/models.
    model: dict[str, Any]
    # Only for query-metrics: `metrics load`'s counts and its time.
    load: dict[str, Any] | None = None


@dataclass(frozen=True)
class Scope:
    """A split's companies and what the SEC expects of them."""

    split: str
    companies: list[str]
    company_ids: tuple[int, ...]
    # Question id -> company -> its expected answer.
    expected: dict[str, dict[str, Expected]]


async def company_ids(session: AsyncSession, names: Sequence[str]) -> tuple[int, ...]:
    """The companies' ids by name; raises a ValueError naming any the
    database doesn't have."""
    rows = await session.execute(
        select(Company.name, Company.id).where(Company.name.in_(names))
    )
    found = {name: id for name, id in rows}
    missing = [name for name in names if name not in found]
    if missing:
        raise ValueError(f"Companies not in the database: {', '.join(missing)}")
    return tuple(found[name] for name in names)


def expected_answers(
    sec: dict[str, SecValues | None],
) -> dict[str, dict[str, Expected]]:
    return {
        question.id: {
            name: expected_answer(values, question) for name, values in sec.items()
        }
        for question in QUESTIONS
    }


def company_lines(
    scope: Scope,
    question: AllCompaniesQuestion,
    answer: MetricsAnswer | CheckAnswer | None,
) -> list[CompanyLine]:
    """Each company of the scope, its expected answer next to the tool's;
    without an answer, every company is no_answer."""
    told: dict[str, tuple[str, Decimal | None, str | None, str | None]] = {}
    if isinstance(answer, MetricsAnswer):
        total = answer.arguments.metric == "equity_total"
        for listed in answer.companies:
            value = listed.value
            told[listed.name] = (
                listed.group,
                value.value if value else None,
                value.unit if value else None,
                value.method if value and total else None,
            )
    elif isinstance(answer, CheckAnswer):
        for checked in answer.companies:
            extracted = checked.extracted
            read = extracted.value if extracted else None
            currency = extracted.currency if extracted and extracted.currency else None
            told[checked.name] = (checked.group, read, currency, None)
    lines = []
    for name in scope.companies:
        expected = scope.expected[question.id][name]
        missing = "no_answer" if answer is None else "not_listed"
        group, amount, unit, method = told.get(name, (missing, None, None, None))
        lines.append(
            CompanyLine(
                company=name,
                expected=expected.group,
                expected_value=expected.value,
                group=group,
                value=amount,
                currency=unit,
                method=method,
                expected_method=expected.method,
            )
        )
    return lines


def listed_outside(
    scope: Scope, answer: MetricsAnswer | CheckAnswer | None
) -> list[str]:
    """The companies the answer lists outside the scope or more than once."""
    if answer is None:
        return []
    names = [company.name for company in answer.companies]
    return sorted(
        {name for name in names if name not in scope.companies or names.count(name) > 1}
    )


def _result(
    run: str,
    scope: Scope,
    question: AllCompaniesQuestion,
    answer: MetricsAnswer | CheckAnswer | None,
    usage: Usage,
    seconds: float,
    **fields: Any,
) -> AllCompaniesResult:
    tool = {MetricsAnswer: "query_metrics", CheckAnswer: "check_each_company"}
    defaults: dict[str, Any] = {
        "arguments_correct": None,
        "kind": "all_companies",
        "problems": [],
        "tool_calls": [],
    }
    return AllCompaniesResult(
        run=run,
        question=question.id,
        tool=tool[type(answer)] if answer else None,
        arguments=answer.arguments.model_dump(mode="json") if answer else None,
        companies=company_lines(scope, question, answer),
        outside=listed_outside(scope, answer),
        llm_calls=usage.calls,
        input_tokens=usage.input_tokens,
        output_tokens=usage.output_tokens,
        seconds=seconds,
        **(defaults | fields),
    )


async def run_query_metrics(
    sessions: async_sessionmaker[AsyncSession],
    tei: httpx.AsyncClient,
    reranker: httpx.AsyncClient,
    model: BaseChatModel,
    settings: Settings,
    scope: Scope,
    finished: Callable[[AllCompaniesResult], None],
) -> MetricsLoad:
    """`metrics load` for the scope's companies, then query_metrics with each
    question's correct arguments; returns the load's counts."""
    load = await load_metrics(
        sessions, tei, reranker, model, settings, scope.company_ids
    )
    async with sessions() as session:
        for question in QUESTIONS:
            start = time.monotonic()
            answer = await query_metrics(
                session, metrics_arguments(question), scope.company_ids
            )
            finished(
                _result(
                    "query-metrics",
                    scope,
                    question,
                    answer,
                    NO_CALLS,
                    time.monotonic() - start,
                )
            )
    return load


async def run_check_each_company(
    session: AsyncSession,
    tei: httpx.AsyncClient,
    reranker: httpx.AsyncClient,
    model: BaseChatModel,
    settings: Settings,
    scope: Scope,
    finished: Callable[[AllCompaniesResult], None],
) -> None:
    """check_each_company with each question's correct arguments."""
    for question in QUESTIONS:
        start = time.monotonic()
        answer = await check_each_company(
            session,
            tei,
            reranker,
            model,
            settings,
            check_arguments(question),
            scope.company_ids,
        )
        finished(
            _result(
                "check-each-company",
                scope,
                question,
                answer,
                answer.usage,
                time.monotonic() - start,
            )
        )


async def run_agent(
    session: AsyncSession,
    tei: httpx.AsyncClient,
    reranker: httpx.AsyncClient,
    model: BaseChatModel,
    settings: Settings,
    scope: Scope,
    finished: Callable[[AllCompaniesResult], None],
) -> None:
    """The agent with each question's wording, its tools limited to the
    scope's companies; answer_with_agent directly, as ask_agent would give
    an empty list (every company) to a question that names none."""
    for question in QUESTIONS:
        start = time.monotonic()
        reading = Reading(
            session,
            tei,
            reranker,
            settings.retrieval,
            scope.company_ids,
            question.question,
        )
        answered = await answer_with_agent(model, reading, (), settings)
        tables = answered.all_companies
        finished(
            _result(
                "agent",
                scope,
                question,
                tables,
                answered.answer.usage or NO_CALLS,
                time.monotonic() - start,
                arguments_correct=(
                    arguments_correct(question, tables.arguments) if tables else None
                ),
                kind=answered.answer.kind,
                problems=answered.answer.problems,
                tool_calls=[call.name for call in answered.tool_calls],
            )
        )


# The SEC's expected values checked by hand against the 10-K PDFs, by split.
SEC_CHECKS = Path("evals/datasets")
SecLabel = Literal[
    "right",
    "wrong_value",
    "scale",
    "method",
    "not_in_pdf",
    "missing_at_sec",
    "ambiguous",
]
SEC_LABELS: tuple[SecLabel, ...] = (
    "right",
    "wrong_value",
    "scale",
    "method",
    "not_in_pdf",
    "missing_at_sec",
    "ambiguous",
)


class SecCheck(BaseModel):
    """One of the SEC's expected values checked by hand: does the company's
    10-K PDF print it?"""

    model_config = ConfigDict(extra="forbid")

    company: str
    metric: Metric
    # None where the SEC rules give no value.
    sec_value: Decimal | None
    # For equity_total: reported, calculated or parent.
    sec_method: str | None
    accession: str | None
    # As the PDF prints it, and its page; None where it prints none.
    printed: str | None
    page: int | None
    label: SecLabel
    reason: str


def load_sec_checks(split: str) -> list[SecCheck]:
    """The split's SEC values checked by hand; none if it has no file. Raises
    ValueError for an entry that isn't one or a pair checked twice."""
    file = SEC_CHECKS / f"sec_values_{split}.yaml"
    if not file.is_file():
        return []
    checks = [
        SecCheck.model_validate(entry)
        for entry in yaml.safe_load(file.read_text(encoding="utf-8"))
    ]
    repeated = sorted(
        f"{company} {metric}"
        for (company, metric), n in Counter(
            (check.company, check.metric) for check in checks
        ).items()
        if n > 1
    )
    if repeated:
        raise ValueError(f"{file}: checked more than once: {', '.join(repeated)}")
    return checks
