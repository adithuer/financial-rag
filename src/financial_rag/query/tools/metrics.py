"""query_metrics: a question about all companies, answered with fixed SQL on
company_metrics (step 23).

The LLM only chooses the metric, fiscal year, comparison, limit and currency;
every argument is checked. Code sets the companies: all with current
documents, or those of Reading.company_ids. Each one is listed exactly once: match, no match, unclear (total
equity that doesn't add up), other currency or no data. A missing value is
never taken as zero. With an equity metric, a company whose shareholders'
equity and total equity have different signs is shown with both.
"""

from dataclasses import dataclass, field
from decimal import Decimal
from typing import Literal

from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.db.models import Company, CompanyMetric, Document
from financial_rag.ingestion.documents import MISSING, SUPERSEDED
from financial_rag.query.tools.reading import Reading

Metric = Literal["equity_total", "equity_parent", "net_income", "total_assets"]
Comparison = Literal["<", "<=", ">", ">="]
Group = Literal["match", "no_match", "unclear", "other_currency", "no_data"]

GROUPS: tuple[Group, ...] = (
    "match",
    "no_match",
    "unclear",
    "other_currency",
    "no_data",
)
NAMES = {
    "equity_total": "Total equity",
    "equity_parent": "Shareholders' equity",
    "equity_noncontrolling": "Non-controlling interests",
    "net_income": "Net income",
    "total_assets": "Total assets",
}
EQUITY = ("equity_total", "equity_parent", "equity_noncontrolling")
WORDS = {"<": "below", "<=": "at most", ">": "above", ">=": "at least"}
MILLION = Decimal(1_000_000)
# Total equity may differ from shareholders' equity plus non-controlling
# interests by this much before the company is unclear: rounding in millions.
TOLERANCE = MILLION


class Limit(BaseModel):
    """The arguments both tools about all companies share."""

    # An argument the schema lacks, such as a company, is an error, not ignored.
    model_config = ConfigDict(extra="forbid", frozen=True)

    fiscal_year: int = Field(ge=1990, le=2100, description="The fiscal year.")
    comparison: Comparison = Field(description="How the value compares to the limit.")
    limit_millions: Decimal = Field(
        description="The limit in millions of the currency, such as 0 for negative."
    )
    currency: str = Field(
        default="USD",
        pattern=r"^[A-Z]{3}$",
        description="The limit's currency, such as USD.",
    )


class MetricsArguments(Limit):
    metric: Metric = Field(
        description=(
            "equity_total: total equity, including non-controlling interests; "
            "equity without more detail means equity_total. equity_parent: "
            "equity of the company's own shareholders. net_income: net income "
            "of the company's shareholders. total_assets: total assets."
        )
    )


@dataclass(frozen=True)
class Value:
    value: Decimal
    unit: str
    # reported, calculated or parent, as company_metrics.method.
    method: str
    document: str
    page: int | None


@dataclass(frozen=True)
class CompanyValue:
    name: str
    group: Group
    # The metric's value; none for no data.
    value: Value | None = None
    # The other equity values shown: all three for unclear, shareholders'
    # and total equity where their signs differ.
    equity: dict[str, Value] = field(default_factory=dict)


@dataclass(frozen=True)
class MetricsAnswer:
    arguments: MetricsArguments
    # Every company once, by group in GROUPS' order, then by name.
    companies: list[CompanyValue]


async def query_metrics(
    session: AsyncSession,
    arguments: MetricsArguments,
    company_ids: tuple[int, ...] = (),
) -> MetricsAnswer:
    """Every company with current documents, or of company_ids if any,
    compared on the metric."""
    companies = await current_companies(session, company_ids)
    wanted = EQUITY if arguments.metric in EQUITY else (arguments.metric,)
    rows = await session.execute(
        select(
            CompanyMetric,
            func.coalesce(Document.title, Document.file_path),
        )
        .join(Document, Document.id == CompanyMetric.document_id)
        .where(
            CompanyMetric.fiscal_year == arguments.fiscal_year,
            CompanyMetric.metric.in_(wanted),
            CompanyMetric.company_id.in_([company_id for company_id, _ in companies]),
        )
    )
    values = {
        (row.company_id, row.metric): Value(
            row.value, row.unit, row.method, document, row.page
        )
        for row, document in rows
    }
    listed = [
        _compare(
            name,
            {
                metric: values[company_id, metric]
                for metric in wanted
                if (company_id, metric) in values
            },
            arguments,
        )
        for company_id, name in companies
    ]
    listed.sort(key=lambda company: GROUPS.index(company.group))
    return MetricsAnswer(arguments, listed)


async def current_companies(
    session: AsyncSession, company_ids: tuple[int, ...] = ()
) -> list[tuple[int, str]]:
    """Id and name of every company with current documents, by name: the
    list code sets for the questions about all companies. Non-empty
    company_ids keeps only those companies."""
    current = select(Document.company_id).where(
        Document.status.not_in((SUPERSEDED, MISSING))
    )
    query = select(Company.id, Company.name).where(Company.id.in_(current))
    if company_ids:
        query = query.where(Company.id.in_(company_ids))
    rows = await session.execute(query.order_by(Company.name))
    return [(company_id, name) for company_id, name in rows]


def _compare(
    name: str, values: dict[str, Value], arguments: MetricsArguments
) -> CompanyValue:
    value = values.get(arguments.metric)
    if value is None:
        return CompanyValue(name, "no_data")
    if len(values) == len(EQUITY) and not _adds_up(values):
        return CompanyValue(name, "unclear", value, values)
    shown = {}
    total, parent = values.get("equity_total"), values.get("equity_parent")
    if total and parent and (total.value < 0) != (parent.value < 0):
        shown = {"equity_parent": parent, "equity_total": total}
    limit = arguments.limit_millions * MILLION
    if value.unit != arguments.currency and limit != 0:
        return CompanyValue(name, "other_currency", value, shown)
    group: Group = (
        "match" if matches(value.value, arguments.comparison, limit) else "no_match"
    )
    return CompanyValue(name, group, value, shown)


def matches(value: Decimal, comparison: Comparison, limit: Decimal) -> bool:
    """Whether value compares to limit as comparison says; both are exact."""
    return {
        "<": value < limit,
        "<=": value <= limit,
        ">": value > limit,
        ">=": value >= limit,
    }[comparison]


def _adds_up(values: dict[str, Value]) -> bool:
    """Whether total equity is shareholders' equity plus non-controlling
    interests, in one currency, within TOLERANCE."""
    total = values["equity_total"]
    parent = values["equity_parent"]
    noncontrolling = values["equity_noncontrolling"]
    if len({total.unit, parent.unit, noncontrolling.unit}) > 1:
        return False
    return abs(total.value - parent.value - noncontrolling.value) <= TOLERANCE


def render(answer: MetricsAnswer) -> str:
    """The answer as the user sees it: what was compared, then every company."""
    arguments = answer.arguments
    matching = sum(company.group == "match" for company in answer.companies)
    header = (
        f"{NAMES[arguments.metric]} ({arguments.metric}), fiscal year "
        f"{arguments.fiscal_year}, {WORDS[arguments.comparison]} "
        f"{millions(arguments.limit_millions * MILLION)} million "
        f"{arguments.currency}: {matching} of {len(answer.companies)} companies "
        "match."
    )
    lines = [header]
    headings = {
        "match": "Match",
        "no_match": "No match",
        "unclear": (
            "Unclear: total equity isn't shareholders' equity plus "
            "non-controlling interests"
        ),
        "other_currency": "Other currency, not compared",
        "no_data": "No data",
    }
    for group in GROUPS:
        members = [c for c in answer.companies if c.group == group]
        if not members:
            continue
        lines.append(f"{headings[group]} ({len(members)}):")
        for company in members:
            lines.append(f"- {company.name}{_details(company)}")
    return "\n".join(lines)


def _details(company: CompanyValue) -> str:
    if company.value is None:
        return ""
    if company.group == "unclear":
        return ": " + "; ".join(
            f"{NAMES[metric]} {_shown(company.equity[metric])}" for metric in EQUITY
        )
    text = f": {_shown(company.value)}"
    if company.equity:
        others = "; ".join(
            f"{NAMES[metric]} {_shown(value)}"
            for metric, value in company.equity.items()
        )
        text += f". Different signs: {others}"
    return text


def _shown(value: Value) -> str:
    how = {
        "reported": "reported",
        "calculated": "shareholders' equity plus non-controlling interests",
        "parent": "equal to shareholders' equity",
    }[value.method]
    where = value.document + (f", page {value.page}" if value.page else "")
    return f"{millions(value.value)} million {value.unit} ({how}; {where})"


def millions(value: Decimal) -> str:
    """The value in millions, as the answers show it: -6,003 or 0.5."""
    return f"{(value / MILLION).normalize():,f}"


def query_metrics_tool(reading: Reading) -> BaseTool:
    async def run(**arguments: object) -> str:
        async with reading.lock:
            answer = await query_metrics(
                reading.session,
                MetricsArguments.model_validate(arguments),
                reading.company_ids,
            )
            reading.all_companies = answer
            return render(answer)

    return StructuredTool.from_function(
        coroutine=run,
        name="query_metrics",
        description=(
            "Compare all companies on a metric read from their annual reports, "
            "such as which had negative equity in a fiscal year. Lists every "
            "company: match, no match, unclear, other currency or no data."
        ),
        args_schema=MetricsArguments,
        # Its result is the answer: the agent stops after it.
        return_direct=True,
    )
