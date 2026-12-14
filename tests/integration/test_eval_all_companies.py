"""The three runs of the evaluation about all companies against a real
Postgres, with FakeTei, keyword search only and fake models; Hooli is outside
the split and must never be read."""

import asyncio
from collections.abc import Awaitable, Callable
from decimal import Decimal
from typing import Any

import pytest
from fake_llm import FakeModel, FakeToolModel, call
from helpers import FakeTei, add_company, add_document, in_transaction
from langchain_core.language_models import BaseChatModel
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import Chunk, Document
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.evaluation.all_companies import (
    QUESTIONS,
    AllCompaniesResult,
    Scope,
    company_ids,
    expected_answers,
    metrics_arguments,
    run_agent,
    run_check_each_company,
    run_query_metrics,
)
from financial_rag.evaluation.sec import SecValue, SecValues
from financial_rag.ingestion.metrics import METRICS
from financial_rag.query.prompts import LlmValue

pytestmark = pytest.mark.integration

RETRIEVAL = RetrievalSettings(
    candidates=50,
    rrf_k=60,
    results=10,
    searches=["keyword"],
    keyword_ranking="bm25",
    names_removed_from=["keyword"],
    whole_tables=True,
    table_tokens=3072,
    reranker=False,
    rerank_candidates=20,
)
WORDS = (
    "total shareholders' equity attributable to the company, noncontrolling "
    "interests in equity, total equity including noncontrolling interests, net "
    "income attributable to the company and total assets"
)
# Company -> each metric's value in millions, as its report prints it.
PRINTED = {"Acme Corp": "(6,003)", "Globex": "8,735", "Hooli": "120"}
SPLIT = ["Acme Corp", "Globex"]
M = Decimal(1_000_000)


def found(printed: str) -> str:
    return LlmValue(
        found=True,
        source=1,
        printed=printed,
        scale="millions",
        currency="USD",
        fiscal_year=2022,
    ).model_dump_json()


NOT_FOUND = LlmValue(
    found=False, source=None, printed="", scale="", currency="", fiscal_year=None
).model_dump_json()


@pytest.fixture
def stored(migrated: Settings) -> Settings:
    settings = migrated.model_copy(update={"retrieval": RETRIEVAL})

    async def add(session: AsyncSession) -> None:
        for name, printed in PRINTED.items():
            company = await add_company(session, name)
            text = f"{name} in millions of USD, 2022: {WORDS}: {printed}."
            [chunk] = await add_document(session, company, [text])
            document = await session.scalar(
                select(Chunk.document_id).where(Chunk.id == chunk)
            )
            await session.execute(
                update(Document)
                .where(Document.id == document)
                .values(doc_type="annual", report_year=2022, title=f"{name} 2022")
            )

    in_transaction(settings, add)
    return settings


def sec(millions: int) -> SecValues:
    metrics = ("equity_parent", "equity_total", "net_income", "total_assets")
    values = {metric: SecValue(millions * M, "reported") for metric in metrics}
    return SecValues(2022, "a", None, values, False, [])


Run = Callable[..., Awaitable[Any]]


def evaluate(
    settings: Settings, model: BaseChatModel, run: Run, sessions: bool = False
) -> tuple[list[AllCompaniesResult], Any]:
    """The run over the split, with the results it reports."""
    results: list[AllCompaniesResult] = []

    async def main() -> Any:
        engine = create_engine(settings)
        tei = FakeTei().client()
        maker = create_sessionmaker(engine)
        try:
            async with maker() as session:
                ids = await company_ids(session, SPLIT)
                expected = expected_answers(
                    {"Acme Corp": sec(-6_003), "Globex": sec(8_735)}
                )
                scope = Scope("dev", SPLIT, ids, expected)
                first = maker if sessions else session
                return await run(
                    first, tei, tei, model, settings, scope, results.append
                )
        finally:
            await tei.aclose()
            await engine.dispose()

    returned = asyncio.run(main())
    return results, returned


def groups(result: AllCompaniesResult) -> dict[str, str]:
    return {line.company: line.group for line in result.companies}


def never_read_hooli(model: FakeModel | FakeToolModel) -> None:
    assert not any(
        PRINTED["Hooli"] in message.text
        for prompt in model.received
        for message in prompt
    )


def test_query_metrics_loads_the_split_then_asks_each_question(
    stored: Settings,
) -> None:
    # In METRICS order; no non-controlling interests, so equity adds up.
    replies = [
        found(PRINTED[name]) if metric != "equity_noncontrolling" else NOT_FOUND
        for name in SPLIT
        for metric in METRICS
    ]
    model = FakeModel(replies=replies)

    results, load = evaluate(stored, model, run_query_metrics, sessions=True)

    assert (load.reports, load.llm_calls) == (2, 10)
    assert [result.question for result in results] == [q.id for q in QUESTIONS]
    first = results[0]
    assert (first.tool, first.llm_calls, first.arguments_correct) == (
        "query_metrics",
        0,
        None,
    )
    assert first.arguments == metrics_arguments(QUESTIONS[0]).model_dump(mode="json")
    assert groups(first) == {"Acme Corp": "match", "Globex": "no_match"}
    acme = first.companies[0]
    assert (acme.expected, acme.expected_value, acme.value) == (
        "match",
        -6_003 * M,
        -6_003 * M,
    )
    assert (acme.method, acme.expected_method) == ("reported", "reported")
    assert all(result.outside == [] for result in results)
    never_read_hooli(model)


def test_check_each_company_reads_each_report_of_the_split(stored: Settings) -> None:
    replies = [found(PRINTED[name]) for _ in QUESTIONS for name in SPLIT]
    model = FakeModel(replies=replies)

    results, _ = evaluate(stored, model, run_check_each_company)

    assert len(results) == len(QUESTIONS)
    assert all(result.tool == "check_each_company" for result in results)
    assert [result.llm_calls for result in results] == [2] * len(QUESTIONS)
    assert groups(results[0]) == {"Acme Corp": "match", "Globex": "no_match"}
    assert results[0].arguments is not None
    assert results[0].arguments["what"] == (
        "Total equity including noncontrolling interests"
    )
    never_read_hooli(model)


def test_the_agent_answers_the_wording_within_the_split(stored: Settings) -> None:
    replies = [
        call(
            "query_metrics",
            f"call-{n}",
            **metrics_arguments(question).model_dump(mode="json"),
        )
        for n, question in enumerate(QUESTIONS)
    ]
    # The first question's "equity" taken as shareholders' equity: wrong.
    replies[0] = call(
        "query_metrics",
        "call-0",
        **metrics_arguments(QUESTIONS[0]).model_dump(mode="json")
        | {"metric": "equity_parent"},
    )
    model = FakeToolModel(replies=replies)

    results, _ = evaluate(stored, model, run_agent)

    assert [result.arguments_correct for result in results] == [False] + [True] * 7
    first = results[0]
    assert (first.tool, first.kind, first.tool_calls) == (
        "query_metrics",
        "all_companies",
        ["query_metrics"],
    )
    assert first.llm_calls == 1
    # The metrics weren't loaded in this test: no data for either company.
    assert groups(first) == {"Acme Corp": "no_data", "Globex": "no_data"}
    assert model.received[0][-1].text == QUESTIONS[0].question
    assert {tool.name for tool in model.tools} >= {
        "query_metrics",
        "check_each_company",
    }
