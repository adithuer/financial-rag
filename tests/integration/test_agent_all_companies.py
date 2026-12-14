"""The agent with the two tools about all companies, with scripted tool calls,
against a real Postgres with FakeTei and keyword search only."""

import asyncio
from collections.abc import Sequence
from decimal import Decimal

import pytest
from fake_llm import FakeToolModel, call
from helpers import FakeTei, add_company, add_document, in_transaction
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import Chunk, CompanyMetric, Document
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.query.agent import AgentAnswer, ToolCall, ask_agent
from financial_rag.query.llm import Usage
from financial_rag.query.prompts import ALL_COMPANIES_RULES, LlmValue
from financial_rag.query.tools.check_companies import CheckAnswer
from financial_rag.query.tools.check_companies import render as render_check
from financial_rag.query.tools.metrics import MetricsAnswer
from financial_rag.query.tools.metrics import render as render_metrics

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
# Company -> its annual report for 2022 and its total equity in millions.
COMPANIES = {
    "Acme Corp": ("Acme research expenses in millions of USD, 2022: 150.", -6_003),
    "Globex": ("Globex research expenses in millions of USD, 2022: 80.", 8_735),
}
NEGATIVE_EQUITY = "Which companies had negative equity in 2022?"
EQUITY_ARGUMENTS = {
    "metric": "equity_total",
    "fiscal_year": 2022,
    "comparison": "<",
    "limit_millions": 0,
}
TOOLS = ["search", "open_page", "calculate"]


@pytest.fixture
def stored(migrated: Settings) -> Settings:
    settings = migrated.model_copy(update={"retrieval": RETRIEVAL})

    async def add(session: AsyncSession) -> None:
        for name, (text, equity) in COMPANIES.items():
            company = await add_company(session, name)
            [chunk] = await add_document(session, company, [text])
            document = await session.scalar(
                select(Chunk.document_id).where(Chunk.id == chunk)
            )
            assert document is not None
            await session.execute(
                update(Document)
                .where(Document.id == document)
                .values(doc_type="annual", report_year=2022, title=f"{name} 2022")
            )
            session.add(
                CompanyMetric(
                    metric="equity_total",
                    fiscal_year=2022,
                    company_id=company,
                    value=Decimal(equity) * 1_000_000,
                    unit="USD",
                    method="reported",
                    document_id=document,
                    page=1,
                )
            )

    in_transaction(settings, add)
    return settings


def ask(
    settings: Settings,
    question: str,
    *replies: AIMessage,
    history: Sequence[BaseMessage] = (),
) -> tuple[AgentAnswer, FakeToolModel]:
    model = FakeToolModel(replies=list(replies))

    async def main() -> AgentAnswer:
        engine = create_engine(settings)
        tei = FakeTei().client()
        try:
            async with create_sessionmaker(engine)() as session:
                return await ask_agent(
                    session, tei, tei, model, settings, question, history
                )
        finally:
            await tei.aclose()
            await engine.dispose()

    return asyncio.run(main()), model


def tool_names(model: FakeToolModel) -> list[str]:
    return [tool.name for tool in model.tools if tool.name != "LlmAnswer"]


def test_the_list_of_query_metrics_is_the_answer(stored: Settings) -> None:
    result, model = ask(
        stored, NEGATIVE_EQUITY, call("query_metrics", "m1", **EQUITY_ARGUMENTS)
    )

    assert isinstance(result.all_companies, MetricsAnswer)
    assert result.answer.kind == "all_companies"
    assert result.answer.text == render_metrics(result.all_companies)
    assert result.answer.text.startswith(
        "Total equity (equity_total), fiscal year 2022, below 0 million USD: "
        "1 of 2 companies match."
    )
    assert result.tool_calls == [ToolCall("query_metrics", EQUITY_ARGUMENTS)]
    # The loop stops after the tool: one LLM call.
    assert result.answer.usage == Usage(1, 100, 10)
    assert tool_names(model) == [*TOOLS, "query_metrics", "check_each_company"]
    [system, *_] = model.received[0]
    assert system.text.endswith(ALL_COMPANIES_RULES)


def test_check_each_company_reads_each_report_with_the_same_model(
    stored: Settings,
) -> None:
    arguments = {
        "what": "Research expenses",
        "fiscal_year": 2022,
        "comparison": ">",
        "limit_millions": 100,
    }
    replies = [
        AIMessage(
            LlmValue(
                found=True,
                source=1,
                printed=printed,
                scale="millions",
                currency="USD",
                fiscal_year=2022,
            ).model_dump_json()
        )
        for printed in ("150", "80")
    ]

    result, model = ask(
        stored,
        "Which companies spent more than 100 million on research in 2022?",
        call("check_each_company", "c1", **arguments),
        *replies,
    )

    assert isinstance(result.all_companies, CheckAnswer)
    assert result.answer.text == render_check(result.all_companies)
    assert {c.name: c.group for c in result.all_companies.companies} == {
        "Acme Corp": "match",
        "Globex": "no_match",
    }
    # The agent's call and the two extractions.
    assert result.answer.usage == Usage(3, 300, 30)
    assert len(model.received) == 3


def test_a_bad_argument_comes_back_and_is_corrected(stored: Settings) -> None:
    wrong = EQUITY_ARGUMENTS | {"metric": "equity_noncontrolling"}

    result, model = ask(
        stored,
        NEGATIVE_EQUITY,
        call("query_metrics", "m1", **wrong),
        call("query_metrics", "m2", **EQUITY_ARGUMENTS),
    )

    assert result.answer.kind == "all_companies"
    assert [c.args["metric"] for c in result.tool_calls] == [
        "equity_noncontrolling",
        "equity_total",
    ]
    [problem] = result.answer.problems
    assert problem.startswith("query_metrics failed:")
    error = model.received[1][-1]
    assert isinstance(error, ToolMessage)
    assert error.status == "error"
    assert "equity_noncontrolling" in error.text


def test_two_failed_calls_end_without_an_answer(stored: Settings) -> None:
    wrong = EQUITY_ARGUMENTS | {"metric": "revenue"}

    result, _ = ask(
        stored,
        NEGATIVE_EQUITY,
        call("query_metrics", "m1", **wrong),
        call("query_metrics", "m2", **wrong),
    )

    assert result.all_companies is None
    assert result.answer.kind == "sources_only"
    assert len(result.answer.problems) == 2


@pytest.mark.parametrize(
    "history",
    [(), (HumanMessage("Tell me about Acme Corp."), AIMessage("Acme sells anvils."))],
    ids=["in the question", "in an earlier message"],
)
def test_with_a_company_the_agent_gets_only_its_three_tools(
    stored: Settings, history: Sequence[BaseMessage]
) -> None:
    question = (
        "What were Acme Corp's research expenses?" if not history else "And in 2022?"
    )
    not_found = AIMessage(
        "",
        tool_calls=[
            {
                "name": "LlmAnswer",
                "args": {
                    "found": False,
                    "answer": "",
                    "number": None,
                    "sources": [],
                    "unit": "",
                    "formula": None,
                },
                "id": "a1",
            }
        ],
    )

    result, model = ask(stored, question, not_found, history=history)

    assert result.answer.kind == "not_found"
    assert tool_names(model) == TOOLS
    [system, *_] = model.received[0]
    assert ALL_COMPANIES_RULES not in system.text
