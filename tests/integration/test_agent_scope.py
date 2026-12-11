"""The agent's company scope, set by code, against a real Postgres, with FakeTei."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

import pytest
from fake_llm import FakeToolModel, call
from helpers import FakeTei, add_company, add_document, in_transaction
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolMessage
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import Chunk, CompanyAlias
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.query.agent import AgentAnswer, ask_agent
from financial_rag.query.prompts import LlmAnswer
from financial_rag.query.tools.open_page import NO_PAGE

pytestmark = pytest.mark.integration

# Keyword search alone, so a search finds only the chunks with its words.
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
ACME = "Acme revenue was 5,829 in 2019."
GLOBEX = "Globex revenue was 9,999 in 2019."
INITECH = "Initech revenue was 777 in 2019."
NOT_FOUND = call(
    "LlmAnswer",
    "answer",
    **LlmAnswer(
        found=False, answer="", number=None, sources=[], unit="", formula=None
    ).model_dump(),
)


@dataclass(frozen=True)
class Reports:
    settings: Settings
    # Globex's document id.
    globex_report: int


@pytest.fixture
def reports(migrated: Settings) -> Reports:
    """One report each of Acme Corp, Globex and Initech, and two companies that
    a misspelt STMicroelectronics matches equally."""

    async def add(session: AsyncSession) -> Reports:
        await add_document(session, await add_company(session, "Acme Corp"), [ACME])
        globex = await add_company(session, "Globex")
        [chunk] = await add_document(session, globex, [GLOBEX])
        await add_document(session, await add_company(session, "Initech"), [INITECH])
        st = await add_company(session, "STMicroelectronics N.V.")
        await add_document(session, st, ["ST revenue was 1,234."])
        holding = await add_company(session, "ST Holding")
        session.add(CompanyAlias(company_id=holding, alias="STMicroelectronics"))
        await add_document(session, holding, ["ST Holding revenue was 567."])
        document = await session.scalar(
            select(Chunk.document_id).where(Chunk.id == chunk)
        )
        assert document is not None
        return Reports(migrated.model_copy(update={"retrieval": RETRIEVAL}), document)

    return in_transaction(migrated, add)


def ask(
    reports: Reports,
    question: str,
    *replies: AIMessage,
    history: Sequence[BaseMessage] = (),
) -> tuple[AgentAnswer, FakeToolModel]:
    model = FakeToolModel(replies=list(replies))

    async def main() -> AgentAnswer:
        engine = create_engine(reports.settings)
        tei = FakeTei().client()
        try:
            async with create_sessionmaker(engine)() as session:
                return await ask_agent(
                    session, tei, tei, model, reports.settings, question, history
                )
        finally:
            await tei.aclose()
            await engine.dispose()

    return asyncio.run(main()), model


def tool_results(model: FakeToolModel) -> list[str]:
    """The tool results the model saw by its last call."""
    return [m.text for m in model.received[-1] if isinstance(m, ToolMessage)]


def test_once_a_company_is_found_no_tool_reaches_another(reports: Reports) -> None:
    _, model = ask(
        reports,
        "What was Acme Corp's revenue in 2019?",
        call("search", "s1", query="Globex revenue 9,999"),
        call("open_page", "p1", document=reports.globex_report, page=1),
        NOT_FOUND,
    )

    found, page = tool_results(model)
    assert ACME in found
    assert GLOBEX not in found
    assert page == NO_PAGE


def test_a_company_argument_is_rejected(reports: Reports) -> None:
    result, model = ask(
        reports,
        "What was Acme Corp's revenue in 2019?",
        call("search", "s1", query="revenue", company="Globex"),
        NOT_FOUND,
    )

    [error] = [m for m in model.received[-1] if isinstance(m, ToolMessage)]
    assert error.status == "error"
    assert "company" in error.text
    assert GLOBEX not in error.text
    assert result.answer.kind == "not_found"


def test_a_follow_up_without_a_company_keeps_the_earlier_one(reports: Reports) -> None:
    history = [
        HumanMessage("What was Acme Corp's revenue in 2019?"),
        AIMessage("Revenue was 5,829 in 2019."),
    ]

    _, model = ask(
        reports,
        "And what was the revenue of the year before?",
        call("search", "s1", query="revenue"),
        NOT_FOUND,
        history=history,
    )

    [found] = tool_results(model)
    assert ACME in found
    assert GLOBEX not in found and INITECH not in found
    # The model sees the conversation before the question.
    assert [m.text for m in model.received[0][1:3]] == [m.text for m in history]


def test_a_follow_up_that_names_another_company_moves_to_it(reports: Reports) -> None:
    _, model = ask(
        reports,
        "And what was Globex's revenue?",
        call("search", "s1", query="revenue"),
        NOT_FOUND,
        history=[HumanMessage("What was Acme Corp's revenue in 2019?")],
    )

    [found] = tool_results(model)
    assert GLOBEX in found
    assert ACME not in found


def test_a_comparison_reaches_both_companies_and_no_other(reports: Reports) -> None:
    _, model = ask(
        reports,
        "Compare the revenue of Acme Corp and Globex in 2019.",
        call("search", "s1", query="revenue"),
        NOT_FOUND,
    )

    [found] = tool_results(model)
    assert ACME in found and GLOBEX in found
    assert INITECH not in found


def test_without_a_company_the_tools_reach_all_documents(reports: Reports) -> None:
    _, model = ask(
        reports,
        "Which company had the highest revenue in 2019?",
        call("search", "s1", query="revenue"),
        NOT_FOUND,
    )

    [found] = tool_results(model)
    assert all(text in found for text in (ACME, GLOBEX, INITECH))


def test_several_matching_companies_are_asked_back_without_the_llm(
    reports: Reports,
) -> None:
    result, model = ask(reports, "What was the gross margin for STMicrroelectronics?")

    assert result.answer.kind == "ask_company"
    assert sorted(result.answer.candidates) == ["ST Holding", "STMicroelectronics N.V."]
    assert model.received == []
