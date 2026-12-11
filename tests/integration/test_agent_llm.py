"""The agent with the language model from compose.yaml, against a real Postgres,
with FakeTei; run with pytest -m llm."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

import pytest
from helpers import FakeTei, add_company, add_document, in_transaction
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.query.agent import AgentAnswer, ask_agent
from financial_rag.query.llm import chat_model

# Not integration: CI runs those and has no model.
pytestmark = pytest.mark.llm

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
SALES = "Acme sales were 5,829 in 2019."
EARLIER_SALES = "Acme sales were 5,735 in 2018."
STAFF = "Acme staff grew to 120 in 2019."
GLOBEX = "Globex sales were 9,999 in 2019."


@dataclass(frozen=True)
class Reports:
    settings: Settings


@pytest.fixture
def reports(migrated: Settings) -> Reports:
    """One report each of Acme Corp and Globex."""

    async def add(session: AsyncSession) -> Reports:
        acme = await add_company(session, "Acme Corp")
        await add_document(session, acme, [SALES, EARLIER_SALES, STAFF])
        await add_document(session, await add_company(session, "Globex"), [GLOBEX])
        return Reports(migrated.model_copy(update={"retrieval": RETRIEVAL}))

    return in_transaction(migrated, add)


def ask(
    reports: Reports, question: str, history: Sequence[BaseMessage] = ()
) -> AgentAnswer:
    async def main() -> AgentAnswer:
        engine = create_engine(reports.settings)
        tei = FakeTei().client()
        try:
            async with create_sessionmaker(engine)() as session:
                return await ask_agent(
                    session,
                    tei,
                    tei,
                    chat_model(reports.settings.llm),
                    reports.settings,
                    question,
                    history,
                )
        finally:
            await tei.aclose()
            await engine.dispose()

    return asyncio.run(main())


def test_the_agent_searches_and_calculates(reports: Reports) -> None:
    result = ask(
        reports, "By what percentage did Acme Corp's sales grow from 2018 to 2019?"
    )

    assert result.answer.kind == "answer", result
    assert "1.64" in result.answer.text
    assert result.tool_calls[0].name == "search"


def test_a_follow_up_stays_with_the_company(reports: Reports) -> None:
    history = [
        HumanMessage("What were Acme Corp's sales in 2019?"),
        AIMessage("Acme Corp's sales were 5,829 in 2019."),
    ]

    result = ask(reports, "How many staff did it have in 2019?", history)

    assert result.answer.kind == "answer", result
    assert "120" in result.answer.text


def test_a_comparison_reads_both_companies(reports: Reports) -> None:
    result = ask(reports, "Which had higher sales in 2019, Acme Corp or Globex?")

    assert result.answer.kind == "answer", result
    assert "Globex" in result.answer.text
    texts = [source.text for source in result.answer.sources]
    assert SALES in texts and GLOBEX in texts
