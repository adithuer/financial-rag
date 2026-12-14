"""answer_messages against a real Postgres, with FakeTei and scripted tool calls:
the answer and the request_log row that records how it was produced."""

import asyncio
from collections.abc import Sequence
from dataclasses import dataclass

import pytest
from fake_llm import FakeToolModel, call
from helpers import FakeTei, add_company, add_document, in_transaction
from langchain_core.messages import AIMessage
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.api.answering import Answered, ChatMessage, answer_messages
from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import CompanyAlias, RequestLog
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.query.prompts import LlmAnswer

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
SALES = "Acme sales were 5,829 in 2019."
STAFF = "Acme staff grew to 120 in 2019."


@dataclass(frozen=True)
class Reports:
    settings: Settings
    acme: int
    # The chunks' ids: sales, staff.
    chunks: list[int]


@pytest.fixture
def reports(migrated: Settings) -> Reports:
    """Acme's report, and two companies a misspelt STMicroelectronics matches."""

    async def add(session: AsyncSession) -> Reports:
        acme = await add_company(session, "Acme Corp")
        chunks = await add_document(session, acme, [SALES, STAFF])
        st = await add_company(session, "STMicroelectronics N.V.")
        await add_document(session, st, ["ST revenue was 1,234."])
        holding = await add_company(session, "ST Holding")
        session.add(CompanyAlias(company_id=holding, alias="STMicroelectronics"))
        await add_document(session, holding, ["ST Holding revenue was 567."])
        settings = migrated.model_copy(update={"retrieval": RETRIEVAL})
        return Reports(settings, acme, chunks)

    return in_transaction(migrated, add)


def answer(text: str, sources: list[int], number: str) -> AIMessage:
    fields = LlmAnswer(
        found=True,
        answer=text,
        number=number,
        sources=sources,
        unit="USD millions",
        formula=None,
    ).model_dump()
    return call("LlmAnswer", "answer", **fields)


def ask(
    reports: Reports, messages: Sequence[ChatMessage], *replies: AIMessage
) -> tuple[Answered, RequestLog, FakeToolModel]:
    model = FakeToolModel(replies=list(replies))

    async def main() -> tuple[Answered, RequestLog]:
        engine = create_engine(reports.settings)
        sessions = create_sessionmaker(engine)
        tei = FakeTei().client()
        try:
            answered = await answer_messages(
                sessions, tei, tei, model, reports.settings, messages
            )
            async with sessions() as session:
                row = await session.get_one(RequestLog, answered.request_id)
            return answered, row
        finally:
            await tei.aclose()
            await engine.dispose()

    return (*asyncio.run(main()), model)


def user(content: str) -> ChatMessage:
    return ChatMessage(role="user", content=content)


def test_an_answer_is_logged_with_how_it_was_produced(reports: Reports) -> None:
    answered, row, model = ask(
        reports,
        [
            ChatMessage(role="system", content="Open WebUI's system prompt."),
            user("What were Acme Corp's sales in 2019?"),
        ],
        call("search", "s1", query="sales"),
        answer("Acme's sales were 5,829 in 2019.", [1], "5,829"),
    )

    assert answered.result.answer.kind == "answer"
    assert answered.text.endswith("[1] Acme Corp, page 1: 5,829")
    assert row.question == "What were Acme Corp's sales in 2019?"
    assert row.answer == answered.text
    assert row.companies == [{"id": reports.acme, "name": "Acme Corp"}]
    [chunk] = row.chunks
    assert chunk["chunk_id"] == reports.chunks[0]
    assert chunk["page"] == 1
    assert chunk["cited"] is True
    assert chunk["score"] > 0
    assert row.tool_calls == [{"name": "search", "args": {"query": "sales"}}]
    assert row.answer_kind == "answer"
    assert row.problems == []
    assert row.reranker is False
    assert row.model == reports.settings.llm.model
    assert (row.llm_calls, row.input_tokens, row.output_tokens) == (2, 200, 20)
    assert row.duration_ms >= 0
    # The system message isn't history: the agent sees its own rules.
    assert not any("Open WebUI" in m.text for m in model.received[0])


def test_a_follow_up_takes_the_company_from_an_earlier_message(
    reports: Reports,
) -> None:
    _, row, _ = ask(
        reports,
        [
            user("What were Acme Corp's sales in 2019?"),
            ChatMessage(role="assistant", content="Acme's sales were 5,829."),
            user("And its staff?"),
        ],
        call("search", "s1", query="staff"),
        answer("Staff grew to 120.", [1], "120"),
    )

    assert row.question == "And its staff?"
    assert row.companies == [{"id": reports.acme, "name": "Acme Corp"}]
    assert [c["chunk_id"] for c in row.chunks] == [reports.chunks[1]]


def test_several_matching_companies_are_asked_back_and_logged(
    reports: Reports,
) -> None:
    answered, row, _ = ask(reports, [user("What was STMicrroelectronics' revenue?")])

    assert answered.text.startswith("Which company do you mean: ")
    assert row.answer_kind == "ask_company"
    assert sorted(c["name"] for c in row.companies) == [
        "ST Holding",
        "STMicroelectronics N.V.",
    ]
    assert row.chunks == []
    assert row.llm_calls == 0


def test_the_last_message_must_be_the_users(reports: Reports) -> None:
    with pytest.raises(ValueError, match="last message"):
        ask(
            reports,
            [user("Sales?"), ChatMessage(role="assistant", content="Which year?")],
        )
