"""The agent with scripted tool calls against a real Postgres, with FakeTei."""

import asyncio
from dataclasses import dataclass

import pytest
from fake_llm import FakeToolModel, call
from helpers import FakeTei, add_company, add_document, in_transaction
from langchain_core.messages import AIMessage, ToolMessage
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import Chunk
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.query.agent import (
    NO_ANSWER,
    RECURSION_LIMIT,
    AgentAnswer,
    ToolCall,
    answer_with_agent,
)
from financial_rag.query.llm import Usage
from financial_rag.query.prompts import AGENT_RULES, LlmAnswer
from financial_rag.query.tools.reading import Reading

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
TURNOVER = "Acme turnover was 5,735 in 2018."
STAFF = "Acme staff grew to 120 in 2019."
QUESTION = "By what percentage did Acme's sales grow from 2018 to 2019?"


@dataclass(frozen=True)
class Report:
    settings: Settings
    acme: int
    document: int


@pytest.fixture
def report(migrated: Settings) -> Report:
    """Acme's report: sales and turnover on page 1, staff on page 2."""

    async def add(session: AsyncSession) -> Report:
        acme = await add_company(session, "Acme Corp")
        [first, _, staff] = await add_document(session, acme, [SALES, TURNOVER, STAFF])
        await session.execute(
            update(Chunk).where(Chunk.id == staff).values(page=2, page_to=2)
        )
        document = await session.scalar(
            select(Chunk.document_id).where(Chunk.id == first)
        )
        assert document is not None
        return Report(migrated, acme, document)

    return in_transaction(migrated, add)


def answer(
    text: str,
    sources: list[int],
    formula: str | None = None,
    number: str | None = None,
    found: bool = True,
    id: str = "answer",
) -> AIMessage:
    """A reply that gives the structured answer."""
    fields = LlmAnswer(
        found=found,
        answer=text,
        number=number,
        sources=sources,
        unit="%" if formula else "USD millions",
        formula=formula,
    ).model_dump()
    return call("LlmAnswer", id, **fields)


def ask(report: Report, *replies: AIMessage) -> tuple[AgentAnswer, FakeToolModel]:
    model = FakeToolModel(replies=list(replies))

    async def main() -> AgentAnswer:
        engine = create_engine(report.settings)
        tei = FakeTei().client()
        try:
            async with create_sessionmaker(engine)() as session:
                reading = Reading(
                    session, tei, tei, RETRIEVAL, (report.acme,), QUESTION
                )
                return await answer_with_agent(model, reading)
        finally:
            await tei.aclose()
            await engine.dispose()

    return asyncio.run(main()), model


def tool_results(model: FakeToolModel) -> list[ToolMessage]:
    """The tool results the model saw by its last call."""
    return [m for m in model.received[-1] if isinstance(m, ToolMessage)]


def test_a_second_search_finds_what_the_first_missed(report: Report) -> None:
    formula = "(5829 - 5735) / 5735 * 100"

    result, model = ask(
        report,
        call("search", "s1", query="sales"),
        call("search", "s2", query="turnover"),
        answer("Sales grew by {result}%.", [1, 2], formula),
    )

    assert result.answer.kind == "answer"
    assert result.answer.text == "Sales grew by 1.64%."
    assert [s.text for s in result.answer.sources] == [SALES, TURNOVER]
    assert result.tool_calls == [
        ToolCall("search", {"query": "sales"}),
        ToolCall("search", {"query": "turnover"}),
    ]
    first, second = tool_results(model)
    assert SALES in first.text and TURNOVER not in first.text
    assert TURNOVER in second.text


def test_the_agent_opens_a_page_a_search_led_to(report: Report) -> None:
    result, model = ask(
        report,
        call("search", "s1", query="sales"),
        call("open_page", "p1", document=report.document, page=2),
        answer("Staff grew to 120 in 2019.", [2], number="120"),
    )

    assert result.answer.kind == "answer"
    assert [s.text for s in result.answer.sources] == [STAFF]
    assert f'document="{report.document}"' in tool_results(model)[0].text


def test_a_result_of_the_calculate_tool_supports_the_answer(report: Report) -> None:
    result, model = ask(
        report,
        call("search", "s1", query="sales"),
        call("search", "s2", query="turnover"),
        call("calculate", "c1", formula="(5829 - 5735) / 5735 * 100"),
        answer("Sales grew by 1.64%.", [1, 2], number="1.64"),
    )

    assert tool_results(model)[-1].text == "1.6391"
    assert result.answer.kind == "answer"
    assert result.answer.text == "Sales grew by 1.64%."
    assert result.answer.problems == []


def test_a_bad_argument_comes_back_and_the_agent_corrects_it(report: Report) -> None:
    result, model = ask(
        report,
        call("open_page", "p1", document="the report", page=2),
        call("open_page", "p2", document=report.document, page=2),
        answer("Staff grew to 120 in 2019.", [1], number="120"),
    )

    error, page = tool_results(model)
    assert error.status == "error"
    assert "document" in error.text
    assert STAFF in page.text
    assert result.answer.kind == "answer"
    assert [c.args for c in result.tool_calls] == [
        {"document": "the report", "page": 2},
        {"document": report.document, "page": 2},
    ]


def test_the_guard_rejects_an_unsupported_number_and_the_retry_passes(
    report: Report,
) -> None:
    result, model = ask(
        report,
        call("search", "s1", query="sales"),
        answer("Sales were 6,000 in 2019.", [1], number="6,000", id="a1"),
        answer("Sales were 5,829 in 2019.", [1], number="5,829", id="a2"),
    )

    assert result.answer.kind == "answer"
    assert result.answer.text == "Sales were 5,829 in 2019."
    assert result.answer.problems == ["unsupported: 6000"]
    assert "6000" in model.received[-1][-1].text
    # Both attempts' calls: the search, the rejected and the passing answer.
    assert result.answer.usage == Usage(3, 300, 30)


def test_two_rejected_answers_give_the_sources_read(report: Report) -> None:
    result, _ = ask(
        report,
        call("search", "s1", query="sales"),
        answer("Sales were 6,000 in 2019.", [1], number="6,000", id="a1"),
        answer("Sales were 7,000 in 2019.", [1], number="7,000", id="a2"),
    )

    assert result.answer.kind == "sources_only"
    assert [s.text for s in result.answer.sources] == [SALES]
    assert result.answer.problems == ["unsupported: 6000", "unsupported: 7000"]


def test_a_formula_with_a_number_from_no_cited_source_is_rejected(
    report: Report,
) -> None:
    result, _ = ask(
        report,
        call("search", "s1", query="sales"),
        call("search", "s2", query="turnover"),
        # Cites only the first source, but uses the second one's number.
        answer("Sales grew by {result}%.", [1], "(5829 - 5735) / 5735 * 100", id="a1"),
        answer("Sales grew by {result}%.", [1, 2], "(5829 - 5735) / 5735 * 100"),
    )

    assert result.answer.kind == "answer"
    assert result.answer.problems == [
        "formula: numbers not printed in the sources: 5735"
    ]


def test_an_answer_in_plain_text_is_asked_for_in_the_response_format(
    report: Report,
) -> None:
    fields = LlmAnswer(
        found=True,
        answer="Sales were 5,829 in 2019.",
        number="5,829",
        sources=[1],
        unit="USD millions",
        formula=None,
    )

    result, model = ask(
        report,
        call("search", "s1", query="sales"),
        AIMessage("Sales were 5,829 in 2019."),
        AIMessage(fields.model_dump_json()),
    )

    assert result.answer.kind == "answer"
    assert result.answer.text == "Sales were 5,829 in 2019."
    assert result.answer.problems == []
    last = model.received[-1]
    assert last[0].text == AGENT_RULES
    assert last[-2].text == "Sales were 5,829 in 2019."
    assert last[-1].text == NO_ANSWER.text
    assert result.answer.usage == Usage(3, 300, 30)


def test_the_recursion_limit_stops_endless_searching(report: Report) -> None:
    searches = [call("search", f"s{i}", query="sales") for i in range(RECURSION_LIMIT)]

    result, _ = ask(report, *searches)

    assert result.answer.kind == "sources_only"
    assert result.answer.problems == ["too many steps"]
    assert [s.text for s in result.answer.sources] == [SALES]
    assert 1 < len(result.tool_calls) < RECURSION_LIMIT
    # A stopped run still counts the calls it made.
    assert result.answer.usage is not None
    assert result.answer.usage.calls == len(result.tool_calls)


def test_not_found_ends_without_an_answer(report: Report) -> None:
    result, _ = ask(
        report,
        call("search", "s1", query="dividends"),
        answer("", [], found=False),
    )

    assert result.answer.kind == "not_found"
    assert result.tool_calls == [ToolCall("search", {"query": "dividends"})]


def test_the_agent_gets_its_rules_and_tool_results_as_tagged_sources(
    report: Report,
) -> None:
    _, model = ask(
        report,
        call("search", "s1", query="sales"),
        answer("Sales were 5,829 in 2019.", [1], number="5,829"),
    )

    assert model.received[0][0].text == AGENT_RULES
    [result] = tool_results(model)
    assert result.text.startswith("<source id=")
