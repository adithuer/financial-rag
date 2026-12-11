"""Answers without documents, with a fake model."""

import asyncio
from decimal import Decimal

from fake_llm import FakeModel, reply
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from financial_rag.evaluation.answers import (
    CLOSED_BOOK_RULES,
    answer_closed_book,
    closed_book_messages,
)
from financial_rag.query.llm import Usage
from financial_rag.query.rag import RagAnswer

QUESTION = "What was Acme's revenue in 2019?"


def ask(*replies: str) -> tuple[RagAnswer, FakeModel]:
    model = FakeModel(replies=list(replies))
    return asyncio.run(answer_closed_book(model, QUESTION)), model


def test_the_rules_then_the_examples_then_the_question_alone() -> None:
    system, *examples, question = closed_book_messages(QUESTION)

    assert isinstance(system, SystemMessage)
    assert system.content == CLOSED_BOOK_RULES
    assert [type(message) for message in examples] == [
        HumanMessage,
        AIMessage,
        HumanMessage,
        AIMessage,
    ]
    assert question == HumanMessage(f"Question: {QUESTION}")


def test_an_answer_is_taken_without_the_guard() -> None:
    # No source prints 6,000; the guard would block it.
    answer, model = ask(
        reply("Revenue was 6,000 in 2019.", [], number="6,000", unit="USD millions")
    )

    assert answer == RagAnswer(
        kind="answer",
        text="Revenue was 6,000 in 2019.",
        unit="USD millions",
        number="6,000",
    )
    assert len(model.received) == 1


def test_a_formula_is_calculated_with_its_own_numbers() -> None:
    answer, _ = ask(reply("Revenue grew by {result}%.", [], "(120 - 100) / 100 * 100"))

    assert answer.text == "Revenue grew by 20.00%."
    assert answer.value == Decimal(20)


def test_a_formula_that_cant_be_calculated_is_kept_without_a_retry() -> None:
    answer, model = ask(reply("Revenue grew by {result}%.", [], "1 / 0"))

    assert answer.kind == "answer"
    assert answer.text == "Revenue grew by {result}%."
    assert answer.value is None
    assert answer.problems == ["formula: division by zero"]
    assert len(model.received) == 1


def test_not_known_is_not_found() -> None:
    answer, _ = ask(reply("", [], found=False))

    assert answer == RagAnswer(kind="not_found")


def test_its_one_call_is_counted() -> None:
    answer, _ = ask(reply("Revenue was 6,000.", [], number="6,000"))

    assert answer.usage == Usage(1, 100, 10)
