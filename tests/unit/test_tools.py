import asyncio
from decimal import Decimal
from typing import Any, cast

import pytest
from pydantic import ValidationError

from financial_rag.config import RetrievalSettings
from financial_rag.query.prompts import Source, source_block
from financial_rag.query.tools import make_tools
from financial_rag.query.tools.reading import Reading

TABLE = Source(
    1, "Acme", 2019, 4, 4, "table", "| | 2019 | 2018 |\n| Revenue | 5,829 | 5,735 |", 7
)


def reading(question: str = "How did Acme's revenue change?") -> Reading:
    # calculate reads no database or service.
    none = cast(Any, None)
    return Reading(
        none, none, none, cast(RetrievalSettings, None), (), question, [TABLE]
    )


def run(tool_name: str, state: Reading, **args: Any) -> Any:
    [tool] = [tool for tool in make_tools(state) if tool.name == tool_name]
    return asyncio.run(tool.ainvoke(args))


def test_calculate_uses_numbers_of_the_sources_read_and_records_the_result() -> None:
    state = reading()

    shown = run("calculate", state, formula="(5829 - 5735) / 5735 * 100")

    assert shown == "1.6391"
    assert state.calculated == [Decimal(94) / Decimal(5735) * 100]


def test_a_later_formula_may_use_an_earlier_result_as_shown() -> None:
    state = reading()
    run("calculate", state, formula="5829 - 5735")

    assert run("calculate", state, formula="94 / 2") == "47"


def test_the_questions_numbers_may_be_used() -> None:
    assert run(
        "calculate", reading("Is 5,829 above 5,000?"), formula="5829 - 5000"
    ) == ("829")


def test_a_number_nobody_printed_comes_back_as_an_error_message() -> None:
    state = reading()

    message = run("calculate", state, formula="5829 - 1234")

    assert message == "numbers not printed in the sources: 1234"
    assert state.calculated == []


def test_a_formula_that_cant_be_calculated_comes_back_as_an_error_message() -> None:
    assert run("calculate", reading(), formula="5829 / (5735 - 5735)") == (
        "division by zero"
    )


@pytest.mark.parametrize(
    ("tool_name", "args"),
    [
        ("search", {"query": ""}),
        ("search", {}),
        ("open_page", {"document": 0, "page": 1}),
        ("open_page", {"document": 7, "page": "four"}),
        ("calculate", {"formula": ""}),
        ("search", {"query": "revenue", "company": "Globex"}),
    ],
)
def test_invalid_arguments_are_rejected_before_the_tool_runs(
    tool_name: str, args: dict[str, Any]
) -> None:
    with pytest.raises(ValidationError):
        run(tool_name, reading(), **args)


def test_the_agents_source_block_shows_its_document() -> None:
    assert '<source id="1" document="7" company="Acme"' in source_block(
        TABLE, document=True
    )
    assert "document=" not in source_block(TABLE)
