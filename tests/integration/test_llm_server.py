"""The language model server from compose.yaml, through chat_model; run with pytest -m llm."""

import pytest
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from financial_rag.config import Settings
from financial_rag.query.llm import chat_model

# Not integration: CI runs those and has no model.
pytestmark = pytest.mark.llm

CODE_WORD = "PELICAN-7"
# Tokens of one filler line up to Line 999, measured with
# qwen3:4b-instruct-2507-q4_K_M: 100 more lines added 1,300 tokens.
LINE_TOKENS = 13


class lookup_revenue(BaseModel):
    """Look up a company's revenue for one fiscal year."""

    company: str
    year: int


@pytest.fixture(scope="module")
def settings() -> Settings:
    return Settings()


def test_the_model_calls_a_tool_with_the_right_arguments(settings: Settings) -> None:
    model = chat_model(settings.llm).bind_tools([lookup_revenue])

    answer = model.invoke("What was 3M's revenue in 2019?")

    assert isinstance(answer, AIMessage)
    [call] = answer.tool_calls
    assert call["name"] == "lookup_revenue"
    assert lookup_revenue.model_validate(call["args"]) == lookup_revenue(
        company="3M", year=2019
    )


def test_long_input_is_not_cut_off(settings: Settings) -> None:
    # About 94% of the context: the code word comes first, where a cut by the
    # server (Ollama keeps the end of the input) would remove it. A server
    # that rejects the input instead fails the test with its error.
    lines = int(settings.llm.context_tokens * 0.95) // LINE_TOKENS
    prompt = "\n".join(
        [
            f"The code word is {CODE_WORD}.",
            *(f"Line {i}: this note holds no code word." for i in range(1, lines + 1)),
            "What is the code word? Answer with the code word only.",
        ]
    )

    answer = chat_model(settings.llm).invoke(prompt, max_tokens=10)

    assert answer.usage_metadata is not None
    assert answer.usage_metadata["input_tokens"] >= 0.9 * settings.llm.context_tokens
    assert CODE_WORD in answer.text
