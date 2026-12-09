"""A fake chat model for tests of fixed RAG, which need no LLM server."""

from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field

from financial_rag.query.prompts import LlmAnswer


class FakeModel(BaseChatModel):
    """Returns the replies in order and records what it received."""

    replies: list[str]
    received: list[list[BaseMessage]] = Field(default_factory=list)
    options: list[dict[str, Any]] = Field(default_factory=list)

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.received.append(list(messages))
        self.options.append(kwargs)
        message = AIMessage(self.replies.pop(0))
        return ChatResult(generations=[ChatGeneration(message=message)])

    @property
    def _llm_type(self) -> str:
        return "fake"


def reply(
    answer: str,
    sources: list[int],
    formula: str | None = None,
    unit: str = "USD millions",
    found: bool = True,
    number: str | None = None,
) -> str:
    return LlmAnswer(
        found=found,
        answer=answer,
        sources=sources,
        unit=unit,
        formula=formula,
        number=number,
    ).model_dump_json()
