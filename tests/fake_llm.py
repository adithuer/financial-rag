"""Fake chat models for tests of fixed RAG and the agent, which need no LLM server."""

from collections.abc import Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable
from pydantic import Field

from financial_rag.query.prompts import LlmAnswer

# What each scripted reply reports as its tokens.
USAGE = {"input_tokens": 100, "output_tokens": 10, "total_tokens": 110}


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
        message = AIMessage(self.replies.pop(0), usage_metadata=USAGE)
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


class FakeToolModel(BaseChatModel):
    """Returns the scripted messages in order, tool calls included, and records
    what it received and the tools it was given."""

    replies: list[AIMessage]
    received: list[list[BaseMessage]] = Field(default_factory=list)
    tools: list[Any] = Field(default_factory=list)

    def bind_tools(
        self, tools: Sequence[Any], **kwargs: Any
    ) -> Runnable[Any, AIMessage]:
        self.tools = list(tools)
        return self

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.received.append(list(messages))
        message = self.replies.pop(0).model_copy(update={"usage_metadata": USAGE})
        return ChatResult(generations=[ChatGeneration(message=message)])

    @property
    def _llm_type(self) -> str:
        return "fake-tools"


def call(name: str, id: str, **args: Any) -> AIMessage:
    """A reply that calls one tool."""
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": id}])
