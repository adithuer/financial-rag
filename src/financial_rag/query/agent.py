"""The agent: the LLM decides when and how often to search, read a page or calculate.

Code still sets the companies the tools reach (query/tools) and checks the
final answer as fixed RAG does: the LLM ends with the same structured answer,
whose numbers must be printed in the sources it cites, in the question, or
calculated. After one failed retry the user gets the sources it read instead.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import httpx
from langchain.agents import create_agent
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import (
    AIMessage,
    BaseMessage,
    HumanMessage,
    SystemMessage,
)
from langgraph.errors import GraphRecursionError
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.numbers import numbers_in
from financial_rag.query.companies import CompanyLookup, lookup_companies
from financial_rag.query.llm import NO_CALLS, usage_of
from financial_rag.query.prompts import AGENT_RULES, LlmAnswer
from financial_rag.query.rag import RESPONSE_FORMAT, RagAnswer, check_answer
from financial_rag.query.tools import make_tools
from financial_rag.query.tools.reading import Reading

# LangGraph's steps per run: each model call and each round of tool calls is
# one, so about 5 rounds of tools and the answer (decisions.md).
RECURSION_LIMIT = 12

# The message after a run that ended without the structured answer, before
# the call that asks for it in RESPONSE_FORMAT: Ollama ignores the tool_choice
# that ToolStrategy sets, and qwen3:4b then answers in plain text
# (decisions.md).
NO_ANSWER = HumanMessage(
    "You ended without an answer. Answer again in the required structured form."
)


@dataclass(frozen=True)
class ToolCall:
    """A tool call as the LLM wrote it, arguments unchecked."""

    name: str
    args: dict[str, Any]


@dataclass(frozen=True)
class AgentAnswer:
    answer: RagAnswer
    # Every call of search, open_page and calculate, in order.
    tool_calls: list[ToolCall] = field(default_factory=list)


async def ask_agent(
    session: AsyncSession,
    tei: httpx.AsyncClient,
    reranker: httpx.AsyncClient,
    model: BaseChatModel,
    settings: Settings,
    question: str,
    history: Sequence[BaseMessage] = (),
) -> AgentAnswer:
    """The agent's answer to the question, from the documents of the companies
    it names, or, if it names none, those of the latest earlier user message
    that does; without any, the tools reach all documents.

    history: the conversation before the question. `tei` and `reranker` have
    the two services' URLs as their base URLs.
    """
    lookup = await _lookup(session, question, history)
    if lookup.kind == "candidates":
        return AgentAnswer(
            RagAnswer(
                kind="ask_company",
                candidates=[c.name for c in lookup.companies],
                usage=NO_CALLS,
            )
        )
    reading = Reading(
        session,
        tei,
        reranker,
        settings.retrieval,
        tuple(c.id for c in lookup.companies),
        question,
    )
    return await answer_with_agent(model, reading, history)


async def _lookup(
    session: AsyncSession, question: str, history: Sequence[BaseMessage]
) -> CompanyLookup:
    """Step 13's lookup on the question, then on earlier user messages, newest
    first, until one names a company."""
    lookup = await lookup_companies(session, question)
    for message in reversed(history):
        if lookup.kind != "none":
            break
        if isinstance(message, HumanMessage):
            lookup = await lookup_companies(session, message.text)
    return lookup


async def answer_with_agent(
    model: BaseChatModel, reading: Reading, history: Sequence[BaseMessage] = ()
) -> AgentAnswer:
    """The agent's answer to reading.question with reading's scope, checked,
    with one retry that continues the conversation.

    A run that ends without the structured answer gets one more call that
    asks for it in RESPONSE_FORMAT.
    """
    tools = make_tools(reading)
    names = {tool.name for tool in tools}
    agent = create_agent(
        model,
        tools,
        system_prompt=AGENT_RULES,
        response_format=ToolStrategy(LlmAnswer),
    )
    conversation: list[BaseMessage] = [*history, HumanMessage(reading.question)]
    calls: list[ToolCall] = []
    problems: list[str] = []
    # The LLM's replies of both attempts; the history's are earlier answers.
    replies: list[AIMessage] = []
    for _ in range(2):
        state, stopped = await _run(agent, conversation)
        messages: list[BaseMessage] = state["messages"]
        new = [m for m in messages[len(conversation) :] if isinstance(m, AIMessage)]
        replies += new
        calls += [
            ToolCall(call["name"], call["args"])
            for message in new
            for call in message.tool_calls
            if call["name"] in names
        ]
        if stopped:
            problems.append("too many steps")
            break
        parsed: LlmAnswer | None = state.get("structured_response")
        if parsed is None:
            reply = await model.bind(response_format=RESPONSE_FORMAT).ainvoke(
                [SystemMessage(AGENT_RULES), *messages, NO_ANSWER]
            )
            replies.append(reply)
            parsed = LlmAnswer.model_validate_json(reply.text)
            messages = [*messages, NO_ANSWER, reply]
        if not parsed.found:
            answer = RagAnswer(
                kind="not_found", problems=problems, usage=usage_of(replies)
            )
            return AgentAnswer(answer, calls)
        cited = [source for source in reading.sources if source.id in parsed.sources]
        printed = numbers_in(reading.question).union(
            reading.shown, *(numbers_in(source.text) for source in cited)
        )
        checked = check_answer(parsed, cited, printed, reading.calculated)
        if isinstance(checked, RagAnswer):
            answer = replace(checked, problems=problems, usage=usage_of(replies))
            return AgentAnswer(answer, calls)
        problems.append(checked.problem)
        conversation = [*messages, checked.retry]
    answer = RagAnswer(
        kind="sources_only",
        sources=list(reading.sources),
        problems=problems,
        usage=usage_of(replies),
    )
    return AgentAnswer(answer, calls)


async def _run(
    agent: Any, conversation: list[BaseMessage]
) -> tuple[dict[str, Any], bool]:
    """The agent's last state, and whether RECURSION_LIMIT stopped it."""
    state: dict[str, Any] = {"messages": conversation}
    try:
        async for state in agent.astream(
            {"messages": conversation},
            {"recursion_limit": RECURSION_LIMIT},
            stream_mode="values",
        ):
            pass
    except GraphRecursionError:
        return state, True
    return state, False
