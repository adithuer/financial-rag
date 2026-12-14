"""What /ask and the OpenAI route share: answer a conversation's last question
with the agent and log how the answer was produced."""

import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import httpx
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from pydantic import BaseModel
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from financial_rag.api.render import render
from financial_rag.config import Settings
from financial_rag.db.models import RequestLog
from financial_rag.query.agent import AgentAnswer, ask_agent


class ChatMessage(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


@dataclass(frozen=True)
class Answered:
    # The request_log row.
    request_id: int
    result: AgentAnswer
    # The answer as the user reads it.
    text: str


async def answer_messages(
    sessions: async_sessionmaker[AsyncSession],
    tei: httpx.AsyncClient,
    reranker: httpx.AsyncClient,
    model: BaseChatModel,
    settings: Settings,
    messages: Sequence[ChatMessage],
) -> Answered:
    """The answer to the last message, a user's, with the earlier user and
    assistant messages as its history; system messages are left out, as the
    rules come from code. Raises ValueError if the last message isn't a
    user's."""
    if not messages or messages[-1].role != "user":
        raise ValueError("the last message must be the user's question")
    question = messages[-1].content
    history: list[BaseMessage] = [
        HumanMessage(m.content) if m.role == "user" else AIMessage(m.content)
        for m in messages[:-1]
        if m.role != "system"
    ]
    start = time.perf_counter()
    async with sessions() as session:
        result = await ask_agent(
            session, tei, reranker, model, settings, question, history
        )
    text = render(result.answer)
    duration_ms = round((time.perf_counter() - start) * 1000)
    async with sessions.begin() as session:
        row = _row(result, settings, question, text, duration_ms)
        session.add(row)
        await session.flush()
        return Answered(row.id, result, text)


def _row(
    result: AgentAnswer,
    settings: Settings,
    question: str,
    text: str,
    duration_ms: int,
) -> RequestLog:
    answer = result.answer
    # Only a checked answer cites; sources_only shows every source read.
    cited = {s.id for s in answer.sources} if answer.kind == "answer" else set()
    usage = answer.usage
    return RequestLog(
        question=question,
        companies=[{"id": c.id, "name": c.name} for c in result.companies],
        chunks=[
            {
                "chunk_id": s.chunk_id,
                "document_id": s.document_id,
                "page": s.page,
                "page_to": s.page_to,
                "score": s.score,
                "cited": s.id in cited,
            }
            for s in result.sources_read
        ],
        reranker=settings.retrieval.reranker,
        tool_calls=[{"name": c.name, "args": c.args} for c in result.tool_calls],
        answer=text,
        answer_kind=answer.kind,
        problems=answer.problems,
        model=settings.llm.model,
        llm_calls=usage.calls if usage else 0,
        input_tokens=usage.input_tokens if usage else None,
        output_tokens=usage.output_tokens if usage else None,
        duration_ms=duration_ms,
    )
