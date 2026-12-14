"""POST /ask: a question, with the conversation before it, and its answer."""

from fastapi import APIRouter, Request
from pydantic import BaseModel

from financial_rag.api.answering import ChatMessage, answer_messages
from financial_rag.query.prompts import Source
from financial_rag.query.rag import RagAnswer

router = APIRouter()


class AskRequest(BaseModel):
    question: str
    history: list[ChatMessage] = []


class SourceOut(BaseModel):
    id: int
    company: str | None
    report_year: int | None
    page: int
    page_to: int
    document_id: int | None
    chunk_id: int | None


class AskResponse(BaseModel):
    # The request_log row.
    request_id: int
    kind: str
    # The reply as Open WebUI shows it, with its sources.
    text: str
    # The answer alone, its unit and formula.
    answer: str
    unit: str
    formula: str | None
    # The formula's value, unrounded; a string, so no digit is lost.
    value: str | None
    sources: list[SourceOut]
    candidates: list[str]
    problems: list[str]


@router.post("/ask")
async def ask(body: AskRequest, request: Request) -> AskResponse:
    state = request.app.state
    answered = await answer_messages(
        state.sessions,
        state.tei,
        state.reranker,
        state.model,
        state.settings,
        [*body.history, ChatMessage(role="user", content=body.question)],
    )
    return _response(answered.request_id, answered.text, answered.result.answer)


def _response(request_id: int, text: str, answer: RagAnswer) -> AskResponse:
    return AskResponse(
        request_id=request_id,
        kind=answer.kind,
        text=text,
        answer=answer.text,
        unit=answer.unit,
        formula=answer.formula,
        value=None if answer.value is None else str(answer.value),
        sources=[_source(source) for source in answer.sources],
        candidates=answer.candidates,
        problems=answer.problems,
    )


def _source(source: Source) -> SourceOut:
    return SourceOut(
        id=source.id,
        company=source.company,
        report_year=source.report_year,
        page=source.page,
        page_to=source.page_to,
        document_id=source.document_id,
        chunk_id=source.chunk_id,
    )
