"""OpenAI-compatible routes for Open WebUI: one model, financial-rag, whose
answers come from answer_messages like those of /ask.

The guard needs the whole answer before any of it is shown, so a streamed
reply is the whole answer in one server-sent event, then [DONE].
"""

import json
import time
from collections.abc import AsyncIterator
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from financial_rag.api.answering import ChatMessage, answer_messages

router = APIRouter(prefix="/v1")

MODEL = "financial-rag"


class TextPart(BaseModel):
    type: str
    text: str | None = None


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    # A string, or OpenAI's list of parts, whose text parts count.
    content: str | list[TextPart]

    def text(self) -> str:
        if isinstance(self.content, str):
            return self.content
        return "\n".join(
            part.text for part in self.content if part.type == "text" and part.text
        )


class CompletionRequest(BaseModel):
    # Other fields, such as temperature, are ignored: the settings decide.
    model: str
    messages: list[Message]
    stream: bool = False


@router.get("/models")
async def models() -> dict[str, object]:
    return {
        "object": "list",
        "data": [{"id": MODEL, "object": "model", "created": 0, "owned_by": MODEL}],
    }


@router.post("/chat/completions", response_model=None)
async def chat_completions(
    body: CompletionRequest, request: Request
) -> dict[str, object] | StreamingResponse:
    if body.model != MODEL:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No model {body.model}")
    state = request.app.state
    messages = [ChatMessage(role=m.role, content=m.text()) for m in body.messages]
    try:
        answered = await answer_messages(
            state.sessions,
            state.tei,
            state.reranker,
            state.model,
            state.settings,
            messages,
        )
    except ValueError as error:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(error)) from None
    id = f"chatcmpl-{answered.request_id}"
    created = int(time.time())
    if not body.stream:
        return {
            "id": id,
            "object": "chat.completion",
            "created": created,
            "model": MODEL,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": answered.text},
                    "finish_reason": "stop",
                }
            ],
        }
    chunk = {
        "id": id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": MODEL,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": answered.text},
                "finish_reason": "stop",
            }
        ],
    }

    async def events() -> AsyncIterator[str]:
        yield f"data: {json.dumps(chunk)}\n\n"
        yield "data: [DONE]\n\n"

    return StreamingResponse(events(), media_type="text/event-stream")
