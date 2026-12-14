"""/ask, /documents/{id} and the OpenAI routes through FastAPI's test client, against a real
Postgres, with FakeTei and scripted tool calls."""

import json
from collections.abc import Iterator
from dataclasses import dataclass

import pytest
from fake_llm import FakeToolModel, call
from fastapi.testclient import TestClient
from helpers import FakeTei, add_company, add_document, in_transaction
from langchain_core.messages import AIMessage
from pydantic import SecretStr
from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.api.app import create_app
from financial_rag.config import RetrievalSettings, Settings
from financial_rag.db.models import Chunk, Document, RequestLog
from financial_rag.query.prompts import LlmAnswer

pytestmark = pytest.mark.integration

KEY = "test-key"
AUTH = {"Authorization": f"Bearer {KEY}"}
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
STAFF = "Acme staff grew to 120 in 2019."


@dataclass(frozen=True)
class Report:
    settings: Settings
    acme: int
    document: int


@pytest.fixture
def report(migrated: Settings) -> Report:
    """Acme's 2019 annual report."""

    async def add(session: AsyncSession) -> Report:
        acme = await add_company(session, "Acme Corp")
        [chunk, _] = await add_document(session, acme, [SALES, STAFF])
        document = await session.scalar(
            select(Chunk.document_id).where(Chunk.id == chunk)
        )
        assert document is not None
        await session.execute(
            update(Document)
            .where(Document.id == document)
            .values(title="Annual Report 2019", report_year=2019, doc_type="annual")
        )
        settings = migrated.model_copy(
            update={"retrieval": RETRIEVAL, "api_key": SecretStr(KEY)}
        )
        return Report(settings, acme, document)

    return in_transaction(migrated, add)


@pytest.fixture
def client(report: Report) -> Iterator[TestClient]:
    app = create_app(report.settings)
    with TestClient(app) as client:
        tei = FakeTei().client()
        app.state.tei = tei
        app.state.reranker = tei
        yield client


def script(client: TestClient, *replies: AIMessage) -> None:
    """The LLM's replies to the next requests."""
    client.app.state.model = FakeToolModel(replies=list(replies))  # type: ignore[attr-defined]


def answer(text: str, number: str) -> AIMessage:
    fields = LlmAnswer(
        found=True,
        answer=text,
        number=number,
        sources=[1],
        unit="USD millions",
        formula=None,
    ).model_dump()
    return call("LlmAnswer", "answer", **fields)


def logged(report: Report, request_id: int) -> RequestLog:
    async def read(session: AsyncSession) -> RequestLog:
        return await session.get_one(RequestLog, request_id)

    return in_transaction(report.settings, read)


def test_ask_answers_and_logs(client: TestClient, report: Report) -> None:
    script(
        client,
        call("search", "s1", query="sales"),
        answer("Acme's sales were 5,829 in 2019.", "5,829"),
    )
    response = client.post(
        "/ask", json={"question": "What were Acme Corp's sales in 2019?"}, headers=AUTH
    )

    assert response.status_code == 200
    body = response.json()
    assert body["kind"] == "answer"
    assert body["answer"] == "Acme's sales were 5,829 in 2019."
    assert body["text"].endswith("[1] Acme Corp, 2019, page 1: 5,829")
    assert body["unit"] == "USD millions"
    assert body["sources"][0]["document_id"] == report.document
    assert logged(report, body["request_id"]).answer == body["text"]


def test_ask_uses_the_history_for_a_follow_up(
    client: TestClient, report: Report
) -> None:
    script(
        client,
        call("search", "s1", query="staff"),
        answer("Staff grew to 120.", "120"),
    )
    response = client.post(
        "/ask",
        json={
            "question": "And its staff?",
            "history": [
                {"role": "user", "content": "What were Acme Corp's sales in 2019?"},
                {"role": "assistant", "content": "Acme's sales were 5,829."},
            ],
        },
        headers=AUTH,
    )

    assert response.json()["kind"] == "answer"
    row = logged(report, response.json()["request_id"])
    assert row.companies == [{"id": report.acme, "name": "Acme Corp"}]


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer wrong-key"}])
def test_routes_need_the_api_key(
    client: TestClient, report: Report, headers: dict[str, str]
) -> None:
    ask = client.post("/ask", json={"question": "Sales?"}, headers=headers)
    document = client.get(f"/documents/{report.document}", headers=headers)

    for response in (ask, document):
        assert response.status_code == 401
        assert response.headers["WWW-Authenticate"] == "Bearer"


def test_health_needs_no_key(client: TestClient) -> None:
    assert client.get("/health").json()["database"] == "ok"


def test_a_documents_details(client: TestClient, report: Report) -> None:
    response = client.get(f"/documents/{report.document}", headers=AUTH)

    assert response.status_code == 200
    assert response.json() == {
        "id": report.document,
        "title": "Annual Report 2019",
        "company": {"id": report.acme, "name": "Acme Corp"},
        "report_year": 2019,
        "doc_type": "annual",
        "report_date": None,
        "language": None,
        "status": "processed",
    }


def test_an_unknown_document_is_404(client: TestClient, report: Report) -> None:
    response = client.get(f"/documents/{report.document + 1}", headers=AUTH)

    assert response.status_code == 404


QUESTION = "What were Acme Corp's sales in 2019?"
SALES_REPLY = (
    call("search", "s1", query="sales"),
    answer("Acme's sales were 5,829 in 2019.", "5,829"),
)


def test_models_lists_only_financial_rag(client: TestClient) -> None:
    response = client.get("/v1/models", headers=AUTH)

    assert [model["id"] for model in response.json()["data"]] == ["financial-rag"]
    assert client.get("/v1/models").status_code == 401


def test_a_completion_is_the_answer_with_its_sources(
    client: TestClient, report: Report
) -> None:
    script(client, *SALES_REPLY)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "financial-rag",
            "messages": [{"role": "user", "content": QUESTION}],
            "temperature": 0.7,
        },
        headers=AUTH,
    )

    assert response.status_code == 200
    body = response.json()
    [choice] = body["choices"]
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"].startswith("Acme's sales were 5,829 in 2019.")
    assert choice["message"]["content"].endswith("[1] Acme Corp, 2019, page 1: 5,829")
    assert choice["finish_reason"] == "stop"
    request_id = int(body["id"].removeprefix("chatcmpl-"))
    assert logged(report, request_id).question == QUESTION


def test_a_streamed_completion_is_one_event_then_done(client: TestClient) -> None:
    script(client, *SALES_REPLY)
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "financial-rag",
            "messages": [{"role": "user", "content": QUESTION}],
            "stream": True,
        },
        headers=AUTH,
    )

    assert response.headers["content-type"].startswith("text/event-stream")
    events = [line for line in response.text.splitlines() if line]
    assert len(events) == 2
    chunk = json.loads(events[0].removeprefix("data: "))
    [choice] = chunk["choices"]
    assert choice["delta"]["content"].startswith("Acme's sales were 5,829")
    assert choice["finish_reason"] == "stop"
    assert events[1] == "data: [DONE]"


def test_content_as_parts_and_earlier_messages_as_history(
    client: TestClient, report: Report
) -> None:
    script(
        client,
        call("search", "s1", query="staff"),
        answer("Staff grew to 120.", "120"),
    )
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "financial-rag",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": QUESTION},
                {"role": "assistant", "content": "Acme's sales were 5,829."},
                {
                    "role": "user",
                    "content": [{"type": "text", "text": "And its staff?"}],
                },
            ],
        },
        headers=AUTH,
    )

    request_id = int(response.json()["id"].removeprefix("chatcmpl-"))
    row = logged(report, request_id)
    assert row.question == "And its staff?"
    assert row.companies == [{"id": report.acme, "name": "Acme Corp"}]


def test_another_model_is_404(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={"model": "gpt-4", "messages": [{"role": "user", "content": "Hi"}]},
        headers=AUTH,
    )

    assert response.status_code == 404


def test_a_conversation_must_end_with_the_users_message(client: TestClient) -> None:
    response = client.post(
        "/v1/chat/completions",
        json={
            "model": "financial-rag",
            "messages": [
                {"role": "user", "content": "Sales?"},
                {"role": "assistant", "content": "Which year?"},
            ],
        },
        headers=AUTH,
    )

    assert response.status_code == 422
