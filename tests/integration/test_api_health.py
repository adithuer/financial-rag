"""GET /health against a real Postgres, with the LLM server faked."""

import httpx
import pytest
from fastapi.testclient import TestClient

from financial_rag.api.app import create_app
from financial_rag.config import Settings

pytestmark = pytest.mark.integration


def llm_server(status: int) -> httpx.AsyncClient:
    """A client whose LLM server answers every request with status."""
    transport = httpx.MockTransport(
        lambda request: httpx.Response(status, json={"data": []})
    )
    return httpx.AsyncClient(base_url="http://llm/v1", transport=transport)


@pytest.mark.parametrize(
    ("llm_status", "status", "llm"),
    [(200, 200, "ok"), (500, 503, "error: HTTPStatusError")],
)
def test_health_checks_database_and_llm(
    settings: Settings, llm_status: int, status: int, llm: str
) -> None:
    app = create_app(settings)
    with TestClient(app) as client:
        app.state.llm = llm_server(llm_status)
        response = client.get("/health")

    assert response.status_code == status
    assert response.json()["database"] == "ok"
    assert response.json()["llm"].startswith(llm)
