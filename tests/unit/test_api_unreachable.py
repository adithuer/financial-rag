"""GET /health when neither the database nor the LLM server answers."""

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from financial_rag.api.app import create_app
from financial_rag.config import DatabaseSettings, Settings

REPO_CONFIG = Path(__file__).resolve().parents[2] / "conf" / "config.yaml"


def test_health_is_503_with_each_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONFIG_FILE", str(REPO_CONFIG))
    for name in ("POSTGRES_USER", "POSTGRES_PASSWORD", "POSTGRES_DB"):
        monkeypatch.setenv(name, "test")
    settings = Settings()
    # Port 1: nothing listens there, so both connections are refused at once.
    settings = settings.model_copy(
        update={
            "database": DatabaseSettings(host="127.0.0.1", port=1),
            "llm": settings.llm.model_copy(update={"url": "http://127.0.0.1:1/v1"}),
        }
    )
    with TestClient(create_app(settings)) as client:
        response = client.get("/health")

    assert response.status_code == 503
    parts = response.json()
    assert parts["database"].startswith("error: ")
    assert parts["llm"].startswith("error: ")
