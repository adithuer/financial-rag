from pydantic import SecretStr
from sqlalchemy import make_url

from financial_rag.config import (
    DatabaseSettings,
    LlmSettings,
    LoggingSettings,
    Settings,
)
from financial_rag.db.session import create_engine, database_url


def make_settings(password: str) -> Settings:
    return Settings.model_construct(
        logging=LoggingSettings(level="info", format="json"),
        database=DatabaseSettings(host="db.internal", port=6543),
        llm=LlmSettings(
            url="http://localhost:11434/v1",
            model="qwen3:4b",
            temperature=0,
            context_tokens=8192,
            answer_tokens=512,
            timeout_seconds=600,
        ),
        postgres_user="app",
        postgres_password=SecretStr(password),
        postgres_db="facts",
    )


def test_url_uses_settings_and_psycopg_driver() -> None:
    url = database_url(make_settings("secret"))

    assert url.drivername == "postgresql+psycopg"
    assert (url.host, url.port, url.username, url.database) == (
        "db.internal",
        6543,
        "app",
        "facts",
    )


def test_password_with_special_characters_survives() -> None:
    url = database_url(make_settings("p@ss:w/rd"))

    # Written out as a string and parsed back, the password is unchanged.
    reparsed = make_url(url.render_as_string(hide_password=False))
    assert reparsed.password == "p@ss:w/rd"
    assert reparsed.host == "db.internal"


def test_engine_hides_password() -> None:
    engine = create_engine(make_settings("secret"))

    assert "secret" not in repr(engine.url)
    assert engine.url.password == "secret"
