from pathlib import Path

import pytest
from pydantic import ValidationError

from financial_rag.config import LoggingSettings, Settings

REPO_CONFIG = Path(__file__).resolve().parents[2] / "conf" / "config.yaml"

VALID_YAML = (
    "logging:\n  level: info\n  format: json\n"
    "database:\n  host: localhost\n  port: 5432\n"
    "llm:\n  model: qwen3:4b\n"
    "archive_root: .data/archive/\n"
    "docling_models: .data/models/docling/\n"
    "parsed_root: .data/parsed/\n"
)


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run each test in an empty folder, untouched by the developer's env and .env."""
    monkeypatch.chdir(tmp_path)
    for name in ("CONFIG_FILE", "LOGGING_LEVEL", "LOGGING_FORMAT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("POSTGRES_USER", "test-user")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test-password")
    monkeypatch.setenv("POSTGRES_DB", "test-db")
    return tmp_path


def write_config(folder: Path, content: str) -> None:
    (folder / "conf").mkdir()
    (folder / "conf" / "config.yaml").write_text(content)


def test_repository_config_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONFIG_FILE", str(REPO_CONFIG))
    settings = Settings()
    assert settings.logging.level == "info"
    assert settings.logging.format == "json"
    assert settings.database.host == "localhost"
    assert settings.database.port == 5432
    assert settings.llm.model == "qwen3:4b"
    assert settings.archive_root == Path(".data/archive")
    assert settings.docling_models == Path(".data/models/docling")
    assert settings.parsed_root == Path(".data/parsed")


def test_environment_variable_overrides_yaml(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(isolated, VALID_YAML)
    monkeypatch.setenv("LOGGING_LEVEL", "debug")
    settings = Settings()
    assert settings.logging.level == "debug"
    assert settings.logging.format == "json"


def test_other_environment_variables_do_not_override_yaml(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(isolated, VALID_YAML)
    monkeypatch.setenv("LOGGING_FORMAT", "text")
    monkeypatch.setenv("LOGGING", '{"level": "debug", "format": "text"}')
    assert Settings().logging == LoggingSettings(level="info", format="json")


def test_dotenv_does_not_override_yaml(isolated: Path) -> None:
    write_config(isolated, VALID_YAML)
    (isolated / ".env").write_text(
        'LOGGING_LEVEL=debug\nLOGGING={"level": "debug", "format": "text"}\n'
    )
    assert Settings().logging == LoggingSettings(level="info", format="json")


def test_invalid_logging_level_override_stops_at_startup(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(isolated, VALID_YAML)
    monkeypatch.setenv("LOGGING_LEVEL", "loud")
    with pytest.raises(ValidationError, match="level"):
        Settings()


def test_unknown_dotenv_variable_is_ignored(isolated: Path) -> None:
    write_config(isolated, VALID_YAML)
    (isolated / ".env").write_text("WEBUI_SECRET_KEY=not-for-the-app\n")
    assert Settings().logging.level == "info"


def test_missing_value_stops_at_startup(isolated: Path) -> None:
    write_config(isolated, "logging:\n  level: info\n")
    with pytest.raises(ValidationError, match="format"):
        Settings()


def test_wrong_value_stops_at_startup(isolated: Path) -> None:
    write_config(isolated, "logging:\n  level: loud\n  format: json\n")
    with pytest.raises(ValidationError, match="level"):
        Settings()


def test_missing_database_password_stops_at_startup(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(isolated, VALID_YAML)
    monkeypatch.delenv("POSTGRES_PASSWORD")
    with pytest.raises(ValidationError, match="postgres_password"):
        Settings()


def test_missing_config_file_stops_at_startup() -> None:
    with pytest.raises(FileNotFoundError, match="CONFIG_FILE"):
        Settings()
