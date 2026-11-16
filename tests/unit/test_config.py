from pathlib import Path

import pytest
from pydantic import ValidationError

from financial_rag.config import Settings

REPO_CONFIG = Path(__file__).resolve().parents[2] / "conf" / "config.yaml"

VALID_YAML = "logging:\n  level: info\n  format: json\n"


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run each test in an empty folder, untouched by the developer's env and .env."""
    monkeypatch.chdir(tmp_path)
    for name in ("CONFIG_FILE", "LOGGING__LEVEL", "LOGGING__FORMAT"):
        monkeypatch.delenv(name, raising=False)
    return tmp_path


def write_config(folder: Path, content: str) -> None:
    (folder / "conf").mkdir()
    (folder / "conf" / "config.yaml").write_text(content)


def test_repository_config_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONFIG_FILE", str(REPO_CONFIG))
    settings = Settings()
    assert settings.logging.level == "info"
    assert settings.logging.format == "json"


def test_environment_variable_overrides_yaml(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(isolated, VALID_YAML)
    monkeypatch.setenv("LOGGING__LEVEL", "debug")
    assert Settings().logging.level == "debug"


def test_dotenv_overrides_yaml(isolated: Path) -> None:
    write_config(isolated, VALID_YAML)
    (isolated / ".env").write_text("LOGGING__FORMAT=text\n")
    assert Settings().logging.format == "text"


def test_missing_value_stops_at_startup(isolated: Path) -> None:
    write_config(isolated, "logging:\n  level: info\n")
    with pytest.raises(ValidationError, match="format"):
        Settings()


def test_wrong_value_stops_at_startup(isolated: Path) -> None:
    write_config(isolated, "logging:\n  level: loud\n  format: json\n")
    with pytest.raises(ValidationError, match="level"):
        Settings()


def test_missing_config_file_stops_at_startup() -> None:
    with pytest.raises(FileNotFoundError, match="CONFIG_FILE"):
        Settings()
