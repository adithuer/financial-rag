import json
from pathlib import Path

import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from financial_rag import cli
from financial_rag.config import Settings

REPO_CONFIG = Path(__file__).resolve().parents[2] / "conf" / "config.yaml"

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the committed config.yaml, but not the developer's env and .env."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONFIG_FILE", str(REPO_CONFIG))
    for name in ("LOGGING_LEVEL", "API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("POSTGRES_USER", "test-user")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test-password")
    monkeypatch.setenv("POSTGRES_DB", "test-db")


def test_config_show_prints_merged_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOGGING_LEVEL", "debug")
    result = runner.invoke(cli.app, ["config", "show"])

    assert result.exit_code == 0
    shown = json.loads(result.stdout)
    assert shown["logging"] == {"level": "debug", "format": "json"}


# TODO(step 21): use the real api_key field once Settings has it.
class SettingsWithSecret(Settings):
    api_key: SecretStr


def test_config_show_masks_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "Settings", SettingsWithSecret)
    monkeypatch.setenv("API_KEY", "super-secret")
    result = runner.invoke(cli.app, ["config", "show"])

    assert result.exit_code == 0
    assert "super-secret" not in result.stdout
    assert json.loads(result.stdout)["api_key"] == "**********"


def test_config_show_masks_database_password() -> None:
    result = runner.invoke(cli.app, ["config", "show"])

    assert result.exit_code == 0
    assert "test-password" not in result.stdout
    assert json.loads(result.stdout)["postgres_password"] == "**********"


def test_invalid_config_stops_with_clear_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONFIG_FILE", "missing.yaml")
    result = runner.invoke(cli.app, ["config", "show"])

    assert result.exit_code == 1
    assert "Configuration error" in result.stderr
