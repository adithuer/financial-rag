from pathlib import Path

import pytest
from alembic.script import ScriptDirectory

from financial_rag.config import Settings
from financial_rag.db.migrate import alembic_config

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_config_comes_from_pyproject(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO_ROOT)
    settings = Settings.model_construct()

    config = alembic_config(settings)

    assert config.config_file_name is None  # no alembic.ini involved
    script = ScriptDirectory.from_config(config)
    assert Path(script.dir) == REPO_ROOT / "migrations"
    assert config.attributes["settings"] is settings


def test_missing_pyproject_stops_with_clear_message(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(FileNotFoundError, match="project root"):
        alembic_config(Settings.model_construct())
