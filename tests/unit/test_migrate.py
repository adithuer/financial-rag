from pathlib import Path

import pytest
from alembic.script import ScriptDirectory
from procrastinate.schema import SchemaManager

from financial_rag.config import Settings
from financial_rag.db.migrate import alembic_config, include_name

REPO_ROOT = Path(__file__).resolve().parents[2]

# The newest Procrastinate SQL migration that our Alembic migrations include.
QUEUE_SCHEMA_INCLUDES = "03.11.00_01_pre_fetch_job_skip_null_lock.sql"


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


def test_autogenerate_ignores_only_the_queue_tables() -> None:
    assert not include_name("procrastinate_jobs", "table", {})
    assert include_name("documents", "table", {})
    assert include_name(None, "schema", {})  # the default schema


def test_no_procrastinate_migration_is_missing() -> None:
    """Fails after a Procrastinate upgrade that changes its schema.

    Fix: add an Alembic migration that runs the new files in order, then
    update QUEUE_SCHEMA_INCLUDES.
    """
    shipped = Path(SchemaManager.get_migrations_path()).glob("*.sql")
    assert sorted(f.name for f in shipped if f.name > QUEUE_SCHEMA_INCLUDES) == []
