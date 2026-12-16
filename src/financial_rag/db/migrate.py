"""Alembic configuration, built from pyproject.toml alone (no alembic.ini)."""

from pathlib import Path

from alembic.config import Config
from alembic.migration import MigrationContext
from alembic.runtime.environment import NameFilterParentNames, NameFilterType
from alembic.script import ScriptDirectory

from financial_rag.config import Settings
from financial_rag.db.session import create_engine

# Relative to the working directory, like conf/config.yaml.
PYPROJECT_FILE = Path("pyproject.toml")

# The job queue's tables come from Procrastinate's own SQL, not from our models.
QUEUE_TABLE_PREFIX = "procrastinate_"


def include_name(
    name: str | None, type_: NameFilterType, parent_names: NameFilterParentNames
) -> bool:
    """Autogenerate filter: hide the queue tables, which our models don't describe.

    Without it, `db revision` would generate a migration that drops them.
    """
    return not (type_ == "table" and (name or "").startswith(QUEUE_TABLE_PREFIX))


def alembic_config(settings: Settings) -> Config:
    """Alembic config whose env.py connects with these settings."""
    if not PYPROJECT_FILE.is_file():
        raise FileNotFoundError(
            f"{PYPROJECT_FILE.resolve()} not found. Run from the project root."
        )
    config = Config(toml_file=PYPROJECT_FILE)
    config.attributes["settings"] = settings
    return config


async def at_head(settings: Settings) -> bool:
    """Whether the database is at the newest migration in migrations/."""
    heads = set(ScriptDirectory.from_config(alembic_config(settings)).get_heads())
    engine = create_engine(settings)
    try:
        async with engine.connect() as connection:
            current = await connection.run_sync(
                lambda sync: MigrationContext.configure(sync).get_current_heads()
            )
    finally:
        await engine.dispose()
    return set(current) == heads
