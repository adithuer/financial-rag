"""Alembic configuration, built from pyproject.toml alone (no alembic.ini)."""

from pathlib import Path

from alembic.config import Config

from financial_rag.config import Settings

# Relative to the working directory, like conf/config.yaml.
# TODO(step 25): the Dockerfile copies pyproject.toml and migrations/ next to conf/.
PYPROJECT_FILE = Path("pyproject.toml")


def alembic_config(settings: Settings) -> Config:
    """Alembic config whose env.py connects with these settings."""
    if not PYPROJECT_FILE.is_file():
        raise FileNotFoundError(
            f"{PYPROJECT_FILE.resolve()} not found. Run from the project root."
        )
    config = Config(toml_file=PYPROJECT_FILE)
    config.attributes["settings"] = settings
    return config
