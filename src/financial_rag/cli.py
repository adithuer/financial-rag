"""The financial-rag command line."""

import typer
from alembic import command
from pydantic import ValidationError

from financial_rag.config import Settings
from financial_rag.db.migrate import alembic_config
from financial_rag.logging_setup import setup_logging

app = typer.Typer(no_args_is_help=True)
config_app = typer.Typer(no_args_is_help=True, help="Inspect the configuration.")
app.add_typer(config_app, name="config")
db_app = typer.Typer(no_args_is_help=True, help="Database migrations (Alembic).")
app.add_typer(db_app, name="db")


@app.callback()
def main(ctx: typer.Context) -> None:
    """Financial document RAG."""
    try:
        settings = Settings()
    except (ValidationError, FileNotFoundError) as error:
        typer.echo(f"Configuration error: {error}", err=True)
        raise typer.Exit(code=1) from None
    setup_logging(settings.logging)
    ctx.obj = settings


@config_app.command("show")
def config_show(ctx: typer.Context) -> None:
    """Print the merged settings as JSON, with secrets masked."""
    settings: Settings = ctx.obj
    typer.echo(settings.model_dump_json(indent=2))


@db_app.command("upgrade")
def db_upgrade(ctx: typer.Context, revision: str = typer.Argument("head")) -> None:
    """Apply migrations up to REVISION (default: the newest)."""
    command.upgrade(alembic_config(ctx.obj), revision)


@db_app.command("downgrade")
def db_downgrade(ctx: typer.Context, revision: str) -> None:
    """Undo migrations down to REVISION, for example `base` for an empty database."""
    command.downgrade(alembic_config(ctx.obj), revision)


@db_app.command("revision")
def db_revision(
    ctx: typer.Context,
    message: str = typer.Option(..., "--message", "-m", help="Short description."),
    empty: bool = typer.Option(False, help="Empty file instead of autogenerate."),
) -> None:
    """Create a new migration, generated from the models unless --empty."""
    command.revision(alembic_config(ctx.obj), message=message, autogenerate=not empty)
