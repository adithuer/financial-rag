"""The financial-rag command line."""

import typer
from pydantic import ValidationError

from financial_rag.config import Settings
from financial_rag.logging_setup import setup_logging

app = typer.Typer(no_args_is_help=True)
config_app = typer.Typer(no_args_is_help=True, help="Inspect the configuration.")
app.add_typer(config_app, name="config")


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
