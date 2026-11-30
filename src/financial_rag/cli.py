"""The financial-rag command line."""

import asyncio
from dataclasses import asdict
from pathlib import Path
from typing import Annotated

import typer
from alembic import command
from pydantic import ValidationError

from financial_rag.config import Settings
from financial_rag.db.migrate import alembic_config
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.ingestion.importer import ImportResult, import_archive
from financial_rag.ingestion.queue import run_worker
from financial_rag.ingestion.reference import (
    LoadResult,
    load_reference,
    read_concepts,
)
from financial_rag.logging_setup import setup_logging

app = typer.Typer(no_args_is_help=True)
config_app = typer.Typer(no_args_is_help=True, help="Inspect the configuration.")
app.add_typer(config_app, name="config")
db_app = typer.Typer(no_args_is_help=True, help="Database migrations (Alembic).")
app.add_typer(db_app, name="db")
reference_app = typer.Typer(no_args_is_help=True, help="Reference data: concepts.")
app.add_typer(reference_app, name="reference")

# Relative to the working directory, like conf/config.yaml.
CONCEPTS_FILE = Path("reference_data/concepts.yaml")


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


async def _load_reference(settings: Settings, file: Path) -> LoadResult:
    entries = read_concepts(file)
    engine = create_engine(settings)
    try:
        # One transaction: committed on success, rolled back on any error.
        async with create_sessionmaker(engine).begin() as session:
            return await load_reference(session, entries)
    finally:
        await engine.dispose()


@reference_app.command("load")
def reference_load(
    ctx: typer.Context,
    file: Annotated[Path, typer.Option(help="Concept list to load.")] = CONCEPTS_FILE,
) -> None:
    """Load the concept list and seed its labels; safe to run again."""
    try:
        result = asyncio.run(_load_reference(ctx.obj, file))
    except (ValueError, FileNotFoundError) as error:
        # ValueError includes pydantic's ValidationError.
        typer.echo(f"Reference data error: {error}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(
        f"{result.concepts} concepts, {result.seed_labels} seed labels, "
        f"{result.skipped_labels} labels kept from review"
    )


async def _import_archive(settings: Settings) -> ImportResult:
    engine = create_engine(settings)
    try:
        # One transaction: committed on success, rolled back on any error.
        async with create_sessionmaker(engine).begin() as session:
            return await import_archive(session, settings.archive_root)
    finally:
        await engine.dispose()


@app.command("import")
def import_command(ctx: typer.Context) -> None:
    """Register the PDFs under archive_root, read only; safe to run again."""
    try:
        result = asyncio.run(_import_archive(ctx.obj))
    except OSError as error:
        # Missing folder, not a folder, or no permission to read it.
        typer.echo(f"Archive error: {error}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(", ".join(f"{n} {name}" for name, n in asdict(result).items()))


@app.command("worker")
def worker_command(ctx: typer.Context) -> None:
    """Process queued documents one at a time until stopped (Ctrl+C)."""
    # Imported here, because Docling takes seconds to import and only the
    # worker needs it.
    from financial_rag.ingestion.parsing.parser import Parser

    settings: Settings = ctx.obj
    parser = Parser(settings.docling_models, settings.parsed_root)
    # Before the first job: without its models, a worker would fail every
    # document it takes.
    parser.load_models()
    asyncio.run(run_worker(settings, parser))
