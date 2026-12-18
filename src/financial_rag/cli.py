"""The financial-rag command line."""

import asyncio
import os
import platform
import subprocess
import time
from collections.abc import Callable, Sequence
from dataclasses import asdict
from datetime import UTC, datetime
from functools import partial
from pathlib import Path
from typing import Annotated, Any, Literal

import httpx
import typer
import uvicorn
import yaml
from alembic import command
from pydantic import BaseModel, ValidationError
from sqlalchemy import select
from sqlalchemy.exc import OperationalError, SQLAlchemyError

from financial_rag.api.app import create_app
from financial_rag.config import (
    RetrievalSettings,
    Settings,
    config_files,
    load_settings,
)
from financial_rag.db.migrate import alembic_config, at_head
from financial_rag.db.models import Document
from financial_rag.db.session import (
    create_database,
    create_engine,
    create_sessionmaker,
)
from financial_rag.evaluation.agent_report import DATASETS as AGENT_DATASETS
from financial_rag.evaluation.agent_report import agent_report
from financial_rag.evaluation.all_companies import (
    RUNS as ALL_COMPANIES_RUNS,
)
from financial_rag.evaluation.all_companies import (
    AllCompaniesResult,
    AllCompaniesRunInfo,
    Expected,
    Scope,
    company_ids,
    expected_answers,
    load_sec_checks,
    read_sec_values,
    run_agent,
    run_check_each_company,
    run_query_metrics,
    split_companies,
)
from financial_rag.evaluation.all_companies_report import (
    all_companies_report,
    read_all_companies_runs,
)
from financial_rag.evaluation.answers import (
    AGENT_RUNS,
    ANSWER_DATASETS,
    ANSWER_RUNS,
    FINANCEBENCH_RUNS,
    SEARCH_WAYS,
    AnswerResult,
    AnswerRun,
    AnswerRunInfo,
    append_result,
    evaluate_answers,
    expected_number,
    model_folder,
    start_files,
    write_info,
)
from financial_rag.evaluation.answers_report import (
    LoadedAnswerRun,
    answers_report,
    load_expected_checks,
    read_answer_runs,
)
from financial_rag.evaluation.benchmark_report import benchmark_report, summary
from financial_rag.evaluation.benchmarks import (
    FINANCEBENCH_CIKS,
    FINANCEBENCH_SPLITS,
    METADATA_DATASETS,
    PAGE_BREAKS,
    FinancebenchSplits,
    Question,
    benchmark_counts,
    benchmark_metadata,
    download,
    finqa_mismatches,
    load_financebench_questions,
    load_finqa_pages,
    load_page_breaks,
    load_parsebench2_pages,
    load_t2_contexts,
    load_t2_questions,
    read_hashes,
)
from financial_rag.evaluation.companies import (
    CompanyResult,
    companies_report,
    evaluate_companies,
)
from financial_rag.evaluation.companies import summary as companies_summary
from financial_rag.evaluation.jobs import (
    closed_book_bodies,
    export_job,
    import_results,
    run_job,
)
from financial_rag.evaluation.judge import (
    JUDGE_SETTINGS,
    JUDGED_RUNS,
    draw_labels,
    judge_bodies,
    label_header,
    load_labels,
    write_labels,
)
from financial_rag.evaluation.judge_report import (
    check_labels,
    judge_report,
    read_judge_jobs,
)
from financial_rag.evaluation.retrieval import (
    DATASETS,
    RUNS,
    QuestionResult,
    Run,
    RunInfo,
    check_index,
    document_statuses,
    evaluate_run,
    read_runs,
    recall,
    retrieval_report,
    variant_file,
)
from financial_rag.evaluation.sec import SEC_FOLDER, read_ciks
from financial_rag.evaluation.sec import download as download_sec
from financial_rag.ingestion.importer import ImportResult, import_archive
from financial_rag.ingestion.metadata import (
    CompaniesResult,
    CompanyAliases,
    DocumentMetadata,
    count_without_company,
    load_companies,
    read_companies,
    read_metadata,
    write_metadata,
)
from financial_rag.ingestion.metrics import METRICS, load_metrics
from financial_rag.ingestion.metrics import LoadResult as MetricsResult
from financial_rag.ingestion.queue import run_worker
from financial_rag.ingestion.reference import (
    LoadResult,
    load_reference,
    read_concepts,
)
from financial_rag.ingestion.reprocess import ReprocessResult, queue_older
from financial_rag.ingestion.tasks import PARSER_VERSION
from financial_rag.logging_setup import setup_logging
from financial_rag.query.llm import chat_model

app = typer.Typer(no_args_is_help=True)
config_app = typer.Typer(no_args_is_help=True, help="Inspect the configuration.")
app.add_typer(config_app, name="config")
db_app = typer.Typer(no_args_is_help=True, help="Database migrations (Alembic).")
app.add_typer(db_app, name="db")
reference_app = typer.Typer(no_args_is_help=True, help="Reference data: concepts.")
app.add_typer(reference_app, name="reference")
companies_app = typer.Typer(no_args_is_help=True, help="Companies and their aliases.")
app.add_typer(companies_app, name="companies")
benchmarks_app = typer.Typer(
    no_args_is_help=True, help="Public benchmark data for evaluation."
)
app.add_typer(benchmarks_app, name="benchmarks")
jobs_app = typer.Typer(
    no_args_is_help=True, help="Job files for runs elsewhere, such as a GPU cluster."
)
app.add_typer(jobs_app, name="jobs")
eval_app = typer.Typer(
    no_args_is_help=True, help="Evaluate the pipeline's stages on the benchmarks."
)
app.add_typer(eval_app, name="eval")
metrics_app = typer.Typer(
    no_args_is_help=True, help="Company metrics read from the annual reports."
)
app.add_typer(metrics_app, name="metrics")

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


@db_app.command("create")
def db_create(ctx: typer.Context) -> None:
    """Create the database postgres_db names, if it doesn't exist yet."""
    settings: Settings = ctx.obj
    if asyncio.run(create_database(settings)):
        typer.echo(f"Created database {settings.postgres_db}")
    else:
        typer.echo(f"Database {settings.postgres_db} already exists")


@db_app.command("upgrade")
def db_upgrade(ctx: typer.Context, revision: str = typer.Argument("head")) -> None:
    """Apply migrations up to REVISION (default: the newest)."""
    command.upgrade(alembic_config(ctx.obj), revision)


@db_app.command("downgrade")
def db_downgrade(ctx: typer.Context, revision: str) -> None:
    """Undo migrations down to REVISION, for example `base` for an empty database."""
    command.downgrade(alembic_config(ctx.obj), revision)


# Seconds between two checks of `db wait`.
DB_WAIT_SECONDS = 2


@db_app.command("wait")
def db_wait(ctx: typer.Context) -> None:
    """Wait until the database is at the newest migration, such as after the
    migrate Job in Kubernetes."""
    settings: Settings = ctx.obj
    waiting = False
    while True:
        try:
            if asyncio.run(at_head(settings)):
                return
        except (SQLAlchemyError, OSError):
            # Not reachable yet, for example while Postgres starts.
            pass
        if not waiting:
            typer.echo("Waiting for the database to reach the newest migration")
            waiting = True
        time.sleep(DB_WAIT_SECONDS)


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


async def _import_archive(
    settings: Settings, metadata: dict[str, DocumentMetadata] | None
) -> tuple[ImportResult, int]:
    """The import's counts, and how many documents then have no company."""
    engine = create_engine(settings)
    try:
        # One transaction: committed on success, rolled back on any error.
        async with create_sessionmaker(engine).begin() as session:
            result = await import_archive(session, settings.archive_root, metadata)
            return result, await count_without_company(session)
    finally:
        await engine.dispose()


@app.command("import")
def import_command(
    ctx: typer.Context,
    metadata_file: Annotated[
        Path | None,
        typer.Option(
            "--metadata", help="CSV with each PDF's company, title and report year."
        ),
    ] = None,
) -> None:
    """Register the PDFs under archive_root, read only; safe to run again."""
    try:
        # Read and checked in full before the database is touched.
        metadata = read_metadata(metadata_file) if metadata_file else None
    except (OSError, ValueError) as error:
        typer.echo(f"Metadata error: {error}", err=True)
        raise typer.Exit(code=1) from None
    try:
        result, without_company = asyncio.run(_import_archive(ctx.obj, metadata))
    except OSError as error:
        # Missing folder, not a folder, or no permission to read it.
        typer.echo(f"Archive error: {error}", err=True)
        raise typer.Exit(code=1) from None
    except ValueError as error:
        # Rows that disagree for files with the same content.
        typer.echo(f"Metadata error: {error}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(
        ", ".join(f"{n} {name.replace('_', ' ')}" for name, n in asdict(result).items())
    )
    typer.echo(f"Documents without a company: {without_company}")


async def _load_companies(
    settings: Settings, entries: dict[str, CompanyAliases]
) -> CompaniesResult:
    engine = create_engine(settings)
    try:
        # One transaction: committed on success, rolled back on any error.
        async with create_sessionmaker(engine).begin() as session:
            return await load_companies(session, entries)
    finally:
        await engine.dispose()


@companies_app.command("load")
def companies_load(
    ctx: typer.Context,
    file: Annotated[Path, typer.Argument(help="CSV with each company's aliases.")],
) -> None:
    """Set the aliases of the companies the file lists, creating missing ones; safe
    to run again."""
    try:
        # Read and checked in full before the database is touched.
        entries = read_companies(file)
    except (OSError, ValueError) as error:
        typer.echo(f"Companies error: {error}", err=True)
        raise typer.Exit(code=1) from None
    result = asyncio.run(_load_companies(ctx.obj, entries))
    typer.echo(
        f"{result.companies} companies ({result.created} created), "
        f"{result.aliases_added} aliases added, {result.aliases_removed} removed"
    )


@benchmarks_app.command("download")
def benchmarks_download(ctx: typer.Context) -> None:
    """Download the pinned benchmark files into benchmarks_root; safe to run again."""
    settings: Settings = ctx.obj
    # The timeout applies to each step (connect, each read), not to a whole file.
    with httpx.Client(timeout=60) as client:
        download(settings.benchmarks_root, client)


@benchmarks_app.command("sec-download")
def benchmarks_sec_download(ctx: typer.Context) -> None:
    """Download the SEC's company facts of FinanceBench's companies into
    benchmarks_root/sec, the expected values of step 23; safe to run again."""
    settings: Settings = ctx.obj
    if settings.sec_user_agent is None:
        typer.echo('SEC error: set SEC_USER_AGENT="<name> <email>" in .env.', err=True)
        raise typer.Exit(code=1)
    try:
        companies = read_ciks(FINANCEBENCH_CIKS)
        headers = {"User-Agent": settings.sec_user_agent}
        with httpx.Client(timeout=60, headers=headers) as client:
            result = download_sec(
                companies, settings.benchmarks_root / SEC_FOLDER, client
            )
    except (OSError, ValueError, httpx.HTTPError) as error:
        # ValueError includes pydantic's ValidationError.
        typer.echo(f"SEC error: {error}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"{result.downloaded} downloaded, {result.present} already there")


@benchmarks_app.command("report")
def benchmarks_report(ctx: typer.Context) -> None:
    """Write a report on the downloaded benchmark data to eval_root/benchmarks.md."""
    settings: Settings = ctx.obj
    root = settings.benchmarks_root
    try:
        questions = {
            "finqa": load_t2_questions(root, "finqa"),
            "tatdqa": load_t2_questions(root, "tatdqa"),
            "financebench": load_financebench_questions(root, FINANCEBENCH_SPLITS),
        }
        hashes = {name: read_hashes(root, name) for name in questions}
        report = benchmark_report(
            questions, hashes, finqa_mismatches(root), load_parsebench2_pages(root)
        )
    except (OSError, ValueError) as error:
        # A file missing before the download, or a PDF missing after it.
        typer.echo(f"Benchmark data error: {error}", err=True)
        raise typer.Exit(code=1) from None
    file = settings.eval_root / "benchmarks.md"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(report, encoding="utf-8")
    for name, dataset_questions in questions.items():
        typer.echo(summary(name, dataset_questions))
    typer.echo(f"Report: {file}")


@benchmarks_app.command("metadata")
def benchmarks_metadata(ctx: typer.Context) -> None:
    """Write each dataset's documents CSV for `import --metadata`, as
    <dataset>.metadata.csv in benchmarks_root."""
    settings: Settings = ctx.obj
    root = settings.benchmarks_root
    for name in METADATA_DATASETS:
        try:
            rows = benchmark_metadata(root, name)
        except (OSError, ValueError) as error:
            # A file missing before the download, or rows that disagree.
            typer.echo(f"Benchmark data error: {error}", err=True)
            raise typer.Exit(code=1) from None
        file = root / f"{name}.metadata.csv"
        write_metadata(file, rows)
        companies = len({row.company for row in rows.values()})
        typer.echo(f"{file}: {len(rows):,} PDFs, {companies:,} companies")


async def _document_hashes(settings: Settings) -> set[str]:
    engine = create_engine(settings)
    try:
        async with create_sessionmaker(engine)() as session:
            return set(await session.scalars(select(Document.sha256)))
    finally:
        await engine.dispose()


@benchmarks_app.command("count")
def benchmarks_count(ctx: typer.Context) -> None:
    """Count the configured database's documents in each benchmark, by SHA-256."""
    settings: Settings = ctx.obj
    hashes = asyncio.run(_document_hashes(settings))
    try:
        per_list, outside = benchmark_counts(settings.benchmarks_root, hashes)
    except OSError as error:
        typer.echo(f"Benchmark data error: {error}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"Database {settings.postgres_db}: {len(hashes):,} documents")
    for name, count in per_list.items():
        typer.echo(f"{name}: {count:,}")
    typer.echo(f"in no benchmark: {outside:,}")


@jobs_app.command("export-sample")
def jobs_export_sample(
    ctx: typer.Context,
    limit: Annotated[int, typer.Option(help="Number of FinQA dev questions.")] = 3,
    name: Annotated[str, typer.Option(help="Folder below eval_root/jobs.")] = "sample",
) -> None:
    """Export FinQA dev questions without documents as a chat job."""
    settings: Settings = ctx.obj
    try:
        questions = load_t2_questions(settings.benchmarks_root, "finqa")
        dev = [q for q in questions if q.split == "dev"][:limit]
        folder = settings.eval_root / "jobs" / name
        export_job(
            folder,
            "/v1/chat/completions",
            settings.llm.model,
            {"temperature": 0, "max_tokens": 256},
            closed_book_bodies(dev),
        )
    except (OSError, ValueError) as error:
        typer.echo(f"Job error: {error}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"Exported {len(dev)} requests to {folder}")


@jobs_app.command("run")
def jobs_run(
    folder: Annotated[Path, typer.Argument(help="The job's folder.")],
    base_url: Annotated[
        str, typer.Option(help="OpenAI-compatible server, without /v1.")
    ],
    model_revision: Annotated[
        str, typer.Option(help="Ollama digest or Hugging Face commit of the model.")
    ],
    precision: Annotated[str, typer.Option(help="Such as bf16 or Q4_K_M.")],
    gpu: Annotated[str, typer.Option(help='GPU the model runs on, or "none".')],
) -> None:
    """Send a job's requests to a server and write results.jsonl and run.json."""
    # Answers on a CPU can take minutes each.
    with httpx.Client(timeout=600) as client:
        run_job(folder, client, base_url, model_revision, precision, gpu)
    typer.echo(f"Wrote {folder / 'results.jsonl'} and {folder / 'run.json'}")


@jobs_app.command("import")
def jobs_import(
    folder: Annotated[Path, typer.Argument(help="The job's folder.")],
) -> None:
    """Check a job's results against its export and summarize them."""
    try:
        run, results = import_results(folder)
    except (OSError, ValueError) as error:
        # ValueError includes pydantic's ValidationError for a faulty run.json.
        typer.echo(f"Job error: {error}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(
        f"{len(results)} results from {run.model} (revision {run.model_revision}, "
        f"{run.precision}, GPU {run.gpu})"
    )
    custom_id, body = next(iter(results.items()))
    answer = body["choices"][0]["message"]["content"] if "choices" in body else body
    typer.echo(f"{custom_id}: {answer!r}")


async def _reprocess(settings: Settings, before: int) -> ReprocessResult:
    engine = create_engine(settings)
    try:
        # One transaction: the documents and their jobs are committed together.
        async with create_sessionmaker(engine).begin() as session:
            return await queue_older(session, before)
    finally:
        await engine.dispose()


@app.command("reprocess")
def reprocess_command(
    ctx: typer.Context,
    before: Annotated[
        int,
        typer.Option(
            min=1,
            help="Queue documents whose parser_version is below this, or empty. "
            f"This code writes version {PARSER_VERSION}.",
        ),
    ],
) -> None:
    """Queue processed and failed documents of an older version again, clearing
    their error; a worker then replaces their chunks."""
    result = asyncio.run(_reprocess(ctx.obj, before))
    typer.echo(
        f"Queued {result.processed} processed and {result.failed} failed documents"
    )


def _check_embeddings(settings: Settings) -> None:
    """Raise httpx.HTTPError unless the embeddings service reports itself healthy."""
    with httpx.Client(base_url=settings.embeddings.url, timeout=10) as client:
        client.get("/health").raise_for_status()


async def _load_metrics(settings: Settings) -> MetricsResult:
    engine = create_engine(settings)
    try:
        async with (
            httpx.AsyncClient(
                base_url=settings.embeddings.url,
                timeout=settings.embeddings.timeout_seconds,
            ) as tei,
            httpx.AsyncClient(
                base_url=settings.reranker.url,
                timeout=settings.reranker.timeout_seconds,
            ) as reranker,
        ):
            return await load_metrics(
                create_sessionmaker(engine),
                tei,
                reranker,
                chat_model(settings.llm),
                settings,
            )
    finally:
        await engine.dispose()


@metrics_app.command("load")
def metrics_load(ctx: typer.Context) -> None:
    """Read each metric from every processed annual report into
    company_metrics, replacing the company's values for that year; safe to
    run again."""
    result = asyncio.run(_load_metrics(ctx.obj))
    typer.echo(f"{result.reports} annual reports, {result.llm_calls} LLM calls")
    for metric in METRICS:
        counts = result.extracted[metric]
        typer.echo(
            f"{metric}: {result.stored[metric]} stored; read: {counts['found']} "
            f"found, {counts['not_found']} not found, {counts['unclear']} unclear"
        )
    methods = ("reported", "calculated", "parent")
    typer.echo(
        "equity_total by method: "
        + ", ".join(f"{result.stored[f'equity_total {m}']} {m}" for m in methods)
    )


@app.command("worker")
def worker_command(
    ctx: typer.Context,
    until_done: Annotated[
        bool,
        typer.Option(
            "--until-done",
            help="Stop once no job is waiting, scheduled for a retry or running.",
        ),
    ] = False,
) -> None:
    """Process queued documents one at a time until stopped (Ctrl+C), or until
    no job is left."""
    # Imported here, because Docling takes seconds to import and only the
    # worker needs it.
    from financial_rag.ingestion.parsing.parser import Parser

    settings: Settings = ctx.obj
    # Before the first job, like the models below: without the embeddings
    # service, a worker would fail every document it takes.
    try:
        _check_embeddings(settings)
    except httpx.HTTPError as error:
        typer.echo(f"Embeddings service error: {error}", err=True)
        raise typer.Exit(code=1) from None
    parser = Parser(
        settings.docling_models, settings.parsed_root, ocr=settings.parsing.ocr
    )
    # Before the first job: without its models, a worker would fail every
    # document it takes.
    parser.load_models()
    asyncio.run(run_worker(settings, parser, until_done))


@app.command("api")
def api_command(ctx: typer.Context) -> None:
    """Serve the HTTP API at api.host and api.port until stopped (Ctrl+C)."""
    settings: Settings = ctx.obj
    if settings.api_key is None or not settings.api_key.get_secret_value():
        typer.echo("Configuration error: set API_KEY in .env", err=True)
        raise typer.Exit(code=1)
    # log_config=None: Uvicorn's loggers write through our logging setup.
    uvicorn.run(
        create_app(settings),
        host=settings.api.host,
        port=settings.api.port,
        log_config=None,
    )


@eval_app.command("parser")
def eval_parser(ctx: typer.Context) -> None:
    """Score the parser on ParseBench-2, FinQA dev and TAT-DQA's labelled page
    breaks; writes eval_root/parser.md."""
    settings: Settings = ctx.obj
    root = settings.benchmarks_root
    try:
        pages = load_parsebench2_pages(root)
        finqa_pages = load_finqa_pages(root, "dev")
        breaks = load_page_breaks(root, PAGE_BREAKS)
    except (OSError, ValueError) as error:
        # A file missing before the download, or a test.json or PDF missing after
        # it, or a wrong label.
        typer.echo(f"Benchmark data error: {error}", err=True)
        raise typer.Exit(code=1) from None
    # Imported here: Docling takes seconds to import, and parse-bench is in its
    # own dependency group.
    from financial_rag.evaluation.parser import (
        evaluate_break,
        evaluate_finqa_page,
        evaluate_page,
        parser_report,
    )
    from financial_rag.ingestion.parsing.parser import Parser

    ocr = settings.parsing.ocr
    folder = settings.eval_root / "parsebench2"
    parser = Parser(settings.docling_models, folder / "parsed", ocr=ocr)
    parser.load_models()
    results = _evaluate("ParseBench-2", pages, partial(evaluate_page, parser, root))
    _write_jsonl(folder / "pages.jsonl", results)
    # With config.yaml's eval_root, this is the parsed_root conf/eval/finqa.yaml
    # gives FinQA's import, so the import reuses Docling's output.
    folder = settings.eval_root / "finqa"
    parser = Parser(settings.docling_models, folder / "parsed", ocr=ocr)
    parser.load_models()
    finqa = _evaluate(
        "FinQA dev", finqa_pages, partial(evaluate_finqa_page, parser, root)
    )
    _write_jsonl(folder / "parser_pages.jsonl", finqa)
    # Likewise the parsed_root conf/eval/tatdqa.yaml gives TAT-DQA's import.
    folder = settings.eval_root / "tatdqa"
    parser = Parser(settings.docling_models, folder / "parsed", ocr=ocr)
    parser.load_models()
    merges = _evaluate(
        "TAT-DQA page breaks", breaks, partial(evaluate_break, parser, root)
    )
    _write_jsonl(folder / "parser_breaks.jsonl", merges)
    report = settings.eval_root / "parser.md"
    report.write_text(parser_report(results, finqa, merges, ocr), encoding="utf-8")
    typer.echo(f"Report: {report}")


async def _evaluate_companies(
    settings: Settings, questions: list[Question]
) -> list[CompanyResult]:
    engine = create_engine(settings)
    try:
        async with create_sessionmaker(engine)() as session:
            return await evaluate_companies(session, questions)
    finally:
        await engine.dispose()


@eval_app.command("companies")
def eval_companies(
    ctx: typer.Context,
    dataset: Annotated[
        Literal["finqa", "tatdqa", "financebench"],
        typer.Argument(help="Whose questions; run with its conf/eval config file."),
    ],
    split: Annotated[
        Literal["dev", "test"],
        typer.Option(help="Test only once, at the end of the evaluation steps."),
    ] = "dev",
) -> None:
    """Score the company lookup on a split's questions, in the configured database;
    writes eval_root/<dataset>/companies_<split>.md and .jsonl."""
    settings: Settings = ctx.obj
    selected = _questions(settings, dataset, split)
    try:
        results = asyncio.run(_evaluate_companies(settings, selected))
    except ValueError as error:
        # Usually another dataset's database: check CONFIG_FILE.
        typer.echo(f"Database {settings.postgres_db}: {error}", err=True)
        raise typer.Exit(code=1) from None
    folder = settings.eval_root / dataset
    _write_jsonl(folder / f"companies_{split}.jsonl", results)
    report = folder / f"companies_{split}.md"
    report.write_text(companies_report(dataset, split, results), encoding="utf-8")
    typer.echo(f"{dataset} {split}: {companies_summary(results)}")
    typer.echo(f"Report: {report}")


async def _evaluate_retrieval(
    settings: Settings,
    run: Run,
    retrieval: RetrievalSettings,
    dataset: str,
    split: str,
    questions: list[Question],
) -> tuple[list[QuestionResult], RunInfo]:
    engine = create_engine(settings)
    try:
        async with (
            create_sessionmaker(engine)() as session,
            httpx.AsyncClient(
                base_url=settings.embeddings.url,
                timeout=settings.embeddings.timeout_seconds,
            ) as tei,
            httpx.AsyncClient(
                base_url=settings.reranker.url,
                timeout=settings.reranker.timeout_seconds,
            ) as reranker,
        ):
            await check_index(session, settings.chunking)
            documents = await document_statuses(session)
            response = await tei.get("/info")
            response.raise_for_status()
            reranker_info = None
            if retrieval.reranker:
                answer = await reranker.get("/info")
                answer.raise_for_status()
                reranker_info = answer.json()
            started = datetime.now(UTC)
            results = await evaluate_run(
                session,
                tei,
                reranker,
                retrieval,
                run.company_filter,
                questions,
                partial(_progress, run.name, len(questions)),
            )
            finished = datetime.now(UTC)
    finally:
        await engine.dispose()
    commit, uncommitted = _git_commit()
    info = RunInfo(
        run=run.name,
        compared_with=run.compared_with,
        dataset=dataset,
        split=split,
        database=settings.postgres_db,
        company_filter=run.company_filter,
        chunking=settings.chunking,
        retrieval=retrieval,
        questions=len(questions),
        documents=documents,
        started=started,
        finished=finished,
        host=platform.node(),
        tei=response.json(),
        commit=commit,
        uncommitted_changes=uncommitted,
        reranker=reranker_info,
    )
    return results, info


@eval_app.command("retrieval")
def eval_retrieval(
    ctx: typer.Context,
    dataset: Annotated[
        Literal["finqa", "tatdqa", "financebench"],
        typer.Argument(help="Whose questions; run with its conf/eval config file."),
    ],
    split: Annotated[
        Literal["dev", "test"],
        typer.Option(help="Test only once, with the chosen settings."),
    ] = "dev",
    limit: Annotated[
        int | None, typer.Option(help="Only the first questions, for a smoke test.")
    ] = None,
    run: Annotated[
        list[str] | None,
        typer.Option(help="Only this run; repeat it for several. All without it."),
    ] = None,
    question: Annotated[
        list[str] | None,
        typer.Option(help="Only this question, by id; repeat it for several."),
    ] = None,
) -> None:
    """Search a split's questions with each of step 17's runs, each in its own
    database; writes eval_root/<dataset>/retrieval_<split>/<run>.jsonl and .json."""
    settings: Settings = ctx.obj
    available = {each.name: each for each in RUNS if dataset in each.datasets}
    unknown = sorted(set(run or ()) - set(available))
    if unknown:
        typer.echo(
            f"No such run for {dataset}: {', '.join(unknown)}. "
            f"Runs: {', '.join(available)}",
            err=True,
        )
        raise typer.Exit(code=1)
    runs = [each for name, each in available.items() if not run or name in run]
    questions = _questions(settings, dataset, split)
    if question:
        missing = sorted(set(question) - {each.id for each in questions})
        if missing:
            typer.echo(
                f"No such question in {dataset} {split}: {', '.join(missing)}",
                err=True,
            )
            raise typer.Exit(code=1)
        questions = [each for each in questions if each.id in question]
    questions = questions[:limit]
    files = config_files()
    folder = settings.eval_root / dataset / f"retrieval_{split}"
    for each in runs:
        # A variant's database: its file over the current ones.
        own = files + [variant_file(dataset, each.variant)] if each.variant else files
        run_settings = load_settings(own) if each.variant else settings
        retrieval = RetrievalSettings.model_validate(
            run_settings.retrieval.model_dump() | dict(each.changes)
        )
        try:
            results, info = asyncio.run(
                _evaluate_retrieval(
                    run_settings, each, retrieval, dataset, split, questions
                )
            )
        except (ValueError, OperationalError) as error:
            # OperationalError: also a database that doesn't exist yet.
            reason = error.orig if isinstance(error, OperationalError) else error
            typer.echo(
                f"Database {run_settings.postgres_db}: {reason}. It must be imported "
                f"and processed with CONFIG_FILE={os.pathsep.join(map(str, own))}",
                err=True,
            )
            raise typer.Exit(code=1) from None
        _write_jsonl(folder / f"{each.name}.jsonl", results)
        (folder / f"{each.name}.json").write_text(
            info.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
        top5 = sum(recall(result.rank, 5) for result in results)
        typer.echo(
            f"{each.name}: the PDF in the top 5 for {top5:,} of {len(results):,} "
            "questions"
        )
    typer.echo(f"Results: {folder}")
    # Every dataset's runs so far: the rule decides across datasets.
    found = {
        name: read_runs(settings.eval_root / name / f"retrieval_{split}")
        for name in DATASETS
    }
    report = settings.eval_root / f"retrieval_{split}.md"
    report.write_text(
        retrieval_report(split, {name: runs for name, runs in found.items() if runs}),
        encoding="utf-8",
    )
    typer.echo(f"Report: {report}")


@eval_app.command("answers")
def eval_answers(
    ctx: typer.Context,
    dataset: Annotated[
        Literal["finqa", "tatdqa", "financebench"],
        typer.Argument(help="Whose questions; run with its conf/eval config file."),
    ],
    split: Annotated[
        Literal["dev", "test"],
        typer.Option(help="Test only once, with the chosen settings."),
    ] = "dev",
    limit: Annotated[
        int | None, typer.Option(help="Only the first questions, for a smoke test.")
    ] = None,
    run: Annotated[
        list[str] | None,
        typer.Option(
            help="Only this run; repeat it for several. Without it, all but "
            "fixed-rag and agent."
        ),
    ] = None,
    question: Annotated[
        list[str] | None,
        typer.Option(help="Only this question, by id; repeat it for several."),
    ] = None,
    resume: Annotated[
        bool,
        typer.Option(help="Go on after the questions a stopped run has answered."),
    ] = False,
) -> None:
    """Answer a split's questions with each of the dataset's runs and the
    configured LLM; writes eval_root/<dataset>/answers_<split>/<model>/<run>.jsonl
    and .json. After FinQA or TAT-DQA, also the report of their models' runs,
    eval_root/answers_<split>.md."""
    settings: Settings = ctx.obj
    numeric = dataset in ANSWER_DATASETS
    default = ANSWER_RUNS if numeric else FINANCEBENCH_RUNS
    available = {each.name: each for each in (*default, *AGENT_RUNS)}
    unknown = sorted(set(run or ()) - set(available))
    if unknown:
        typer.echo(
            f"No such run: {', '.join(unknown)}. Runs: {', '.join(available)}",
            err=True,
        )
        raise typer.Exit(code=1)
    runs = (
        [each for name, each in available.items() if name in run]
        if run
        else list(default)
    )
    questions = _questions(settings, dataset, split)
    if question:
        missing = sorted(set(question) - {each.id for each in questions})
        if missing:
            typer.echo(
                f"No such question in {dataset} {split}: {', '.join(missing)}",
                err=True,
            )
            raise typer.Exit(code=1)
        questions = [each for each in questions if each.id in question]
    # Rule 8: yes/no questions and dates are left out; FinanceBench's text
    # answers go to the judge.
    left_out = [
        each.id
        for each in questions
        if numeric and expected_number(each.answer) is None
    ]
    questions = [each for each in questions if each.id not in set(left_out)][:limit]
    # FinanceBench has no dataset-text run.
    contexts = (
        {}
        if dataset == "financebench"
        else load_t2_contexts(settings.benchmarks_root, dataset, split)
    )
    folder = (
        settings.eval_root
        / dataset
        / f"answers_{split}"
        / model_folder(settings.llm.model)
    )
    for each in runs:
        retrieval = RetrievalSettings.model_validate(
            settings.retrieval.model_dump() | dict(each.changes)
        )
        run_settings = settings.model_copy(update={"retrieval": retrieval})
        try:
            asyncio.run(
                _evaluate_answers(
                    run_settings,
                    each,
                    dataset,
                    split,
                    questions,
                    left_out,
                    contexts,
                    folder,
                    resume,
                )
            )
        except (ValueError, OperationalError) as error:
            # OperationalError: also a database that doesn't exist yet.
            reason = error.orig if isinstance(error, OperationalError) else error
            typer.echo(
                f"Run {each.name}, database {settings.postgres_db}: {reason}",
                err=True,
            )
            raise typer.Exit(code=1) from None
        except httpx.HTTPError as error:
            typer.echo(f"Run {each.name}, service error: {error}", err=True)
            raise typer.Exit(code=1) from None
    typer.echo(f"Results: {folder}")
    if numeric:
        _write_answers_report(settings, split)
    if any(each in AGENT_RUNS for each in runs):
        _write_agent_report(settings, split)


@eval_app.command("answers-report")
def eval_answers_report(
    ctx: typer.Context,
    split: Annotated[Literal["dev", "test"], typer.Option()] = "dev",
) -> None:
    """Rewrite eval_root/answers_<split>.md from the results so far and the
    hand checks, without answering anything."""
    _write_answers_report(ctx.obj, split)


def _write_answers_report(settings: Settings, split: str) -> None:
    """The report of every dataset's and model's runs so far, so the models
    are compared, with the expected answers checked by hand."""
    try:
        found = {
            name: read_answer_runs(settings.eval_root / name / f"answers_{split}")
            for name in ANSWER_DATASETS
        }
        checks = load_expected_checks(split)
    except ValueError as error:
        # ValueError includes pydantic's ValidationError for a faulty check.
        typer.echo(f"Report not written: {error}", err=True)
        raise typer.Exit(code=1) from None
    report = settings.eval_root / f"answers_{split}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        answers_report(
            split, {name: runs for name, runs in found.items() if runs}, checks
        ),
        encoding="utf-8",
    )
    typer.echo(f"Report: {report}")


@eval_app.command("agent-report")
def eval_agent_report(
    ctx: typer.Context,
    split: Annotated[Literal["dev", "test"], typer.Option()] = "dev",
) -> None:
    """Rewrite eval_root/agent_<split>.md, fixed RAG against the agent, from
    the results so far, without answering anything."""
    _write_agent_report(ctx.obj, split)


def _write_agent_report(settings: Settings, split: str) -> None:
    """The report of every dataset's fixed-rag and agent runs so far, with the
    rule's verdict on the default."""
    try:
        found = {
            name: read_answer_runs(settings.eval_root / name / f"answers_{split}")
            for name in AGENT_DATASETS
        }
    except ValueError as error:
        typer.echo(f"Report not written: {error}", err=True)
        raise typer.Exit(code=1) from None
    report = settings.eval_root / f"agent_{split}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        agent_report(split, {name: runs for name, runs in found.items() if runs}),
        encoding="utf-8",
    )
    typer.echo(f"Report: {report}")


@eval_app.command("all-companies")
def eval_all_companies(
    ctx: typer.Context,
    split: Annotated[
        Literal["dev", "test"],
        typer.Option(help="Test only once, with the chosen settings."),
    ] = "dev",
    run: Annotated[
        list[str] | None,
        typer.Option(help="Only this run; repeat it for several. Without it, all."),
    ] = None,
) -> None:
    """Answer the questions about all companies within the split's companies,
    with each run and the configured LLM; the SEC's values are the expected
    answers. Writes eval_root/all_companies/<split>/<model>/<run>.jsonl and
    .json. The agent run reads the company_metrics query-metrics loads."""
    settings: Settings = ctx.obj
    unknown = sorted(set(run or ()) - set(ALL_COMPANIES_RUNS))
    if unknown:
        typer.echo(
            f"No such run: {', '.join(unknown)}. Runs: {', '.join(ALL_COMPANIES_RUNS)}",
            err=True,
        )
        raise typer.Exit(code=1)
    runs = [each for each in ALL_COMPANIES_RUNS if not run or each in run]
    try:
        ciks = read_ciks(FINANCEBENCH_CIKS)
        splits = FinancebenchSplits.model_validate(
            yaml.safe_load(FINANCEBENCH_SPLITS.read_text(encoding="utf-8"))
        )
        companies = split_companies(ciks, splits, split)
        sec = read_sec_values(settings.benchmarks_root / SEC_FOLDER, ciks, companies)
    except (OSError, ValueError) as error:
        typer.echo(f"Evaluation data error: {error}", err=True)
        raise typer.Exit(code=1) from None
    folder = (
        settings.eval_root / "all_companies" / split / model_folder(settings.llm.model)
    )
    try:
        asyncio.run(
            _evaluate_all_companies(
                settings, split, companies, expected_answers(sec), runs, folder
            )
        )
    except (ValueError, OperationalError) as error:
        reason = error.orig if isinstance(error, OperationalError) else error
        typer.echo(f"Database {settings.postgres_db}: {reason}", err=True)
        raise typer.Exit(code=1) from None
    except httpx.HTTPError as error:
        typer.echo(f"Service error: {error}", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"Results: {folder}")
    _write_all_companies_report(settings, split)


@eval_app.command("all-companies-report")
def eval_all_companies_report(
    ctx: typer.Context,
    split: Annotated[Literal["dev", "test"], typer.Option()] = "dev",
) -> None:
    """Rewrite eval_root/all_companies_<split>.md from the results so far,
    without answering anything."""
    _write_all_companies_report(ctx.obj, split)


def _write_all_companies_report(settings: Settings, split: str) -> None:
    try:
        runs = read_all_companies_runs(settings.eval_root / "all_companies" / split)
        checks = load_sec_checks(split)
    except (ValueError, yaml.YAMLError) as error:
        typer.echo(f"Report not written: {error}", err=True)
        raise typer.Exit(code=1) from None
    report = settings.eval_root / f"all_companies_{split}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(all_companies_report(split, runs, checks), encoding="utf-8")
    typer.echo(f"Report: {report}")


async def _evaluate_all_companies(
    settings: Settings,
    split: str,
    companies: list[str],
    expected: dict[str, dict[str, Expected]],
    runs: list[str],
    folder: Path,
) -> None:
    """Each run in turn; its results and info are written when it finishes."""
    engine = create_engine(settings)
    sessions = create_sessionmaker(engine)
    model = chat_model(settings.llm)
    try:
        async with (
            httpx.AsyncClient(
                base_url=settings.embeddings.url,
                timeout=settings.embeddings.timeout_seconds,
            ) as tei,
            httpx.AsyncClient(
                base_url=settings.reranker.url,
                timeout=settings.reranker.timeout_seconds,
            ) as reranker,
        ):
            async with sessions() as session:
                ids = await company_ids(session, companies)
            scope = Scope(split, companies, ids, expected)
            served = await _served_model(settings)
            commit, uncommitted = _git_commit()
            for name in runs:
                started = datetime.now(UTC)
                results: list[AllCompaniesResult] = []

                def finished(
                    result: AllCompaniesResult,
                    name: str = name,
                    results: list[AllCompaniesResult] = results,
                ) -> None:
                    results.append(result)
                    typer.echo(f"{name}: {result.question}")

                load = None
                if name == "query-metrics":
                    start = time.monotonic()
                    loaded = await run_query_metrics(
                        sessions, tei, reranker, model, settings, scope, finished
                    )
                    load = asdict(loaded) | {"seconds": time.monotonic() - start}
                else:
                    each = run_agent if name == "agent" else run_check_each_company
                    async with sessions() as session:
                        await each(
                            session, tei, reranker, model, settings, scope, finished
                        )
                _write_jsonl(folder / f"{name}.jsonl", results)
                info = AllCompaniesRunInfo(
                    run=name,
                    split=split,
                    database=settings.postgres_db,
                    llm=settings.llm,
                    retrieval=settings.retrieval,
                    companies=companies,
                    started=started,
                    finished=datetime.now(UTC),
                    host=platform.node(),
                    commit=commit,
                    uncommitted_changes=uncommitted,
                    model=served,
                    load=load,
                )
                (folder / f"{name}.json").write_text(
                    info.model_dump_json(indent=2) + "\n", encoding="utf-8"
                )
    finally:
        await engine.dispose()


@eval_app.command("judge-labels")
def eval_judge_labels(ctx: typer.Context) -> None:
    """Draw the FinanceBench dev text answers to label by hand from the
    configured model's finished runs; writes
    eval_root/financebench/judge_labels_dev.yaml, never over an existing one.
    Test has no labels: judges are checked on dev only."""
    settings: Settings = ctx.obj
    split = "dev"
    model = model_folder(settings.llm.model)
    runs, questions = _financebench_runs(settings, split)
    entries, pool = draw_labels(
        {name: runs[name].results for name in JUDGED_RUNS}, questions
    )
    files = [
        f"{model}/{name}.jsonl (finished {runs[name].info.finished:%Y-%m-%d %H:%M} UTC)"
        for name in JUDGED_RUNS
    ]
    file = settings.eval_root / "financebench" / f"judge_labels_{split}.yaml"
    try:
        write_labels(
            file, entries, label_header(settings.llm.model, files, len(entries), pool)
        )
    except FileExistsError:
        typer.echo(f"{file} exists already and stays as it is", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"{len(entries)} of {pool} text answers to label: {file}")


@eval_app.command("judge-export")
def eval_judge_export(
    ctx: typer.Context,
    judge: Annotated[
        str, typer.Option(help="The judge's model, as its server names it.")
    ],
    split: Annotated[Literal["dev", "test"], typer.Option()] = "dev",
) -> None:
    """Export the configured model's FinanceBench text answers as a job for the
    judge, below its answers: <model>/judge-<judge>/; `jobs run` runs it."""
    settings: Settings = ctx.obj
    runs, questions = _financebench_runs(settings, split)
    bodies = judge_bodies({name: runs[name].results for name in JUDGED_RUNS}, questions)
    folder = (
        settings.eval_root
        / "financebench"
        / f"answers_{split}"
        / model_folder(settings.llm.model)
        / f"judge-{model_folder(judge)}"
    )
    try:
        export_job(folder, "/v1/chat/completions", judge, JUDGE_SETTINGS, bodies)
    except FileExistsError:
        typer.echo(f"{folder} exists already and stays as it is", err=True)
        raise typer.Exit(code=1) from None
    typer.echo(f"Exported {len(bodies)} requests to {folder}")


@eval_app.command("judge-report")
def eval_judge_report(
    ctx: typer.Context,
    split: Annotated[Literal["dev", "test"], typer.Option()] = "dev",
) -> None:
    """Write eval_root/judge_<split>.md from the configured model's FinanceBench
    runs, the judge jobs next to them and the labelling file; judges' scores
    only once every drawn answer is labelled."""
    settings: Settings = ctx.obj
    runs, _ = _financebench_runs(settings, split)
    folder = (
        settings.eval_root
        / "financebench"
        / f"answers_{split}"
        / model_folder(settings.llm.model)
    )
    labels = settings.eval_root / "financebench" / f"judge_labels_{split}.yaml"
    try:
        jobs = read_judge_jobs(folder)
        entries = load_labels(labels) if labels.is_file() else None
        if entries is not None:
            check_labels(entries, runs)
    except (OSError, ValueError) as error:
        # ValueError includes pydantic's ValidationError for a faulty entry.
        typer.echo(f"Report not written: {error}", err=True)
        raise typer.Exit(code=1) from None
    report = settings.eval_root / f"judge_{split}.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        judge_report(split, settings.llm.model, runs, jobs, entries), encoding="utf-8"
    )
    typer.echo(f"Report: {report}")


def _financebench_runs(
    settings: Settings, split: str
) -> tuple[dict[str, LoadedAnswerRun], dict[str, str]]:
    """The configured model's finished FinanceBench runs that are judged, and
    each question's text by id; exits with a message if a run isn't finished."""
    model = model_folder(settings.llm.model)
    folder = settings.eval_root / "financebench" / f"answers_{split}"
    try:
        runs = read_answer_runs(folder).get(settings.llm.model, {})
    except ValueError as error:
        typer.echo(f"Results error: {error}", err=True)
        raise typer.Exit(code=1) from None
    unfinished = [
        name
        for name in JUDGED_RUNS
        if name not in runs or runs[name].info.finished is None
    ]
    if unfinished:
        typer.echo(
            f"Not finished in {folder / model}: {', '.join(unfinished)}", err=True
        )
        raise typer.Exit(code=1)
    questions = {
        each.id: each.question for each in _questions(settings, "financebench", split)
    }
    return runs, questions


async def _evaluate_answers(
    settings: Settings,
    run: AnswerRun,
    dataset: str,
    split: str,
    questions: list[Question],
    left_out: list[str],
    contexts: dict[str, str],
    folder: Path,
    resume: bool,
) -> None:
    """One run: checks the database and the services, then answers the
    questions not yet answered, appending each result as it comes."""
    engine = create_engine(settings)
    try:
        async with (
            create_sessionmaker(engine)() as session,
            httpx.AsyncClient(
                base_url=settings.embeddings.url,
                timeout=settings.embeddings.timeout_seconds,
            ) as tei,
            httpx.AsyncClient(
                base_url=settings.reranker.url,
                timeout=settings.reranker.timeout_seconds,
            ) as reranker,
        ):
            await check_index(session, settings.chunking)
            served = await _served_model(settings)
            tei_info = reranker_info = None
            if run.way in SEARCH_WAYS:
                tei_info = await _info(tei)
                if settings.retrieval.reranker:
                    reranker_info = await _info(reranker)
            commit, uncommitted = _git_commit()
            info = AnswerRunInfo(
                run=run.name,
                way=run.way,
                compared_with=run.compared_with,
                dataset=dataset,
                split=split,
                database=settings.postgres_db,
                llm=settings.llm,
                retrieval=settings.retrieval,
                chunking=settings.chunking,
                questions=len(questions),
                left_out=left_out,
                started=datetime.now(UTC),
                finished=None,
                host=platform.node(),
                commit=commit,
                uncommitted_changes=uncommitted,
                model=served,
                tei=tei_info,
                reranker=reranker_info,
            )
            done, info = start_files(folder, run.name, info, resume)
            remaining = [each for each in questions if each.id not in done]
            if done:
                typer.echo(f"{run.name}: {len(done):,} answered before")
            counted = len(done)

            def finished(result: AnswerResult) -> None:
                nonlocal counted
                append_result(folder, run.name, result)
                counted += 1
                _progress(run.name, len(questions), counted)

            await evaluate_answers(
                session,
                tei,
                reranker,
                chat_model(settings.llm),
                settings,
                run,
                remaining,
                contexts,
                finished,
            )
    finally:
        await engine.dispose()
    write_info(
        folder, run.name, info.model_copy(update={"finished": datetime.now(UTC)})
    )


async def _served_model(settings: Settings) -> dict[str, Any]:
    """The LLM server's entry for the configured model in /v1/models; for
    Ollama with the model's digest from /api/tags, its revision, as a tag can
    point to new weights after a pull."""
    url, model = settings.llm.url.rstrip("/"), settings.llm.model
    async with httpx.AsyncClient(timeout=30) as client:
        response = await client.get(url + "/models")
        response.raise_for_status()
        entries = [e for e in response.json()["data"] if e["id"] == model]
        if not entries:
            raise ValueError(f"{settings.llm.url} doesn't serve {model}")
        entry = dict(entries[0])
        if settings.llm.server == "ollama":
            tags = await client.get(url.removesuffix("/v1") + "/api/tags")
            tags.raise_for_status()
            [entry["digest"]] = [
                each["digest"]
                for each in tags.json()["models"]
                if each["name"] == model
            ]
    return entry


async def _info(service: httpx.AsyncClient) -> dict[str, Any]:
    response = await service.get("/info")
    response.raise_for_status()
    return dict(response.json())


def _questions(
    settings: Settings,
    dataset: Literal["finqa", "tatdqa", "financebench"],
    split: str,
) -> list[Question]:
    """A split's questions; exits with a message if the benchmark data is missing."""
    root = settings.benchmarks_root
    try:
        questions = (
            load_financebench_questions(root, FINANCEBENCH_SPLITS)
            if dataset == "financebench"
            else load_t2_questions(root, dataset)
        )
    except (OSError, ValueError) as error:
        typer.echo(f"Benchmark data error: {error}", err=True)
        raise typer.Exit(code=1) from None
    return [question for question in questions if question.split == split]


def _progress(name: str, total: int, done: int) -> None:
    if done % 50 == 0 or done == total:
        typer.echo(f"{name}: {done}/{total}")


def _git_commit() -> tuple[str | None, bool | None]:
    """The checked-out commit, and whether any file differs from it or is new;
    None for both outside a git checkout."""
    try:
        commit = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (OSError, subprocess.CalledProcessError):
        return None, None
    return commit, bool(status)


def _evaluate[Item, Result](
    name: str, items: list[Item], evaluate: Callable[[Item], Result]
) -> list[Result]:
    """Evaluate each item, printing the progress every 50 items."""
    results = []
    start = time.monotonic()
    for n, item in enumerate(items, start=1):
        results.append(evaluate(item))
        if n % 50 == 0 or n == len(items):
            minutes = (time.monotonic() - start) / 60
            typer.echo(f"{name}: {n}/{len(items)}, {minutes:.0f} min")
    return results


def _write_jsonl(file: Path, results: Sequence[BaseModel]) -> None:
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(
        "".join(result.model_dump_json() + "\n" for result in results),
        encoding="utf-8",
    )
