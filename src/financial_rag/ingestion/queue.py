"""The job queue: the only module that knows Procrastinate.

The rest of the code calls enqueue() and run_worker(), so swapping the queue
library changes this file and the migration that creates its tables.
"""

import asyncio
import contextlib
from collections.abc import Collection, Coroutine
from typing import TYPE_CHECKING, Any

import httpx
from procrastinate import App, JobContext, PsycopgConnector, RetryStrategy
from procrastinate.types import JSONDict
from sqlalchemy.ext.asyncio import AsyncSession

from financial_rag.config import Settings
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.ingestion.tasks import mark_failed, process_document

if TYPE_CHECKING:
    # Not imported at runtime, as in tasks.py.
    from financial_rag.ingestion.parsing.parser import Parser

# A failing job runs 1 + RETRIES times, RETRY_WAIT_SECONDS apart.
RETRIES = 3
RETRY_WAIT_SECONDS = 5
# How often a worker that runs until done checks whether any job is left.
DONE_CHECK_SECONDS = 5.0

# Never connected itself: enqueue() uses the caller's connection, and
# run_worker() swaps in a connector built from the settings.
app = App(connector=PsycopgConnector())


# The name is stored with each job, so it must not change while jobs wait.
@app.task(
    name="process_document",
    pass_context=True,
    retry=RetryStrategy(max_attempts=RETRIES, wait=RETRY_WAIT_SECONDS),
)
async def process_document_job(context: JobContext, document_id: int) -> None:
    worker = context.additional_context
    try:
        await process_document(
            worker["sessions"],
            worker["archive_root"],
            worker["parser"],
            worker["chunking"],
            worker["tei"],
            document_id,
        )
    except Exception as error:
        # job.attempts counts the earlier runs; RetryStrategy stops retrying
        # once it reaches max_attempts, so this run was the last one.
        if context.job.attempts >= RETRIES:
            await mark_failed(worker["sessions"], document_id, error)
        raise


async def enqueue(session: AsyncSession, document_ids: Collection[int]) -> None:
    """Queue one process_document job per document, in the session's transaction.

    The jobs are committed or rolled back with the caller's other changes, so
    a document is never registered without its job, or the reverse.
    """
    if not document_ids:
        return
    connection = await session.connection()
    raw = await connection.get_raw_connection()
    jobs: list[JSONDict] = [
        {"document_id": document_id} for document_id in document_ids
    ]
    deferrer = process_document_job.configure(connection=raw.driver_connection)
    await deferrer.batch_defer_async(*jobs)


async def run_worker(
    settings: Settings, parser: "Parser", until_done: bool = False
) -> None:
    """Process queued jobs one at a time until stopped, all with the same parser
    and the same client for the embeddings service.

    SIGINT (Ctrl+C), SIGTERM or cancelling the task lets the running job
    finish, then returns. With `until_done`, it also returns once no job is
    waiting, scheduled for a retry or running, checked every
    DONE_CHECK_SECONDS; several such workers on one database all return when
    the last job is done. On start, and at each of those checks, the jobs of
    workers that died are queued again.
    """
    connector = PsycopgConnector(
        # Passed to psycopg_pool.AsyncConnectionPool.
        # TODO(step 26): its default of 4 connections per worker, times 40
        # workers, exceeds Postgres's default max_connections of 100.
        kwargs={
            "host": settings.database.host,
            "port": settings.database.port,
            "user": settings.postgres_user,
            "password": settings.postgres_password.get_secret_value(),
            "dbname": settings.postgres_db,
        },
    )
    engine = create_engine(settings)
    try:
        async with httpx.AsyncClient(
            base_url=settings.embeddings.url,
            timeout=settings.embeddings.timeout_seconds,
        ) as tei:
            with app.replace_connector(connector) as worker_app:
                async with worker_app.open_async():
                    await _retry_stalled_jobs(worker_app)
                    worker = worker_app.run_worker_async(
                        concurrency=1,
                        additional_context={
                            "sessions": create_sessionmaker(engine),
                            "archive_root": settings.archive_root,
                            "parser": parser,
                            "chunking": settings.chunking,
                            "tei": tei,
                        },
                    )
                    if until_done:
                        await _run_until_done(worker_app, worker)
                    else:
                        await worker
    finally:
        await engine.dispose()


async def _run_until_done(worker_app: App, worker: Coroutine[Any, Any, None]) -> None:
    """Run the worker while a job is left, then cancel it, which lets a running
    job finish first; raise its error if it stops by itself with one."""
    task = asyncio.create_task(worker)
    try:
        while True:
            await _retry_stalled_jobs(worker_app)
            if not await _jobs_left(worker_app):
                return
            done, _ = await asyncio.wait({task}, timeout=DONE_CHECK_SECONDS)
            if done:
                task.result()
                return
    finally:
        if not task.done():
            task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await task


async def _retry_stalled_jobs(worker_app: App) -> None:
    """Queue again the document jobs of workers that died, such as one that was
    killed: they would stay "doing" for ever.

    A running worker sends a heartbeat every 10 s, and Procrastinate counts a
    job as stalled once its worker has been silent for 30 s, or is gone.
    """
    stalled = await worker_app.job_manager.get_stalled_jobs(
        task_name=process_document_job.name
    )
    for job in stalled:
        await worker_app.job_manager.retry_job(job)


async def _jobs_left(worker_app: App) -> bool:
    """Whether a document job is waiting, scheduled for a retry or running.

    A job waiting for its retry is "todo", like a new one, until its time comes.
    """
    queues = await worker_app.job_manager.list_queues_async(
        task=process_document_job.name
    )
    return any(queue["todo"] or queue["doing"] for queue in queues)
