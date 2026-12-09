"""Step 17's retrieval evaluation in one go, for the DGX Spark.

Checks the GPU and TEI, downloads the benchmarks, imports and indexes every
evaluation database, runs `financial-rag eval retrieval` for each dataset and
packs the results to bring back. docs/evaluation.md says how to prepare the
machine. Run from the project root:

    uv run python scripts/eval_retrieval.py [--split dev] [--datasets ...]
        [--run NAME ...] [--workers 4] [--smoke N] [--dry-run]

Every step does nothing when its work is done (an existing database, an
unchanged import, an empty queue), so after an interruption, start it again;
only the evaluation runs again.

With --smoke N, the same steps run on a small copy, on the CPU: for each
dataset, the N questions with the smallest PDFs, on a throwaway Postgres, with
everything in .data/smoke/. That tests the script on the laptop before the
Spark runs it.
"""

import argparse
import asyncio
import contextlib
import json
import os
import platform
import shlex
import shutil
import socket
import subprocess
import sys
import tarfile
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal, cast

import httpx
import psycopg
from sqlalchemy import select

from financial_rag.config import Settings, load_settings
from financial_rag.db.models import Document
from financial_rag.db.session import create_engine, create_sessionmaker
from financial_rag.evaluation.benchmarks import (
    FINANCEBENCH_SPLITS,
    Question,
    load_financebench_questions,
    load_t2_questions,
)
from financial_rag.evaluation.retrieval import (
    DATASETS,
    RUNS,
    document_statuses,
    variant_file,
)
from financial_rag.ingestion.documents import FAILED
from financial_rag.ingestion.metadata import read_metadata, write_metadata
from financial_rag.tei import embed, rerank

CONFIG = Path("conf/config.yaml")
# The financial-rag command of this environment.
COMMAND = str(Path(sys.executable).with_name("financial-rag"))

# The check that TEI on the GPU computes the same vectors and reranker scores
# as on the CPU: TEI's README marks its image for the DGX Spark's GB10 (121-*)
# as experimental. On the laptop's RTX A500, the vectors agreed to a cosine of
# at least 0.99999.
TEI_IMAGE = "ghcr.io/huggingface/text-embeddings-inference"
CPU_IMAGES = {"aarch64": "cpu-arm64", "arm64": "cpu-arm64", "x86_64": "cpu"}
CPU_CHECK_NAME = "financial-rag-tei-cpu-check"
CPU_CHECK_PORT = 8091
MIN_COSINE = 0.9999
# Reranker scores go from 0 to 1.
MAX_SCORE_DIFFERENCE = 0.01
CHECK_TEXTS = (
    "What was the change in net revenue from 2018 to 2019?",
    (
        "Revenue by segment (in millions)\n\n| Segment | 2019 | 2018 |\n"
        "| --- | --- | --- |\n| Cloud | 5,735 | 5,120 |\n| Services | (1,234) | 98 |"
    ),
    (
        "Item 7. Management's Discussion and Analysis of Financial Condition and "
        "Results of Operations. "
    )
    * 20,
)

# The smoke run's copy, made anew each time; its throwaway Postgres is built
# from our Dockerfile, like the integration tests'.
SMOKE_ROOT = Path(".data/smoke")
SMOKE_POSTGRES = "financial-rag-smoke-postgres"
POSTGRES_IMAGE = "financial-rag-postgres:smoke"
POSTGRES_DOCKERFILE = Path("deploy/docker/postgres.Dockerfile")
# Over the dataset's file: a variant's file sets only the database name and
# the chunking, so the two never set the same value.
SMOKE_CONFIG = """\
# Written by scripts/eval_retrieval.py --smoke, over the dataset's file: a few
# questions' PDFs on a throwaway Postgres.
database:
  port: {port}
archive_root: {folder}/archive/
parsed_root: {folder}/parsed/
eval_root: {eval_root}/
"""


def main() -> None:
    args = parse_args()
    base = load_settings([CONFIG])
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    eval_root = SMOKE_ROOT / "eval" if args.smoke else base.eval_root
    # Logs and document counts of this invocation.
    folder = eval_root / "retrieval-runs" / f"{args.split}-{stamp}"
    # A smoke run keeps the laptop's GPU unused: Docling runs on the CPU.
    steps = Steps(
        folder / "logs",
        args.dry_run,
        {"CUDA_VISIBLE_DEVICES": ""} if args.smoke else {},
    )
    with timed("Checks of the GPU and of TEI"):
        if args.smoke:
            print("  skipped: a smoke run uses no GPU")
        elif args.dry_run:
            print(
                "  torch on CUDA, Docling on CUDA, both TEI services in float16 "
                "with their CPU results"
            )
        else:
            check_machine(base)
    with timed("Benchmark data"):
        steps.run("benchmarks-download", [CONFIG], "benchmarks", "download")
        steps.run("benchmarks-metadata", [CONFIG], "benchmarks", "metadata")
    with contextlib.ExitStack() as stack:
        smoke = Smoke()
        if args.smoke:
            with timed(f"Smoke copy: {args.smoke} question(s) per dataset"):
                smoke = stack.enter_context(
                    smoke_copy(
                        base, args.datasets, args.split, args.smoke, args.dry_run
                    )
                )
        workers = 1 if args.smoke else args.workers
        documents = {}
        for dataset in args.datasets:
            metadata = smoke.metadata.get(
                dataset, base.benchmarks_root / f"{dataset}.metadata.csv"
            )
            extra = smoke.configs.get(dataset)
            for plain, files in zip(
                databases(dataset), databases(dataset, extra), strict=True
            ):
                # The extra file only exists outside a dry run.
                name = load_settings(plain).postgres_db
                with timed(f"Database {name}"):
                    steps.run(f"{name}-db-create", files, "db", "create")
                    steps.run(f"{name}-db-upgrade", files, "db", "upgrade")
                    steps.run(
                        f"{name}-import", files, "import", "--metadata", str(metadata)
                    )
                    steps.run(
                        f"{name}-worker",
                        files,
                        "worker",
                        "--until-done",
                        workers=workers,
                    )
                    if not args.dry_run:
                        documents[name] = count_documents(load_settings(files))
        if not args.dry_run:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "documents.json").write_text(
                json.dumps(documents, indent=2) + "\n", encoding="utf-8"
            )
        for dataset in args.datasets:
            with timed(f"Evaluation of {dataset}"):
                options = [
                    *(option for name in args.run for option in ("--run", name)),
                    *(
                        option
                        for id_ in smoke.questions.get(dataset, ())
                        for option in ("--question", id_)
                    ),
                ]
                steps.run(
                    f"eval-{dataset}",
                    databases(dataset, smoke.configs.get(dataset))[0],
                    *("eval", "retrieval", dataset, "--split", args.split, *options),
                )
    with timed("Packing"):
        if args.dry_run:
            print(f"  the report, the run files and {folder}")
        else:
            print(f"  {pack(eval_root, args.split, args.datasets, folder, stamp)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--datasets", nargs="+", choices=DATASETS, default=list(DATASETS)
    )
    parser.add_argument(
        "--run",
        action="append",
        default=[],
        help="Only this run of eval retrieval; repeat it for several. All without it.",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Workers per database, at once."
    )
    parser.add_argument(
        "--smoke",
        type=int,
        metavar="N",
        help="A small run on the CPU: N questions per dataset, a throwaway Postgres.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the commands; run nothing."
    )
    return parser.parse_args()


def databases(dataset: str, extra: Path | None = None) -> list[list[Path]]:
    """The config files of a dataset's databases: its own first, whose parsing
    the variants reuse, then each variant's; `extra` over the dataset's file."""
    own = [CONFIG, Path(f"conf/eval/{dataset}.yaml"), *([extra] if extra else [])]
    variants = dict.fromkeys(
        run.variant for run in RUNS if run.variant and dataset in run.datasets
    )
    return [own, *([*own, variant_file(dataset, name)] for name in variants)]


class Steps:
    """Runs financial-rag commands with their CONFIG_FILE, each one's output in
    its own log file; in a dry run, only prints them."""

    def __init__(
        self, logs: Path, dry_run: bool, env: Mapping[str, str] | None = None
    ) -> None:
        self.logs = logs
        self.dry_run = dry_run
        # Set for every command, over this process's environment.
        self.env = dict(env or {})

    def run(
        self, name: str, files: Sequence[Path], *args: str, workers: int = 1
    ) -> None:
        """Run `financial-rag args`, `workers` times at once; stop the script
        if one fails. Ctrl+C reaches them too, and lets each finish its job."""
        config = os.pathsep.join(map(str, files))
        line = f"CONFIG_FILE={config} financial-rag {shlex.join(args)}"
        print(f"  {line}" + (f"  ({workers} at once)" if workers > 1 else ""))
        if self.dry_run:
            return
        self.logs.mkdir(parents=True, exist_ok=True)
        env = os.environ | self.env | {"CONFIG_FILE": config}
        started = []
        for i in range(1, workers + 1):
            log = self.logs / (f"{name}-{i}.log" if workers > 1 else f"{name}.log")
            with log.open("a", encoding="utf-8") as out:
                out.write(f"$ {line}\n")
                out.flush()
                process = subprocess.Popen(
                    [COMMAND, *args], env=env, stdout=out, stderr=subprocess.STDOUT
                )
            started.append((process, log))
        try:
            failed = [log for process, log in started if process.wait() != 0]
        except KeyboardInterrupt:
            for process, _ in started:
                process.wait()
            raise
        if failed:
            sys.exit(f"Failed: see {', '.join(map(str, failed))}")


@contextlib.contextmanager
def timed(title: str) -> Iterator[None]:
    print(title)
    start = time.monotonic()
    yield
    print(f"  ({(time.monotonic() - start) / 60:.1f} min)")


def check_machine(settings: Settings) -> None:
    """Stop the script unless torch and Docling use the GPU and TEI computes
    on it the vectors it computes on the CPU."""
    # Imported here: they take seconds, and a dry run doesn't need them.
    import torch
    from docling.datamodel.accelerator_options import AcceleratorDevice
    from docling.utils.accelerator_utils import decide_device

    if not torch.cuda.is_available():
        sys.exit("torch sees no GPU")
    ones = torch.ones(512, 512, device="cuda")
    if float((ones @ ones)[0, 0]) != 512:
        sys.exit("torch computes wrong results on the GPU")
    print(f"  torch {torch.__version__} on {torch.cuda.get_device_name(0)}")
    device = decide_device(AcceleratorDevice.AUTO)
    if not device.startswith("cuda"):
        sys.exit(f"Docling would run on {device}, not on the GPU")
    print(f"  Docling on {device}")
    asyncio.run(check_tei(settings))


async def check_tei(settings: Settings) -> None:
    """Both TEI services, embeddings and reranker, on the GPU."""
    async with httpx.AsyncClient(
        base_url=settings.embeddings.url, timeout=settings.embeddings.timeout_seconds
    ) as gpu:
        info = await on_the_gpu(gpu)
        with tei_on_cpu("embeddings", info) as cpu:
            on_gpu = await embed(gpu, CHECK_TEXTS)
            on_cpu = await embed(cpu, CHECK_TEXTS)
    # TEI's vectors have length 1, so the dot product is the cosine.
    cosines = [
        sum(a * b for a, b in zip(x, y, strict=True))
        for x, y in zip(on_gpu, on_cpu, strict=True)
    ]
    print("  cosine of GPU and CPU vectors: " + ", ".join(f"{c:.6f}" for c in cosines))
    if min(cosines) < MIN_COSINE:
        sys.exit(f"TEI's GPU vectors differ from its CPU vectors (< {MIN_COSINE})")
    async with httpx.AsyncClient(
        base_url=settings.reranker.url, timeout=settings.reranker.timeout_seconds
    ) as gpu:
        info = await on_the_gpu(gpu)
        with tei_on_cpu("reranker", info) as cpu:
            # The question against every check text, itself included.
            scores_gpu = await rerank(gpu, CHECK_TEXTS[0], CHECK_TEXTS)
            scores_cpu = await rerank(cpu, CHECK_TEXTS[0], CHECK_TEXTS)
    differences = [abs(a - b) for a, b in zip(scores_gpu, scores_cpu, strict=True)]
    print(
        "  reranker scores on GPU and CPU: "
        + ", ".join(
            f"{a:.4f}/{b:.4f}" for a, b in zip(scores_gpu, scores_cpu, strict=True)
        )
    )
    if max(differences) > MAX_SCORE_DIFFERENCE:
        sys.exit(
            "The reranker's GPU scores differ from its CPU scores "
            f"(> {MAX_SCORE_DIFFERENCE})"
        )


async def on_the_gpu(client: httpx.AsyncClient) -> dict[str, object]:
    """The service's /info; stop the script unless it computes in float16."""
    response = await client.get("/info")
    response.raise_for_status()
    info: dict[str, object] = response.json()
    if info["model_dtype"] != "float16":
        sys.exit(
            f"TEI with {info['model_id']} computes in {info['model_dtype']}, not "
            "float16: it doesn't run on the GPU (is TEI_GPU=121 in .env, and was "
            "it started with GPU=1 make up?)"
        )
    print(f"  TEI {info['version']} with {info['model_id']} in float16")
    return info


@contextlib.contextmanager
def tei_on_cpu(service: str, info: dict[str, object]) -> Iterator[httpx.AsyncClient]:
    """TEI's CPU image of the same version, with the same model and model files
    as the running compose service; removed afterwards."""
    name = f"{CPU_CHECK_NAME}-{service}"
    container = subprocess.run(
        ["docker", "compose", "ps", "--quiet", service],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    volume = subprocess.run(
        [
            "docker",
            "inspect",
            "--format",
            '{{range .Mounts}}{{if eq .Destination "/data"}}{{.Name}}{{end}}{{end}}',
            container,
        ],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    image = f"{TEI_IMAGE}:{CPU_IMAGES[platform.machine()]}-{info['version']}"
    subprocess.run(
        [
            *("docker", "run", "--detach", "--rm", "--name", name),
            *("--publish", f"127.0.0.1:{CPU_CHECK_PORT}:80"),
            *("--volume", f"{volume}:/data", image),
            *("--model-id", str(info["model_id"])),
            *("--max-batch-tokens", str(info["max_batch_tokens"])),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    try:
        url = f"http://127.0.0.1:{CPU_CHECK_PORT}"
        wait_until_healthy(url)
        yield httpx.AsyncClient(base_url=url, timeout=600)
    finally:
        subprocess.run(["docker", "stop", name], check=False, capture_output=True)


def wait_until_healthy(url: str, minutes: float = 15) -> None:
    deadline = time.monotonic() + minutes * 60
    while time.monotonic() < deadline:
        with contextlib.suppress(httpx.HTTPError):
            if httpx.get(f"{url}/health", timeout=5).is_success:
                return
        time.sleep(5)
    sys.exit(f"TEI on the CPU didn't start within {minutes:g} minutes")


def count_documents(settings: Settings) -> dict[str, object]:
    """The database's documents by status, and the failed ones with their error."""

    async def read() -> dict[str, object]:
        engine = create_engine(settings)
        try:
            async with create_sessionmaker(engine)() as session:
                statuses = await document_statuses(session)
                failed = await session.execute(
                    select(Document.file_path, Document.error).where(
                        Document.status == FAILED
                    )
                )
                return {"statuses": statuses, "failed": dict(failed.all())}
        finally:
            await engine.dispose()

    counts = asyncio.run(read())
    print(f"  documents: {counts['statuses']}")
    failed = counts["failed"]
    assert isinstance(failed, dict)
    for path, error in list(failed.items())[:5]:
        print(f"  failed: {path}: {str(error)[:120]}")
    return counts


def pack(
    root: Path,
    split: str,
    datasets: Sequence[str],
    folder: Path,
    stamp: str,
) -> Path:
    """The report, every dataset's run files and this invocation's logs and
    document counts, in one archive in `root`, the eval_root."""
    archive = root / f"retrieval-{split}-{platform.node()}-{stamp}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(root / f"retrieval_{split}.md", arcname=f"retrieval_{split}.md")
        for dataset in datasets:
            results = root / dataset / f"retrieval_{split}"
            tar.add(results, arcname=str(results.relative_to(root)))
        tar.add(folder, arcname=str(folder.relative_to(root)))
    return archive


@dataclass(frozen=True)
class Smoke:
    """What a smoke run uses for each dataset instead of its full data."""

    # The extra config file over the dataset's: port, archive, parsed and eval
    # root.
    configs: dict[str, Path] = field(default_factory=dict)
    metadata: dict[str, Path] = field(default_factory=dict)
    questions: dict[str, list[str]] = field(default_factory=dict)


@contextlib.contextmanager
def smoke_copy(
    base: Settings,
    datasets: Sequence[str],
    split: str,
    count: int,
    dry_run: bool,
    keep: Callable[[Question], bool] | None = None,
) -> Iterator[Smoke]:
    """For each dataset, the `count` questions of the split with the smallest
    PDFs, among those `keep` accepts: their PDFs with their paths, their
    metadata rows and an extra config file, in SMOKE_ROOT made anew; and a
    throwaway Postgres, removed at the end. In a dry run, only what it would
    be."""
    port = free_port()
    smoke = Smoke()
    if not dry_run and SMOKE_ROOT.exists():
        shutil.rmtree(SMOKE_ROOT)
    for dataset in datasets:
        own = load_settings([CONFIG, Path(f"conf/eval/{dataset}.yaml")])
        chosen = smallest_pdfs(base.benchmarks_root, dataset, split, count, keep)
        folder = SMOKE_ROOT / dataset
        smoke.configs[dataset] = folder / "config.yaml"
        smoke.metadata[dataset] = folder / "metadata.csv"
        smoke.questions[dataset] = [question.id for question in chosen]
        print(f"  {dataset}: " + ", ".join(f"{q.id} ({q.pdf})" for q in chosen))
        if dry_run:
            continue
        paths = set()
        for question in chosen:
            source = base.benchmarks_root / question.pdf
            relative = source.relative_to(own.archive_root)
            target = folder / "archive" / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            paths.add(relative.as_posix())
        rows = read_metadata(base.benchmarks_root / f"{dataset}.metadata.csv")
        write_metadata(
            smoke.metadata[dataset], {p: row for p, row in rows.items() if p in paths}
        )
        smoke.configs[dataset].write_text(
            SMOKE_CONFIG.format(
                port=port,
                folder=folder.as_posix(),
                eval_root=(SMOKE_ROOT / "eval").as_posix(),
            ),
            encoding="utf-8",
        )
    if dry_run:
        print(f"  a throwaway Postgres from {POSTGRES_DOCKERFILE} on port {port}")
        yield smoke
        return
    with throwaway_postgres(base, port):
        yield smoke


def smallest_pdfs(
    root: Path,
    dataset: str,
    split: str,
    count: int,
    keep: Callable[[Question], bool] | None = None,
) -> list[Question]:
    """The `count` questions of the split whose PDFs are the smallest files,
    among those `keep` accepts."""
    questions = (
        load_financebench_questions(root, FINANCEBENCH_SPLITS)
        if dataset == "financebench"
        else load_t2_questions(root, cast(Literal["finqa", "tatdqa"], dataset))
    )
    in_split = [
        question
        for question in questions
        if question.split == split and (keep is None or keep(question))
    ]
    return sorted(in_split, key=lambda q: (root / q.pdf).stat().st_size)[:count]


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port: int = probe.getsockname()[1]
        return port


@contextlib.contextmanager
def throwaway_postgres(settings: Settings, port: int) -> Iterator[None]:
    """Our Postgres image, built from the Dockerfile, on `port`, with the user
    from .env; removed at the end."""
    subprocess.run(
        [
            *("docker", "build", "--quiet", "--file", str(POSTGRES_DOCKERFILE)),
            *("--tag", POSTGRES_IMAGE, str(POSTGRES_DOCKERFILE.parent)),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )
    # One left by an earlier run that stopped hard; --rm removes it.
    subprocess.run(["docker", "stop", SMOKE_POSTGRES], check=False, capture_output=True)
    # Passed by name, so the password is in no command line.
    env = os.environ | {
        "POSTGRES_USER": settings.postgres_user,
        "POSTGRES_PASSWORD": settings.postgres_password.get_secret_value(),
        "POSTGRES_DB": settings.postgres_db,
    }
    subprocess.run(
        [
            *("docker", "run", "--detach", "--rm", "--name", SMOKE_POSTGRES),
            *("--env", "POSTGRES_USER", "--env", "POSTGRES_PASSWORD"),
            *("--env", "POSTGRES_DB", "--publish", f"127.0.0.1:{port}:5432"),
            POSTGRES_IMAGE,
        ],
        env=env,
        check=True,
        stdout=subprocess.DEVNULL,
    )
    try:
        wait_for_postgres(settings, port)
        print(f"  Postgres {SMOKE_POSTGRES} on port {port}")
        yield
    finally:
        subprocess.run(
            ["docker", "stop", SMOKE_POSTGRES], check=False, capture_output=True
        )


def wait_for_postgres(settings: Settings, port: int, seconds: float = 120) -> None:
    """Wait until it accepts connections over TCP, which Postgres's image only
    opens once its first setup is done."""
    deadline = time.monotonic() + seconds
    while True:
        try:
            with psycopg.connect(
                host=settings.database.host,
                port=port,
                user=settings.postgres_user,
                password=settings.postgres_password.get_secret_value(),
                dbname=settings.postgres_db,
                connect_timeout=2,
            ):
                return
        except psycopg.OperationalError:
            if time.monotonic() > deadline:
                sys.exit(f"Postgres didn't start within {seconds:g} s")
            time.sleep(1)


if __name__ == "__main__":
    main()
