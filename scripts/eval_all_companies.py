"""The evaluation of the questions about all companies in one go, for the DGX
Spark (step 23).

Checks the GPU and TEI, downloads the benchmarks and the SEC's company facts,
brings FinanceBench's database up to date (the migration of company_metrics,
the import that marks the annual reports), starts Ollama with the instruct
model, runs `financial-rag eval all-companies` and packs the results to bring
back. docs/evaluation.md says how to prepare the machine. Run from the project
root:

    uv run python scripts/eval_all_companies.py [--split dev] [--run NAME ...]
        [--workers 4] [--dry-run]

The download, the database and the import do nothing when their work is done;
the runs start anew each time, `metrics load` included.
"""

import argparse
import platform
import tarfile
from datetime import UTC, datetime
from pathlib import Path

from eval_answers import GPU_COMPOSE, start_ollama
from eval_retrieval import CONFIG, Steps, check_machine, databases, timed

from financial_rag.config import load_settings
from financial_rag.evaluation.all_companies import RUNS


def main() -> None:
    args = parse_args()
    files = databases("financebench")[0]
    settings = load_settings(files)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    # Logs of this invocation.
    folder = settings.eval_root / "all-companies-runs" / f"{args.split}-{stamp}"
    steps = Steps(folder / "logs", args.dry_run)
    with timed("Checks of the GPU and of TEI"):
        if args.dry_run:
            print(
                "  torch on CUDA, Docling on CUDA, both TEI services in float16 "
                "with their CPU results"
            )
        else:
            check_machine(settings)
    with timed("Benchmark data and the SEC's company facts"):
        steps.run("benchmarks-download", [CONFIG], "benchmarks", "download")
        steps.run("benchmarks-metadata", [CONFIG], "benchmarks", "metadata")
        steps.run("sec-download", [CONFIG], "benchmarks", "sec-download")
    metadata = settings.benchmarks_root / "financebench.metadata.csv"
    with timed(f"Database {settings.postgres_db}"):
        steps.run("db-create", files, "db", "create")
        steps.run("db-upgrade", files, "db", "upgrade")
        steps.run("import", files, "import", "--metadata", str(metadata))
        steps.run("worker", files, "worker", "--until-done", workers=args.workers)
    llm = settings.llm
    with timed(f"Ollama with {llm.model}, {llm.context_tokens:,} tokens"):
        start_ollama(GPU_COMPOSE, llm.url, llm.model, llm.context_tokens, args)
    command = ["eval", "all-companies", "--split", args.split]
    for run in args.run or ():
        command += ["--run", run]
    with timed("Runs"):
        steps.run("all-companies", files, *command)
    with timed("Packing"):
        if args.dry_run:
            print(f"  the report, the results and {folder}")
        else:
            print(f"  {pack(settings.eval_root, args.split, folder, stamp)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--run",
        action="append",
        choices=RUNS,
        help="Only this run; repeat it for several. All without it.",
    )
    parser.add_argument(
        "--workers", type=int, default=4, help="Workers for new documents, at once."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the commands; run nothing."
    )
    # start_ollama checks the GPU unless this is set.
    parser.set_defaults(smoke=None)
    return parser.parse_args()


def pack(root: Path, split: str, folder: Path, stamp: str) -> Path:
    """The report, the results and this invocation's logs in one archive in
    `root`, the eval_root."""
    archive = root / f"all-companies-{split}-{platform.node()}-{stamp}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        report = f"all_companies_{split}.md"
        tar.add(root / report, arcname=report)
        results = root / "all_companies" / split
        tar.add(results, arcname=str(results.relative_to(root)))
        tar.add(folder, arcname=str(folder.relative_to(root)))
    return archive


if __name__ == "__main__":
    main()
