"""The judges of FinanceBench's text answers in one go, for the DGX Spark,
after scripts/eval_answers.py.

For each judge, restarts Ollama with the judge and JUDGE_CONTEXT tokens,
exports the instruct model's FinanceBench text answers as the judge's job and
runs it; then writes the judge report and packs the jobs to bring back.
docs/evaluation.md says how the labels and the report follow on the laptop.
Run from the project root:

    uv run python scripts/eval_judge.py [--split dev] [--judge NAME ...]
        [--smoke] [--dry-run]

A judge whose job exists isn't exported again, and one that has run doesn't
run again; a job stopped while running runs anew. So after an interruption,
start it again.

With --smoke, the judges run on the CPU on the answers of
`scripts/eval_answers.py --smoke`, in .data/smoke/.
"""

import argparse
import platform
import subprocess
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

from eval_answers import CPU_COMPOSE, GPU_COMPOSE, server_name, start_llm, start_ollama
from eval_retrieval import SMOKE_ROOT, Steps, databases, timed

from financial_rag.config import load_settings
from financial_rag.evaluation.answers import model_folder

# The judges, by the name --judge takes (decision of 2026-12-09).
JUDGES = {
    "gpt-oss": "gpt-oss:20b",
    "instruct": "qwen3:4b-instruct-2507-q4_K_M",
}
# The judges run on Ollama whatever llm.server says, so that the scores of
# both servers' answers are comparable (decisions.md, 2026-12-17).
OLLAMA = Path("conf/eval/ollama.yaml")
# Ollama's context for the judges: a supported request holds up to about
# 7,000 tokens of cited sources, and the reply up to 4,096 more.
JUDGE_CONTEXT = 16_384


def main() -> None:
    args = parse_args()
    extra = [SMOKE_ROOT / "financebench" / "config.yaml"] if args.smoke else []
    if extra and not extra[0].is_file():
        sys.exit(f"No smoke answers: {extra[0]}, which eval_answers.py --smoke writes")
    files = [*databases("financebench")[0], *extra]
    settings = load_settings(files)
    ollama = load_settings([*files, OLLAMA]).llm
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    # Logs of this invocation.
    folder = settings.eval_root / "judge-runs" / f"{args.split}-{stamp}"
    steps = Steps(folder / "logs", args.dry_run)
    compose = CPU_COMPOSE if args.smoke else GPU_COMPOSE
    answers = (
        settings.eval_root
        / "financebench"
        / f"answers_{args.split}"
        / model_folder(settings.llm.model)
    )
    gpu = "none" if args.smoke else "<GPU>" if args.dry_run else gpu_name()
    for name in args.judge:
        judge = JUDGES[name]
        job = answers / f"judge-{model_folder(judge)}"
        with timed(f"Ollama with {judge}, {JUDGE_CONTEXT:,} tokens"):
            start_ollama(compose, ollama.url, judge, JUDGE_CONTEXT, args)
        with timed(f"Judge {judge}"):
            if args.dry_run or not (job / "job.json").is_file():
                steps.run(
                    f"judge-export-{name}",
                    files,
                    *("eval", "judge-export", "--judge", judge, "--split", args.split),
                )
            if args.dry_run or not (job / "run.json").is_file():
                revision, precision = (
                    ("<ID>", "<quantization>")
                    if args.dry_run
                    else ollama_facts(compose, judge)
                )
                steps.run(
                    f"judge-run-{name}",
                    files,
                    *("jobs", "run", str(job)),
                    *("--base-url", ollama.url.removesuffix("/v1")),
                    *("--model-revision", revision, "--precision", precision),
                    *("--gpu", gpu),
                )
    llm = settings.llm
    with timed(f"{server_name(llm)} back to {llm.model}"):
        start_llm(compose, llm, args)
    with timed("Report"):
        steps.run("judge-report", files, "eval", "judge-report", "--split", args.split)
    with timed("Packing"):
        if args.dry_run:
            print(f"  the report, the judge jobs in {answers} and {folder}")
        else:
            print(f"  {pack(settings.eval_root, args.split, answers, folder, stamp)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--judge",
        action="append",
        choices=JUDGES,
        help="Only this judge; repeat it for several. All without it.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="On the CPU, on the answers of eval_answers.py --smoke.",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Print the commands; run nothing."
    )
    args = parser.parse_args()
    # In JUDGES' order, whatever the order given.
    args.judge = [name for name in JUDGES if not args.judge or name in args.judge]
    return args


def gpu_name() -> str:
    """The first GPU's name, as nvidia-smi reports it."""
    names = subprocess.run(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return names.splitlines()[0].strip()


def ollama_facts(compose: list[str], model: str) -> tuple[str, str]:
    """The model's ID in `ollama list`, its revision, and the quantization
    `ollama show` reports, its precision."""

    def output(*command: str) -> list[str]:
        return subprocess.run(
            [*compose, "exec", "ollama", "ollama", *command],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.splitlines()

    [revision] = [
        line.split()[1] for line in output("list") if line.split()[:1] == [model]
    ]
    [precision] = [
        line.split()[1]
        for line in output("show", model)
        if line.split()[:1] == ["quantization"]
    ]
    return revision, precision


def pack(root: Path, split: str, answers: Path, folder: Path, stamp: str) -> Path:
    """The report, every judge job and this invocation's logs in one archive
    in `root`, the eval_root."""
    archive = root / f"judge-{split}-{platform.node()}-{stamp}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(root / f"judge_{split}.md", arcname=f"judge_{split}.md")
        for job in sorted(answers.glob("judge-*")):
            tar.add(job, arcname=str(job.relative_to(root)))
        tar.add(folder, arcname=str(folder.relative_to(root)))
    return archive


if __name__ == "__main__":
    main()
