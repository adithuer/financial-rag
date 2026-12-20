"""The answer evaluation in one go, for the DGX Spark.

Checks the GPU and TEI, downloads the benchmarks, imports and indexes FinQA's,
TAT-DQA's and FinanceBench's evaluation databases, then for each model
restarts the LLM server, llm.server's, with the model's context and runs
`financial-rag eval answers` for each dataset and run; packs the results to bring back. FinanceBench is
answered by the instruct model only; scripts/eval_judge.py judges its text
answers. The instruct model also answers every dataset with fixed RAG and the
agent (step 22). docs/evaluation.md says how to prepare
the machine. Run from the project root:

    uv run python scripts/eval_answers.py [--split dev] [--model NAME ...]
        [--run NAME ...] [--workers 4] [--smoke N] [--dry-run]

Every step does nothing when its work is done; a run whose files exist goes
on with --resume. So after an interruption, start it again.

With --smoke N, the same steps run on a small copy, on the CPU: for each
dataset, the N scorable questions with the smallest PDFs, on a throwaway
Postgres, with everything in .data/smoke/.
"""

import argparse
import contextlib
import json
import os
import platform
import subprocess
import sys
import tarfile
from datetime import UTC, datetime
from pathlib import Path

import httpx
from eval_retrieval import (
    CONFIG,
    SMOKE_ROOT,
    Smoke,
    Steps,
    check_machine,
    count_documents,
    databases,
    smoke_copy,
    timed,
)
from pydantic import ValidationError

from financial_rag.config import LlmSettings, load_settings
from financial_rag.evaluation.answers import (
    AGENT_RUNS,
    ANSWER_DATASETS,
    ANSWER_RUNS,
    FINANCEBENCH_RUNS,
    expected_number,
    financebench_number,
    model_folder,
)
from financial_rag.evaluation.benchmarks import Question

# Each model's config file over the dataset's; the instruct model is
# config.yaml's.
MODELS: dict[str, Path | None] = {
    "instruct": None,
    "larger": Path("conf/eval/llm-larger.yaml"),
    "thinking": Path("conf/eval/llm-thinking.yaml"),
}
# The runs of each model without --run, in this order (decision of
# 2026-12-09): the thinking model only on the run its rule decides on; the
# instruct model also step 22's comparison of fixed RAG and the agent.
MODEL_RUNS = {
    "instruct": [run.name for run in (*ANSWER_RUNS, *AGENT_RUNS)],
    "larger": [run.name for run in ANSWER_RUNS],
    "thinking": ["search"],
}
# Every dataset answered; FinanceBench only by these models, with its own runs
# (decision of 2026-12-09).
DATASETS = (*ANSWER_DATASETS, "financebench")
FINANCEBENCH_MODELS = ("instruct",)
# Ollama on the GPU; a smoke run keeps it on the CPU.
GPU_COMPOSE = ["docker", "compose", "-f", "compose.yaml", "-f", "compose.gpu.yaml"]
CPU_COMPOSE = ["docker", "compose"]
# vLLM runs only on the GPU, also in a smoke run.
VLLM_COMPOSE = [*GPU_COMPOSE, "-f", "compose.vllm.yaml"]
SERVER_NAMES = {"ollama": "Ollama", "vllm": "vLLM"}


def main() -> None:
    args = parse_args()
    base = load_settings([CONFIG])
    args.model = server_models(args.model)
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    eval_root = SMOKE_ROOT / "eval" if args.smoke else base.eval_root
    # Logs and document counts of this invocation.
    folder = eval_root / "answers-runs" / f"{args.split}-{stamp}"
    steps = Steps(
        folder / "logs",
        args.dry_run,
        {"CUDA_VISIBLE_DEVICES": ""} if args.smoke else {},
    )
    compose = CPU_COMPOSE if args.smoke else GPU_COMPOSE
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
                        base,
                        DATASETS,
                        args.split,
                        args.smoke,
                        args.dry_run,
                        smoke_question,
                    )
                )
        documents = {}
        for dataset in DATASETS:
            plain = databases(dataset)[0]
            files = databases(dataset, smoke.configs.get(dataset))[0]
            metadata = smoke.metadata.get(
                dataset, base.benchmarks_root / f"{dataset}.metadata.csv"
            )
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
                    workers=1 if args.smoke else args.workers,
                )
                if not args.dry_run:
                    documents[name] = count_documents(load_settings(files))
        if not args.dry_run:
            folder.mkdir(parents=True, exist_ok=True)
            (folder / "documents.json").write_text(
                json.dumps(documents, indent=2) + "\n", encoding="utf-8"
            )
        for model in args.model:
            extra = [MODELS[model]] if MODELS[model] else []
            llm = load_settings([CONFIG, *extra]).llm
            with timed(f"{server_name(llm)} with {llm.model}"):
                start_llm(compose, llm, args)
            for dataset in DATASETS:
                files = [*databases(dataset, smoke.configs.get(dataset))[0], *extra]
                for run in dataset_runs(model, dataset, args):
                    with timed(f"{model}: {dataset}, {run}"):
                        steps.run(
                            f"answers-{model}-{dataset}-{run}",
                            files,
                            *answers_command(files, dataset, run, smoke, args),
                        )
        with timed(f"{server_name(base.llm)} back to {base.llm.model}"):
            start_llm(compose, base.llm, args)
    with timed("Packing"):
        if args.dry_run:
            print(f"  the report, the result folders and {folder}")
        else:
            print(f"  {pack(eval_root, args.split, folder, stamp)}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--split", choices=("dev", "test"), default="dev")
    parser.add_argument(
        "--model",
        action="append",
        choices=MODELS,
        help="Only this model; repeat it for several. All without it.",
    )
    parser.add_argument(
        "--run",
        action="append",
        choices=[run.name for run in (*ANSWER_RUNS, *AGENT_RUNS)],
        help="Only this run, for every model; repeat it for several. Without "
        "it, each model's runs (the thinking model: search only).",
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


def server_models(asked: list[str] | None) -> list[str]:
    """The models to run, in MODELS' order whatever the order given: those
    asked, or all that the chosen LLM server runs; stop the script if one asked
    has no model for that server."""
    chosen = []
    for name, path in MODELS.items():
        if asked and name not in asked:
            continue
        extra = [path] if path else []
        try:
            load_settings([CONFIG, *extra])
        except ValidationError as error:
            if asked:
                sys.exit(f"The {name} model, {path or CONFIG}: {error}")
            continue
        chosen.append(name)
    return chosen


def smoke_question(question: Question) -> bool:
    """Whether a smoke run may pick the question: FinQA's and TAT-DQA's that
    code scores (rule 8 leaves out yes/no questions and dates), FinanceBench's
    with a text answer, for the judges."""
    if question.dataset == "financebench":
        return financebench_number(question.answer) is None
    return expected_number(question.answer) is not None


def dataset_runs(model: str, dataset: str, args: argparse.Namespace) -> list[str]:
    """The model's runs on the dataset: --run's or the model's own, and on
    FinanceBench only those it has, for FINANCEBENCH_MODELS only."""
    runs: list[str] = args.run or MODEL_RUNS[model]
    if dataset != "financebench":
        return runs
    if model not in FINANCEBENCH_MODELS:
        return []
    return [run.name for run in (*FINANCEBENCH_RUNS, *AGENT_RUNS) if run.name in runs]


def answers_command(
    files: list[Path],
    dataset: str,
    run: str,
    smoke: Smoke,
    args: argparse.Namespace,
) -> list[str]:
    """`eval answers` for one run; with --resume if its files exist, so a
    finished run does nothing and a stopped one goes on."""
    command = ["eval", "answers", dataset, "--split", args.split, "--run", run]
    for id_ in smoke.questions.get(dataset, ()):
        command += ["--question", id_]
    if not args.dry_run:
        settings = load_settings(files)
        results = (
            settings.eval_root
            / dataset
            / f"answers_{args.split}"
            / model_folder(settings.llm.model)
            / f"{run}.json"
        )
        if results.is_file():
            command.append("--resume")
    return command


def server_name(llm: LlmSettings) -> str:
    """The LLM server's name as people write it."""
    return SERVER_NAMES[llm.server]


def start_llm(compose: list[str], llm: LlmSettings, args: argparse.Namespace) -> None:
    """llm's server started with its model and context: Ollama with compose,
    vLLM always on the GPU."""
    if llm.server == "vllm":
        start_vllm(llm, args)
    else:
        start_ollama(compose, llm.url, llm.model, llm.context_tokens, args)


def start_vllm(llm: LlmSettings, args: argparse.Namespace) -> None:
    """vLLM started with the model, its revision and the context, after
    Ollama's container is removed so that its memory is free; stop the script
    unless /v1/models reports that model with that context. The weights come
    from the volume `make models` filled."""
    variables = {
        "VLLM_MODEL": llm.model,
        "VLLM_REVISION": llm.revision or "",
        "VLLM_CONTEXT": str(llm.context_tokens),
    }
    remove = [*VLLM_COMPOSE, "rm", "--stop", "--force", "ollama"]
    up = [*VLLM_COMPOSE, "up", "-d", "--wait", "vllm-server"]
    shown = " ".join(f"{name}={value}" for name, value in variables.items())
    print(f"  {' '.join(remove)}")
    print(f"  {shown} {' '.join(up)}")
    if args.dry_run:
        return
    env = os.environ | variables
    subprocess.run(remove, env=env, check=True, stdout=subprocess.DEVNULL)
    subprocess.run(up, env=env, check=True, stdout=subprocess.DEVNULL)
    served = httpx.get(f"{llm.url.rstrip('/')}/models", timeout=30).json()["data"]
    entries = [entry for entry in served if entry["id"] == llm.model]
    if not entries:
        sys.exit(f"vLLM doesn't serve {llm.model}")
    context = entries[0]["max_model_len"]
    print(f"  context {context:,}")
    if context != llm.context_tokens:
        sys.exit(f"vLLM runs {llm.model} with {context} tokens")


def start_ollama(
    compose: list[str], url: str, model: str, context: int, args: argparse.Namespace
) -> None:
    """Ollama restarted with the context, the model pulled if missing and
    loaded; stop the script unless Ollama reports that context and, outside a
    smoke run, holds the whole model on the GPU."""
    up = [*compose, "up", "-d", "--wait", "ollama"]
    show = [*compose, "exec", "ollama", "ollama", "show", model]
    pull = [*compose, "exec", "ollama", "ollama", "pull", model]
    print(f"  OLLAMA_CONTEXT_LENGTH={context} {' '.join(up)}")
    print(f"  {' '.join(pull)}, if missing")
    if args.dry_run:
        return
    env = os.environ | {"OLLAMA_CONTEXT_LENGTH": str(context)}
    subprocess.run(up, env=env, check=True, stdout=subprocess.DEVNULL)
    if subprocess.run(show, capture_output=True, check=False).returncode != 0:
        subprocess.run(pull, check=True)
    server = url.removesuffix("/v1")
    # One token, so the model is loaded and /api/ps lists it.
    loading = httpx.post(
        f"{server}/api/generate",
        json={
            "model": model,
            "prompt": "Hi",
            "stream": False,
            "options": {"num_predict": 1},
        },
        timeout=600,
    )
    if not loading.is_success:
        sys.exit(f"Ollama couldn't load {model}: {loading.text}")
    loaded = httpx.get(f"{server}/api/ps", timeout=30).json()["models"]
    [entry] = [each for each in loaded if each["name"] == model]
    print(
        f"  context {entry['context_length']:,}, "
        f"{entry['size_vram'] / 1e9:.1f} of {entry['size'] / 1e9:.1f} GB on the GPU"
    )
    if entry["context_length"] != context:
        sys.exit(f"Ollama runs {model} with {entry['context_length']} tokens")
    if not args.smoke and entry["size_vram"] < entry["size"]:
        sys.exit(f"Ollama doesn't hold all of {model} on the GPU")


def pack(root: Path, split: str, folder: Path, stamp: str) -> Path:
    """The report, every dataset's result folders and this invocation's logs
    and document counts, in one archive in `root`, the eval_root."""
    archive = root / f"answers-{split}-{platform.node()}-{stamp}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(root / f"answers_{split}.md", arcname=f"answers_{split}.md")
        for dataset in DATASETS:
            results = root / dataset / f"answers_{split}"
            if results.is_dir():
                tar.add(results, arcname=str(results.relative_to(root)))
        tar.add(folder, arcname=str(folder.relative_to(root)))
    return archive


if __name__ == "__main__":
    main()
