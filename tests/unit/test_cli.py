import json
import re
from pathlib import Path
from typing import Any

import httpx
import pytest
from typer.testing import CliRunner

from financial_rag import cli
from financial_rag.config import Settings
from financial_rag.evaluation.benchmarks import Question
from financial_rag.evaluation.companies import CompanyResult
from financial_rag.ingestion.importer import ImportResult
from financial_rag.ingestion.metadata import (
    CompaniesResult,
    CompanyAliases,
    DocumentMetadata,
)
from financial_rag.ingestion.parsing import parser as parser_module
from financial_rag.ingestion.reference import LoadResult

REPO_CONFIG = Path(__file__).resolve().parents[2] / "conf" / "config.yaml"

runner = CliRunner()


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Use the committed config.yaml, but not the developer's env and .env."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("CONFIG_FILE", str(REPO_CONFIG))
    for name in ("LOGGING_LEVEL", "API_KEY"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("POSTGRES_USER", "test-user")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test-password")
    monkeypatch.setenv("POSTGRES_DB", "test-db")


def test_config_show_prints_merged_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LOGGING_LEVEL", "debug")
    result = runner.invoke(cli.app, ["config", "show"])

    assert result.exit_code == 0
    shown = json.loads(result.stdout)
    assert shown["logging"] == {"level": "debug", "format": "json"}


def test_config_show_masks_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("API_KEY", "super-secret")
    result = runner.invoke(cli.app, ["config", "show"])

    assert result.exit_code == 0
    assert "super-secret" not in result.stdout
    assert json.loads(result.stdout)["api_key"] == "**********"


def test_config_show_masks_database_password() -> None:
    result = runner.invoke(cli.app, ["config", "show"])

    assert result.exit_code == 0
    assert "test-password" not in result.stdout
    assert json.loads(result.stdout)["postgres_password"] == "**********"


def test_invalid_config_stops_with_clear_message(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("CONFIG_FILE", "missing.yaml")
    result = runner.invoke(cli.app, ["config", "show"])

    assert result.exit_code == 1
    assert "Configuration error" in result.stderr


def test_reference_load_missing_file() -> None:
    result = runner.invoke(cli.app, ["reference", "load", "--file", "missing.yaml"])

    assert result.exit_code == 1
    assert "Reference data error" in result.stderr


def test_reference_load_invalid_file(tmp_path: Path) -> None:
    (tmp_path / "concepts.yaml").write_text(
        "- code: a\n  statement: balance_sheet\n  parent: a\n  balance_side: debit\n"
        "  labels: {de: [x], fr: [x], en: [x]}\n",
        encoding="utf-8",
    )
    result = runner.invoke(cli.app, ["reference", "load", "--file", "concepts.yaml"])

    assert result.exit_code == 1
    assert "cycle: a" in result.stderr


def test_reference_load_prints_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_load(settings: Settings, file: Path) -> LoadResult:
        assert file == Path("reference_data/concepts.yaml")
        return LoadResult(concepts=32, seed_labels=192, skipped_labels=1)

    monkeypatch.setattr(cli, "_load_reference", fake_load)
    result = runner.invoke(cli.app, ["reference", "load"])

    assert result.exit_code == 0
    assert result.stdout == "32 concepts, 192 seed labels, 1 labels kept from review\n"


def test_import_prints_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    async def fake_import(
        settings: Settings, metadata: dict[str, DocumentMetadata] | None
    ) -> tuple[ImportResult, int]:
        assert settings.archive_root == Path(".data/archive")
        assert metadata is None
        return ImportResult(registered=1, unchanged=7, missing=1, hashed=1), 8

    monkeypatch.setattr(cli, "_import_archive", fake_import)
    result = runner.invoke(cli.app, ["import"])

    assert result.exit_code == 0
    assert result.stdout == (
        "1 registered, 7 unchanged, 0 moved, 0 restored, 0 superseded, "
        "1 missing, 0 duplicates, 1 hashed, 0 with metadata, "
        "0 metadata rows without file\n"
        "Documents without a company: 8\n"
    )


def test_import_reads_the_metadata_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    file = tmp_path / "metadata.csv"
    file.write_text(
        "file_path,company,title,report_year,doc_type\na.pdf,Muster AG,,2024,\n",
        encoding="utf-8",
    )

    async def fake_import(
        settings: Settings, metadata: dict[str, DocumentMetadata] | None
    ) -> tuple[ImportResult, int]:
        assert metadata == {
            "a.pdf": DocumentMetadata(company="Muster AG", report_year=2024)
        }
        return ImportResult(registered=1, with_metadata=1), 0

    monkeypatch.setattr(cli, "_import_archive", fake_import)
    result = runner.invoke(cli.app, ["import", "--metadata", str(file)])

    assert result.exit_code == 0
    assert "1 with metadata" in result.stdout


@pytest.mark.parametrize(
    "content", [None, "file_path,company\n"], ids=["missing file", "invalid file"]
)
def test_import_stops_on_a_bad_metadata_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: str | None
) -> None:
    file = tmp_path / "metadata.csv"
    if content is not None:
        file.write_text(content, encoding="utf-8")

    async def fake_import(
        settings: Settings, metadata: dict[str, DocumentMetadata] | None
    ) -> tuple[ImportResult, int]:
        raise AssertionError("the import must not run")

    monkeypatch.setattr(cli, "_import_archive", fake_import)
    result = runner.invoke(cli.app, ["import", "--metadata", str(file)])

    assert result.exit_code == 1
    assert "Metadata error" in result.stderr
    assert "metadata.csv" in result.stderr


def test_benchmarks_download_uses_benchmarks_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roots: list[Path] = []

    def fake_download(root: Path, client: httpx.Client) -> None:
        roots.append(root)

    monkeypatch.setattr(cli, "download", fake_download)
    result = runner.invoke(cli.app, ["benchmarks", "download"])

    assert result.exit_code == 0
    assert roots == [Path(".data/benchmarks")]


def test_benchmarks_count_prints_each_benchmark(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_document_hashes(settings: Settings) -> set[str]:
        return {"a" * 64, "b" * 64}

    def fake_counts(root: Path, hashes: set[str]) -> tuple[dict[str, int], int]:
        assert root == Path(".data/benchmarks")
        assert hashes == {"a" * 64, "b" * 64}
        return {"finqa": 2, "tatdqa": 1, "financebench": 0, "parsebench2": 0}, 0

    monkeypatch.setattr(cli, "_document_hashes", fake_document_hashes)
    monkeypatch.setattr(cli, "benchmark_counts", fake_counts)
    result = runner.invoke(cli.app, ["benchmarks", "count"])

    assert result.exit_code == 0
    assert result.stdout == (
        "Database test-db: 2 documents\n"
        "finqa: 2\ntatdqa: 1\nfinancebench: 0\nparsebench2: 0\n"
        "in no benchmark: 0\n"
    )


def test_benchmarks_report_without_downloaded_data(tmp_path: Path) -> None:
    # The working directory is an empty tmp_path, so benchmarks_root doesn't exist.
    result = runner.invoke(cli.app, ["benchmarks", "report"])

    assert result.exit_code == 1
    assert "Benchmark data error" in result.stderr
    assert not (tmp_path / ".data").exists()


def test_eval_parser_without_downloaded_data(tmp_path: Path) -> None:
    # The working directory is an empty tmp_path, so benchmarks_root doesn't exist.
    result = runner.invoke(cli.app, ["eval", "parser"])

    assert result.exit_code == 1
    assert "Benchmark data error" in result.stderr
    assert not (tmp_path / ".data").exists()


def test_jobs_import_without_job_files(tmp_path: Path) -> None:
    result = runner.invoke(cli.app, ["jobs", "import", str(tmp_path)])

    assert result.exit_code == 1
    assert "Job error" in result.stderr
    assert "job.json" in result.stderr


@pytest.fixture
def worker_calls(monkeypatch: pytest.MonkeyPatch) -> list[object]:
    """What the worker command does, in order, with a fake parser and worker."""
    calls: list[object] = []

    class FakeParser:
        def __init__(self, models: Path, parsed_root: Path, ocr: bool) -> None:
            calls.append((models, parsed_root, ocr))

        def load_models(self) -> None:
            calls.append("load_models")

    async def fake_run_worker(
        settings: Settings, parser: FakeParser, until_done: bool
    ) -> None:
        assert isinstance(parser, FakeParser)
        calls.append(("run_worker", settings.postgres_db, until_done))

    def fake_check_embeddings(settings: Settings) -> None:
        calls.append("check_embeddings")

    monkeypatch.setattr(parser_module, "Parser", FakeParser)
    monkeypatch.setattr(cli, "run_worker", fake_run_worker)
    monkeypatch.setattr(cli, "_check_embeddings", fake_check_embeddings)
    return calls


def test_worker_command_loads_the_models_before_it_starts(
    worker_calls: list[object],
) -> None:
    result = runner.invoke(cli.app, ["worker"])

    assert result.exit_code == 0
    assert worker_calls == [
        "check_embeddings",
        (Path(".data/models/docling"), Path(".data/parsed"), False),
        "load_models",
        ("run_worker", "test-db", False),
    ]


def test_worker_command_until_done_tells_the_worker(
    worker_calls: list[object],
) -> None:
    result = runner.invoke(cli.app, ["worker", "--until-done"])

    assert result.exit_code == 0
    assert worker_calls[-1] == ("run_worker", "test-db", True)


def test_api_command_needs_an_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    served: list[object] = []
    monkeypatch.setattr(cli.uvicorn, "run", lambda *args, **kwargs: served.append(1))
    result = runner.invoke(cli.app, ["api"])

    assert result.exit_code == 1
    assert "API_KEY" in result.stderr
    assert served == []


def test_api_command_serves_at_the_configured_address(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    served: list[dict[str, Any]] = []
    monkeypatch.setattr(cli.uvicorn, "run", lambda app, **kwargs: served.append(kwargs))
    monkeypatch.setenv("API_KEY", "key")
    result = runner.invoke(cli.app, ["api"])

    assert result.exit_code == 0
    assert served == [{"host": "127.0.0.1", "port": 8080, "log_config": None}]


def test_worker_command_does_not_start_without_its_models(
    worker_calls: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    def missing(self: object) -> None:
        raise FileNotFoundError("no models")

    # Already the fixture's fake parser.
    monkeypatch.setattr(parser_module.Parser, "load_models", missing)
    result = runner.invoke(cli.app, ["worker"])

    assert result.exit_code == 1
    assert isinstance(result.exception, FileNotFoundError)
    assert ("run_worker", "test-db", False) not in worker_calls


def test_companies_load_prints_counts(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    file = tmp_path / "companies.csv"
    file.write_text("company,aliases\nMuster AG,Muster\n", encoding="utf-8")

    async def fake_load(
        settings: Settings, entries: dict[str, CompanyAliases]
    ) -> CompaniesResult:
        assert entries == {
            "Muster AG": CompanyAliases(company="Muster AG", aliases=("Muster",))
        }
        return CompaniesResult(
            companies=1, created=1, aliases_added=1, aliases_removed=0
        )

    monkeypatch.setattr(cli, "_load_companies", fake_load)
    result = runner.invoke(cli.app, ["companies", "load", str(file)])

    assert result.exit_code == 0
    assert result.stdout == "1 companies (1 created), 1 aliases added, 0 removed\n"


@pytest.mark.parametrize(
    "content", [None, "company\n"], ids=["missing file", "invalid file"]
)
def test_companies_load_stops_on_a_bad_file(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, content: str | None
) -> None:
    file = tmp_path / "companies.csv"
    if content is not None:
        file.write_text(content, encoding="utf-8")

    async def fake_load(
        settings: Settings, entries: dict[str, CompanyAliases]
    ) -> CompaniesResult:
        raise AssertionError("nothing must be loaded")

    monkeypatch.setattr(cli, "_load_companies", fake_load)
    result = runner.invoke(cli.app, ["companies", "load", str(file)])

    assert result.exit_code == 1
    assert "Companies error" in result.stderr
    assert "companies.csv" in result.stderr


def test_benchmarks_metadata_writes_one_file_per_dataset(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    root = tmp_path / ".data" / "benchmarks"
    root.mkdir(parents=True)

    def fake_metadata(root: Path, name: str) -> dict[str, DocumentMetadata]:
        return {f"{name}.pdf": DocumentMetadata(company=f"{name} Inc.")}

    monkeypatch.setattr(cli, "benchmark_metadata", fake_metadata)
    result = runner.invoke(cli.app, ["benchmarks", "metadata"])

    assert result.exit_code == 0
    assert result.stdout.splitlines() == [
        f"{Path('.data/benchmarks') / name}.metadata.csv: 1 PDFs, 1 companies"
        for name in ("finqa", "tatdqa", "financebench")
    ]
    assert (root / "tatdqa.metadata.csv").read_text(encoding="utf-8") == (
        "file_path,company,title,report_year,doc_type\ntatdqa.pdf,tatdqa Inc.,,,\n"
    )


def test_benchmarks_metadata_before_the_download() -> None:
    # The working directory is an empty tmp_path.
    result = runner.invoke(cli.app, ["benchmarks", "metadata"])

    assert result.exit_code == 1
    assert "Benchmark data error" in result.stderr


def fake_question(number: int, split: str) -> Question:
    return Question(
        id=f"finqa_{split}_{number}",
        dataset="finqa",
        split=split,
        question=f"Question {number}?",
        answer="1",
        pdf=f"t2-ragbench/data/FinQA/{split}/pdf/{number}.pdf",
        pdf_sha256=str(number) * 64,
        company="Visa Inc.",
        evidence=(),
    )


def test_eval_companies_writes_the_report_and_the_results(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    questions = [fake_question(1, "dev"), fake_question(2, "test")]
    monkeypatch.setattr(cli, "load_t2_questions", lambda root, name: questions)

    async def fake_evaluate(
        settings: Settings, selected: list[Question]
    ) -> list[CompanyResult]:
        assert [question.id for question in selected] == ["finqa_dev_1"]
        return [
            CompanyResult(
                id="finqa_dev_1",
                question="Question 1?",
                company="Visa Inc.",
                kind="none",
                matches=(),
                outcome="none",
                trigram=False,
            )
        ]

    monkeypatch.setattr(cli, "_evaluate_companies", fake_evaluate)
    result = runner.invoke(cli.app, ["eval", "companies", "finqa"])

    assert result.exit_code == 0
    folder = Path(".data/eval/finqa")
    assert result.stdout == (
        "finqa dev: 0 right, 0 wrong, 0 several, with the right one, "
        "0 several, without the right one, 1 none\n"
        f"Report: {folder / 'companies_dev.md'}\n"
    )
    assert (
        (tmp_path / folder / "companies_dev.md")
        .read_text()
        .startswith("# Company lookup: finqa dev")
    )
    lines = (tmp_path / folder / "companies_dev.jsonl").read_text().splitlines()
    assert [json.loads(line)["outcome"] for line in lines] == ["none"]


def test_eval_companies_in_another_datasets_database(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli, "load_t2_questions", lambda root, name: [fake_question(1, "dev")]
    )

    async def fake_evaluate(
        settings: Settings, selected: list[Question]
    ) -> list[CompanyResult]:
        raise ValueError("1 of 1 questions have no document with a company")

    monkeypatch.setattr(cli, "_evaluate_companies", fake_evaluate)
    result = runner.invoke(cli.app, ["eval", "companies", "finqa"])

    assert result.exit_code == 1
    assert result.stderr == (
        "Database test-db: 1 of 1 questions have no document with a company\n"
    )


def test_eval_retrieval_runs_only_the_questions_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    questions = [fake_question(n, "dev") for n in (1, 2, 3)]
    monkeypatch.setattr(cli, "load_t2_questions", lambda root, name: questions)
    searched: list[str] = []

    async def fake_evaluate(*args: Any) -> Any:
        searched.extend(question.id for question in args[-1])
        raise ValueError("stop here")

    monkeypatch.setattr(cli, "_evaluate_retrieval", fake_evaluate)
    result = runner.invoke(
        cli.app,
        [
            *("eval", "retrieval", "finqa", "--run", "baseline"),
            *("--question", "finqa_dev_3", "--question", "finqa_dev_1"),
        ],
    )

    assert result.exit_code == 1
    # In the split's order.
    assert searched == ["finqa_dev_1", "finqa_dev_3"]


def test_eval_retrieval_stops_at_an_unknown_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli, "load_t2_questions", lambda root, name: [fake_question(1, "dev")]
    )

    async def fake_evaluate(*args: Any) -> Any:
        raise AssertionError("no database is opened")

    monkeypatch.setattr(cli, "_evaluate_retrieval", fake_evaluate)
    result = runner.invoke(
        cli.app, ["eval", "retrieval", "finqa", "--question", "finqa_test_1"]
    )

    assert result.exit_code == 1
    assert result.stderr == "No such question in finqa dev: finqa_test_1\n"


def test_import_missing_archive() -> None:
    # The working directory is an empty tmp_path, so .data doesn't exist. The
    # scan fails before the first query, so no database is needed.
    result = runner.invoke(cli.app, ["import"])

    assert result.exit_code == 1
    assert "Archive error" in result.stderr
    assert ".data" in result.stderr


def test_worker_command_does_not_start_without_the_embeddings_service(
    worker_calls: list[object], monkeypatch: pytest.MonkeyPatch
) -> None:
    def unreachable(settings: Settings) -> None:
        raise httpx.ConnectError("Connection refused")

    monkeypatch.setattr(cli, "_check_embeddings", unreachable)
    result = runner.invoke(cli.app, ["worker"])

    assert result.exit_code == 1
    assert result.stderr == "Embeddings service error: Connection refused\n"
    # Stopped before loading the models, which takes seconds.
    assert worker_calls == []


def test_eval_answers_leaves_out_yes_no_questions_before_the_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # fake_question's answer "1" is a yes/no answer; 1.0 is a number.
    questions = [
        fake_question(n, "dev").model_copy(update={"answer": answer})
        for n, answer in ((1, "1"), (2, "1.0"), (3, "-2.5"), (4, "7.0"))
    ]
    monkeypatch.setattr(cli, "load_t2_questions", lambda root, name: questions)
    monkeypatch.setattr(cli, "load_t2_contexts", lambda root, name, split: {})
    asked: list[tuple[str, list[str], list[str]]] = []

    async def fake_evaluate(settings: Settings, run: Any, *args: Any) -> None:
        chosen, left_out, _, folder = args[2:6]
        asked.append((run.name, [q.id for q in chosen], left_out))
        # As the real run does when it starts.
        folder.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(cli, "_evaluate_answers", fake_evaluate)
    result = runner.invoke(
        cli.app,
        ["eval", "answers", "finqa", "--run", "closed-book", "--limit", "2"],
    )

    assert result.exit_code == 0, result.output
    assert asked == [("closed-book", ["finqa_dev_2", "finqa_dev_3"], ["finqa_dev_1"])]
    assert result.stdout.endswith(
        "Results: .data/eval/finqa/answers_dev/qwen3-4b-instruct-2507-q4_K_M\n"
        "Report: .data/eval/answers_dev.md\n"
    )


def test_eval_answers_on_financebench_runs_its_three_runs_with_every_question(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    questions = [
        fake_question(n, "dev").model_copy(
            update={
                "id": f"financebench_id_{n}",
                "dataset": "financebench",
                "answer": a,
            }
        )
        for n, a in ((1, "$1577.00"), (2, "Amcor is a global leader."))
    ]
    monkeypatch.setattr(
        cli, "load_financebench_questions", lambda root, splits: questions
    )
    asked: list[tuple[str, list[str], list[str], dict[str, str]]] = []

    async def fake_evaluate(settings: Settings, run: Any, *args: Any) -> None:
        chosen, left_out, contexts, folder = args[2:6]
        asked.append((run.name, [q.id for q in chosen], left_out, contexts))
        folder.mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(cli, "_evaluate_answers", fake_evaluate)
    result = runner.invoke(cli.app, ["eval", "answers", "financebench"])

    assert result.exit_code == 0, result.output
    ids = ["financebench_id_1", "financebench_id_2"]
    assert asked == [
        ("closed-book", ids, [], {}),
        ("search", ids, [], {}),
        ("search-reranker", ids, [], {}),
    ]
    # Step 20's report covers FinQA and TAT-DQA only.
    assert result.stdout == (
        "Results: .data/eval/financebench/answers_dev/qwen3-4b-instruct-2507-q4_K_M\n"
    )


def test_eval_answers_runs_fixed_rag_and_the_agent_only_when_named(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    questions = [
        fake_question(1, "dev").model_copy(
            update={"id": "financebench_id_1", "dataset": "financebench"}
        )
    ]
    monkeypatch.setattr(
        cli, "load_financebench_questions", lambda root, splits: questions
    )
    asked: list[str] = []

    async def fake_evaluate(settings: Settings, run: Any, *args: Any) -> None:
        asked.append(f"{run.name}, reranker {settings.retrieval.reranker}")
        args[5].mkdir(parents=True, exist_ok=True)

    monkeypatch.setattr(cli, "_evaluate_answers", fake_evaluate)
    result = runner.invoke(
        cli.app,
        ["eval", "answers", "financebench", "--run", "agent", "--run", "fixed-rag"],
    )

    assert result.exit_code == 0, result.output
    assert asked == ["fixed-rag, reranker False", "agent, reranker False"]
    assert result.stdout.endswith("Report: .data/eval/agent_dev.md\n")


def test_eval_answers_on_financebench_has_no_dataset_text_run() -> None:
    result = runner.invoke(
        cli.app, ["eval", "answers", "financebench", "--run", "dataset-text"]
    )

    assert result.exit_code == 1
    assert result.stderr == (
        "No such run: dataset-text. Runs: closed-book, search, search-reranker, "
        "fixed-rag, agent\n"
    )


def test_eval_answers_report_writes_the_report_without_runs() -> None:
    result = runner.invoke(cli.app, ["eval", "answers-report"])

    assert result.exit_code == 0, result.output
    assert result.stdout == "Report: .data/eval/answers_dev.md\n"
    report = Path(".data/eval/answers_dev.md").read_text(encoding="utf-8")
    assert report.startswith("# Answer evaluation: dev")


def test_eval_agent_report_writes_the_report_without_runs() -> None:
    result = runner.invoke(cli.app, ["eval", "agent-report"])

    assert result.exit_code == 0, result.output
    assert result.stdout == "Report: .data/eval/agent_dev.md\n"
    report = Path(".data/eval/agent_dev.md").read_text(encoding="utf-8")
    assert report.startswith("# Fixed RAG against the agent: dev")
    assert (
        "Decision: incomplete: no fixed-rag and agent run on finqa, tatdqa." in report
    )


def test_eval_answers_stops_at_an_unknown_run() -> None:
    result = runner.invoke(cli.app, ["eval", "answers", "finqa", "--run", "rag"])

    assert result.exit_code == 1
    assert result.stderr.startswith("No such run: rag. Runs: closed-book, ")


def fake_financebench_runs(
    monkeypatch: pytest.MonkeyPatch, finished: bool = True
) -> None:
    """Three finished runs answering two text questions, in place of the
    result files."""
    from datetime import UTC, datetime

    from financial_rag.evaluation.answers import AnswerResult, AnswerRunInfo
    from financial_rag.evaluation.answers_report import LoadedAnswerRun

    questions = [
        fake_question(n, "dev").model_copy(
            update={"id": f"financebench_id_{n}", "dataset": "financebench"}
        )
        for n in (1, 2)
    ]
    monkeypatch.setattr(
        cli, "load_financebench_questions", lambda root, splits: questions
    )
    info = AnswerRunInfo.model_construct(
        finished=datetime(2026, 12, 10, 8, tzinfo=UTC) if finished else None
    )

    def results(run: str) -> list[AnswerResult]:
        return [
            AnswerResult(
                id=q.id,
                company="Visa Inc.",
                expected="It grew.",
                kind="answer",
                text=f"{run}: it grew.",
                unit="",
                formula=None,
                value=None,
                number=None,
                sources=(),
                cut=None,
                problems=(),
                seconds=1.0,
                scored="text",
                strict=False,
                number_match=False,
            )
            for q in questions
        ]

    runs = {
        run: LoadedAnswerRun(info, results(run))
        for run in ("closed-book", "search", "search-reranker")
    }
    monkeypatch.setattr(
        cli,
        "read_answer_runs",
        # Keyed by the model's name, as read_answer_runs does.
        lambda folder: {"qwen3:4b-instruct-2507-q4_K_M": runs},
    )


def test_eval_judge_labels_writes_the_file_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_financebench_runs(monkeypatch)
    file = Path(".data/eval/financebench/judge_labels_dev.yaml")

    result = runner.invoke(cli.app, ["eval", "judge-labels"])

    assert result.exit_code == 0, result.output
    assert result.stdout == f"6 of 6 text answers to label: {file}\n"
    text = file.read_text(encoding="utf-8")
    assert "search.jsonl (finished 2026-12-10 08:00 UTC)" in text

    again = runner.invoke(cli.app, ["eval", "judge-labels"])

    assert again.exit_code == 1
    assert again.stderr == f"{file} exists already and stays as it is\n"
    assert file.read_text(encoding="utf-8") == text


def test_eval_judge_labels_needs_every_run_finished(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_financebench_runs(monkeypatch, finished=False)

    result = runner.invoke(cli.app, ["eval", "judge-labels"])

    assert result.exit_code == 1
    assert result.stderr.startswith("Not finished in ")
    assert result.stderr.endswith(": closed-book, search, search-reranker\n")
    assert not Path(".data/eval/financebench/judge_labels_dev.yaml").exists()


def test_eval_judge_export_writes_the_judges_job_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_financebench_runs(monkeypatch)
    folder = Path(
        ".data/eval/financebench/answers_dev/qwen3-4b-instruct-2507-q4_K_M/"
        "judge-gpt-oss-20b"
    )

    result = runner.invoke(cli.app, ["eval", "judge-export", "--judge", "gpt-oss:20b"])

    assert result.exit_code == 0, result.output
    # Two questions: correct in three runs, supported in the two search runs.
    assert result.stdout == f"Exported 10 requests to {folder}\n"
    first = json.loads((folder / "input.jsonl").read_text().splitlines()[0])
    assert first["custom_id"] == "correct/closed-book/financebench_id_1"
    assert (first["body"]["model"], first["body"]["max_tokens"]) == (
        "gpt-oss:20b",
        4096,
    )

    again = runner.invoke(cli.app, ["eval", "judge-export", "--judge", "gpt-oss:20b"])

    assert again.exit_code == 1
    assert again.stderr == f"{folder} exists already and stays as it is\n"


def test_eval_judge_export_needs_every_run_finished(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_financebench_runs(monkeypatch, finished=False)

    result = runner.invoke(cli.app, ["eval", "judge-export", "--judge", "gpt-oss:20b"])

    assert result.exit_code == 1
    assert result.stderr.startswith("Not finished in ")


def test_eval_judge_report_writes_the_report_without_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_financebench_runs(monkeypatch)

    result = runner.invoke(cli.app, ["eval", "judge-report"])

    assert result.exit_code == 0, result.output
    assert result.stdout == "Report: .data/eval/judge_dev.md\n"
    report = Path(".data/eval/judge_dev.md").read_text(encoding="utf-8")
    assert report.startswith("# Judge evaluation: FinanceBench, dev\n")
    assert "No labelling file yet." in report


def test_eval_judge_report_stops_at_a_faulty_labelling_file(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_financebench_runs(monkeypatch)
    labels = Path(".data/eval/financebench/judge_labels_dev.yaml")
    labels.parent.mkdir(parents=True)
    labels.write_text("- key: search/financebench_id_1\n  correct: right\n")

    result = runner.invoke(cli.app, ["eval", "judge-report"])

    assert result.exit_code == 1
    assert result.stderr.startswith("Report not written: ")
    assert not Path(".data/eval/judge_dev.md").exists()


def test_eval_judge_labels_draws_from_dev_only() -> None:
    result = runner.invoke(cli.app, ["eval", "judge-labels", "--split", "test"])

    assert result.exit_code == 2
    # Typer colors its errors on GitHub Actions, with codes inside the text.
    output = re.sub(r"\x1b\[[0-9;]*m", "", result.output)
    assert "No such option: --split" in output


def test_sec_download_needs_the_sec_user_agent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    requested: list[str] = []
    monkeypatch.setattr(cli, "download_sec", lambda *args: requested.append("sec"))

    result = runner.invoke(cli.app, ["benchmarks", "sec-download"])

    assert result.exit_code == 1
    assert "SEC_USER_AGENT" in result.stderr
    assert requested == []


def test_eval_all_companies_stops_without_the_sec_files(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = REPO_CONFIG.parents[1]
    monkeypatch.setattr(cli, "FINANCEBENCH_CIKS", repo / cli.FINANCEBENCH_CIKS)
    monkeypatch.setattr(cli, "FINANCEBENCH_SPLITS", repo / cli.FINANCEBENCH_SPLITS)
    started: list[str] = []
    monkeypatch.setattr(
        cli, "_evaluate_all_companies", lambda *args: started.append("run")
    )

    result = runner.invoke(cli.app, ["eval", "all-companies"])

    assert result.exit_code == 1
    assert "financial-rag benchmarks sec-download" in result.stderr
    assert started == []


def test_eval_all_companies_rejects_an_unknown_run() -> None:
    result = runner.invoke(cli.app, ["eval", "all-companies", "--run", "fixed-rag"])

    assert result.exit_code == 1
    assert "No such run: fixed-rag" in result.stderr


def test_the_all_companies_report_without_results(tmp_path: Path) -> None:
    result = runner.invoke(cli.app, ["eval", "all-companies-report"])

    assert result.exit_code == 0
    [report] = tmp_path.rglob("all_companies_dev.md")
    assert "No runs yet." in report.read_text(encoding="utf-8")
