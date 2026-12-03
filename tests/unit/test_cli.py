import json
from pathlib import Path

import httpx
import pytest
from pydantic import SecretStr
from typer.testing import CliRunner

from financial_rag import cli
from financial_rag.config import Settings
from financial_rag.ingestion.importer import ImportResult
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


# TODO(step 21): use the real api_key field once Settings has it.
class SettingsWithSecret(Settings):
    api_key: SecretStr


def test_config_show_masks_secrets(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "Settings", SettingsWithSecret)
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
    async def fake_import(settings: Settings) -> ImportResult:
        assert settings.archive_root == Path(".data/archive")
        return ImportResult(registered=1, unchanged=7, missing=1, hashed=1)

    monkeypatch.setattr(cli, "_import_archive", fake_import)
    result = runner.invoke(cli.app, ["import"])

    assert result.exit_code == 0
    assert result.stdout == (
        "1 registered, 7 unchanged, 0 moved, 0 restored, 0 superseded, "
        "1 missing, 0 duplicates, 1 hashed\n"
    )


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

    async def fake_run_worker(settings: Settings, parser: FakeParser) -> None:
        assert isinstance(parser, FakeParser)
        calls.append(("run_worker", settings.postgres_db))

    monkeypatch.setattr(parser_module, "Parser", FakeParser)
    monkeypatch.setattr(cli, "run_worker", fake_run_worker)
    return calls


def test_worker_command_loads_the_models_before_it_starts(
    worker_calls: list[object],
) -> None:
    result = runner.invoke(cli.app, ["worker"])

    assert result.exit_code == 0
    assert worker_calls == [
        (Path(".data/models/docling"), Path(".data/parsed"), False),
        "load_models",
        ("run_worker", "test-db"),
    ]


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
    assert ("run_worker", "test-db") not in worker_calls


def test_import_missing_archive() -> None:
    # The working directory is an empty tmp_path, so .data doesn't exist. The
    # scan fails before the first query, so no database is needed.
    result = runner.invoke(cli.app, ["import"])

    assert result.exit_code == 1
    assert "Archive error" in result.stderr
    assert ".data" in result.stderr
