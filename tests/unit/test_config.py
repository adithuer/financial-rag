import os
from pathlib import Path

import pytest
from pydantic import ValidationError

from financial_rag.config import LoggingSettings, Settings

REPO_CONFIG = Path(__file__).resolve().parents[2] / "conf" / "config.yaml"
REPO_EVAL = REPO_CONFIG.parent / "eval"

VALID_YAML = (
    "logging:\n  level: info\n  format: json\n"
    "database:\n  host: localhost\n  port: 5432\n"
    "llm:\n  model: qwen3:4b\n"
    "parsing:\n  ocr: false\n"
    "embeddings:\n  url: http://localhost:8081\n  timeout_seconds: 300\n"
    "chunking:\n  text_tokens: 512\n  max_tokens: 1024\n  tables: whole\n"
    "retrieval:\n  candidates: 50\n  rrf_k: 60\n  results: 10\n  table_tokens: 3072\n"
    "  reranker: false\n"
    "archive_root: .data/archive/\n"
    "docling_models: .data/models/docling/\n"
    "parsed_root: .data/parsed/\n"
    "benchmarks_root: .data/benchmarks/\n"
    "eval_root: .data/eval/\n"
)


@pytest.fixture(autouse=True)
def isolated(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Run each test in an empty folder, untouched by the developer's env and .env."""
    monkeypatch.chdir(tmp_path)
    for name in ("CONFIG_FILE", "LOGGING_LEVEL", "LOGGING_FORMAT"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("POSTGRES_USER", "test-user")
    monkeypatch.setenv("POSTGRES_PASSWORD", "test-password")
    monkeypatch.setenv("POSTGRES_DB", "test-db")
    return tmp_path


def write_config(folder: Path, content: str) -> None:
    (folder / "conf").mkdir()
    (folder / "conf" / "config.yaml").write_text(content)


def test_repository_config_loads(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CONFIG_FILE", str(REPO_CONFIG))
    settings = Settings()
    assert settings.logging.level == "info"
    assert settings.logging.format == "json"
    assert settings.database.host == "localhost"
    assert settings.database.port == 5432
    assert settings.llm.model == "qwen3:4b"
    assert settings.parsing.ocr is False
    assert settings.embeddings.url == "http://localhost:8081"
    assert settings.embeddings.timeout_seconds == 300
    assert settings.chunking.text_tokens == 512
    assert settings.chunking.max_tokens == 1024
    assert settings.chunking.tables == "whole"
    assert settings.retrieval.candidates == 50
    assert settings.retrieval.rrf_k == 60
    assert settings.retrieval.results == 10
    assert settings.retrieval.table_tokens == 3072
    assert settings.retrieval.reranker is False
    assert settings.archive_root == Path(".data/archive")
    assert settings.docling_models == Path(".data/models/docling")
    assert settings.parsed_root == Path(".data/parsed")
    assert settings.benchmarks_root == Path(".data/benchmarks")
    assert settings.eval_root == Path(".data/eval")


def test_environment_variable_overrides_yaml(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(isolated, VALID_YAML)
    monkeypatch.setenv("LOGGING_LEVEL", "debug")
    settings = Settings()
    assert settings.logging.level == "debug"
    assert settings.logging.format == "json"


def test_other_environment_variables_do_not_override_yaml(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(isolated, VALID_YAML)
    monkeypatch.setenv("LOGGING_FORMAT", "text")
    monkeypatch.setenv("LOGGING", '{"level": "debug", "format": "text"}')
    assert Settings().logging == LoggingSettings(level="info", format="json")


def test_dotenv_does_not_override_yaml(isolated: Path) -> None:
    write_config(isolated, VALID_YAML)
    (isolated / ".env").write_text(
        'LOGGING_LEVEL=debug\nLOGGING={"level": "debug", "format": "text"}\n'
    )
    assert Settings().logging == LoggingSettings(level="info", format="json")


def test_invalid_logging_level_override_stops_at_startup(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(isolated, VALID_YAML)
    monkeypatch.setenv("LOGGING_LEVEL", "loud")
    with pytest.raises(ValidationError, match="level"):
        Settings()


def test_unknown_dotenv_variable_is_ignored(isolated: Path) -> None:
    write_config(isolated, VALID_YAML)
    (isolated / ".env").write_text("WEBUI_SECRET_KEY=not-for-the-app\n")
    assert Settings().logging.level == "info"


def test_missing_value_stops_at_startup(isolated: Path) -> None:
    write_config(isolated, "logging:\n  level: info\n")
    with pytest.raises(ValidationError, match="format"):
        Settings()


def test_wrong_value_stops_at_startup(isolated: Path) -> None:
    write_config(isolated, "logging:\n  level: loud\n  format: json\n")
    with pytest.raises(ValidationError, match="level"):
        Settings()


def test_reranker_cant_be_switched_on_before_step_18(isolated: Path) -> None:
    write_config(isolated, VALID_YAML.replace("reranker: false", "reranker: true"))
    with pytest.raises(ValidationError, match="reranker"):
        Settings()


def test_missing_database_password_stops_at_startup(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(isolated, VALID_YAML)
    monkeypatch.delenv("POSTGRES_PASSWORD")
    with pytest.raises(ValidationError, match="postgres_password"):
        Settings()


def test_missing_config_file_stops_at_startup() -> None:
    with pytest.raises(FileNotFoundError, match="CONFIG_FILE"):
        Settings()


def config_files(*names: str) -> str:
    """A CONFIG_FILE value that lists several files."""
    return os.pathsep.join(names)


def test_later_config_file_overrides_single_keys(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(isolated, VALID_YAML)
    (isolated / "conf" / "local.yaml").write_text("database:\n  port: 6543\n")
    monkeypatch.setenv(
        "CONFIG_FILE", config_files("conf/config.yaml", "conf/local.yaml")
    )

    settings = Settings()
    assert settings.database.port == 6543
    # The rest of the section comes from the first file.
    assert settings.database.host == "localhost"


def test_missing_later_config_file_stops_at_startup(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(isolated, VALID_YAML)
    monkeypatch.setenv(
        "CONFIG_FILE", config_files("conf/config.yaml", "conf/gone.yaml")
    )
    with pytest.raises(FileNotFoundError, match="gone.yaml"):
        Settings()


def test_database_name_in_a_config_file_wins_over_postgres_db(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(isolated, VALID_YAML + "postgres_db: eval_test\n")
    assert Settings().postgres_db == "eval_test"


@pytest.mark.parametrize("dataset", ["finqa", "tatdqa", "financebench"])
def test_repository_eval_config_files(
    dataset: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(
        "CONFIG_FILE",
        config_files(str(REPO_CONFIG), str(REPO_EVAL / f"{dataset}.yaml")),
    )
    settings = Settings()
    assert settings.postgres_db == f"eval_{dataset}"
    assert settings.archive_root.is_relative_to(settings.benchmarks_root)
    assert settings.parsed_root == Path(f".data/eval/{dataset}/parsed")
    # Everything else comes from config.yaml.
    assert settings.database.host == "localhost"
    assert settings.llm.model == "qwen3:4b"


def test_repository_ocr_config_file(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(
        "CONFIG_FILE", config_files(str(REPO_CONFIG), str(REPO_EVAL / "ocr.yaml"))
    )
    settings = Settings()
    assert settings.parsing.ocr is True
    assert settings.eval_root == Path(".data/eval/ocr")
    # Everything else comes from config.yaml.
    assert settings.parsed_root == Path(".data/parsed")
    assert settings.postgres_db == "test-db"


def test_every_eval_config_file_is_tested() -> None:
    assert sorted(f.stem for f in REPO_EVAL.glob("*.yaml")) == [
        "financebench",
        "finqa",
        "ocr",
        "tatdqa",
    ]
