import os
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError

from financial_rag import config
from financial_rag.config import (
    LlmSettings,
    LoggingSettings,
    Settings,
    load_settings,
)

REPO_CONFIG = Path(__file__).resolve().parents[2] / "conf" / "config.yaml"
REPO_EVAL = REPO_CONFIG.parent / "eval"

VALID_YAML = (
    "logging:\n  level: info\n  format: json\n"
    "database:\n  host: localhost\n  port: 5432\n"
    "llm:\n  url: http://localhost:11434/v1\n  model: qwen3:4b\n  temperature: 0\n"
    "  context_tokens: 8192\n  answer_tokens: 512\n  timeout_seconds: 600\n"
    "parsing:\n  ocr: false\n"
    "embeddings:\n  url: http://localhost:8081\n  timeout_seconds: 300\n"
    "reranker:\n  url: http://localhost:8082\n  timeout_seconds: 300\n"
    "chunking:\n  text_tokens: 512\n  max_tokens: 1024\n  tables: whole\n"
    "  context: []\n"
    "retrieval:\n  candidates: 50\n  rrf_k: 60\n  results: 10\n"
    "  searches: [keyword, vector]\n  keyword_ranking: bm25\n"
    "  names_removed_from: [keyword]\n"
    "  whole_tables: true\n  table_tokens: 3072\n  reranker: false\n"
    "  rerank_candidates: 20\n"
    "api:\n  host: 127.0.0.1\n  port: 8080\n"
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
    assert settings.llm.url == "http://localhost:11434/v1"
    assert settings.llm.model == "qwen3:4b-instruct-2507-q4_K_M"
    assert settings.llm.temperature == 0
    assert settings.llm.context_tokens == 8192
    assert settings.llm.answer_tokens == 512
    assert settings.llm.timeout_seconds == 600
    assert settings.parsing.ocr is False
    assert settings.embeddings.url == "http://localhost:8081"
    assert settings.embeddings.timeout_seconds == 300
    assert settings.reranker.url == "http://localhost:8082"
    assert settings.reranker.timeout_seconds == 300
    assert settings.chunking.text_tokens == 512
    assert settings.chunking.max_tokens == 1024
    assert settings.chunking.tables == "whole"
    assert settings.chunking.context == []
    assert settings.retrieval.candidates == 50
    assert settings.retrieval.rrf_k == 60
    assert settings.retrieval.results == 10
    assert settings.retrieval.searches == ["keyword", "vector"]
    assert settings.retrieval.keyword_ranking == "bm25"
    assert settings.retrieval.names_removed_from == ["keyword", "vector"]
    assert settings.retrieval.whole_tables is True
    assert settings.retrieval.table_tokens == 3072
    assert settings.retrieval.reranker is False
    assert settings.retrieval.rerank_candidates == 20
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


def test_the_reranker_can_be_switched_on(isolated: Path) -> None:
    write_config(isolated, VALID_YAML.replace("reranker: false", "reranker: true"))
    assert Settings().retrieval.reranker is True


@pytest.mark.parametrize(
    ("valid", "wrong"),
    [
        ("searches: [keyword, vector]", "searches: []"),
        ("searches: [keyword, vector]", "searches: [keyword, bm25]"),
        ("searches: [keyword, vector]", "searches: [keyword, keyword]"),
        ("names_removed_from: [keyword]", "names_removed_from: [vector, vector]"),
        ("keyword_ranking: bm25", "keyword_ranking: tf_idf"),
        ("context: []", "context: [ticker]"),
        ("context: []", "context: [year, year]"),
    ],
)
def test_wrong_search_and_context_settings_stop_at_startup(
    isolated: Path, valid: str, wrong: str
) -> None:
    write_config(isolated, VALID_YAML.replace(valid, wrong))
    with pytest.raises(ValidationError, match=wrong.split(":")[0]):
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


def test_config_files_are_the_ones_config_file_names(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert config.config_files() == [Path("conf/config.yaml")]
    monkeypatch.setenv("CONFIG_FILE", config_files("a.yaml", "conf/b.yaml"))
    assert config.config_files() == [Path("a.yaml"), Path("conf/b.yaml")]


def test_load_settings_reads_its_files_and_leaves_config_file_alone(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    write_config(isolated, VALID_YAML)
    (isolated / "conf" / "variant.yaml").write_text("postgres_db: eval_variant\n")
    monkeypatch.setenv("CONFIG_FILE", "conf/config.yaml")

    loaded = load_settings([Path("conf/config.yaml"), Path("conf/variant.yaml")])

    assert loaded.postgres_db == "eval_variant"
    assert os.environ["CONFIG_FILE"] == "conf/config.yaml"
    assert Settings().postgres_db == "test-db"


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
    assert settings.llm.model == "qwen3:4b-instruct-2507-q4_K_M"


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


# Each model of step 20 besides config.yaml's, as conf/eval/llm-<name>.yaml:
# the LLM settings it changes.
MODELS: dict[str, dict[str, Any]] = {
    "thinking": {
        "model": "qwen3:4b-thinking-2507-q4_K_M",
        "temperature": 0.6,
        "context_tokens": 20480,
        "answer_tokens": 12800,
    },
    "larger": {"model": "qwen3:30b-a3b-instruct-2507-q4_K_M"},
}


@pytest.mark.parametrize("name", MODELS)
def test_repository_model_config_files(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = [str(REPO_CONFIG), str(REPO_EVAL / "finqa.yaml")]
    monkeypatch.setenv("CONFIG_FILE", config_files(*files))
    base = Settings()
    model_file = str(REPO_EVAL / f"llm-{name}.yaml")
    monkeypatch.setenv("CONFIG_FILE", config_files(*files, model_file))
    settings = Settings()

    assert settings.llm == base.llm.model_copy(update=MODELS[name])
    # The sources keep the same room.
    assert (
        settings.llm.context_tokens - settings.llm.answer_tokens
        == base.llm.context_tokens - base.llm.answer_tokens
    )
    assert settings.model_dump(exclude={"llm"}) == base.model_dump(exclude={"llm"})


@pytest.mark.parametrize(
    ("server", "local", "container", "model", "revision"),
    [
        (
            "ollama",
            "http://localhost:11434/v1",
            "http://ollama:11434/v1",
            "qwen3:4b-instruct-2507-q4_K_M",
            None,
        ),
        (
            "vllm",
            "http://localhost:8083/v1",
            "http://vllm-server:8000/v1",
            "Qwen/Qwen3-4B-Instruct-2507",
            "cdbee75f17c01a7cc42f958dc650907174af0554",
        ),
    ],
)
def test_llm_server_chooses_the_url_and_the_model(
    isolated: Path,
    monkeypatch: pytest.MonkeyPatch,
    server: str,
    local: str,
    container: str,
    model: str,
    revision: str | None,
) -> None:
    choice = isolated / "server.yaml"
    choice.write_text(f"llm:\n  server: {server}\n", encoding="utf-8")
    docker = str(REPO_CONFIG.parent / "docker.yaml")
    for files, url in (([], local), ([docker], container)):
        monkeypatch.setenv(
            "CONFIG_FILE", config_files(str(REPO_CONFIG), *files, str(choice))
        )
        llm = Settings().llm
        assert (llm.server, llm.url) == (server, url)
        assert (llm.model, llm.revision) == (model, revision)


@pytest.mark.parametrize(
    ("eval_file", "llm", "message"),
    [
        ("llm-larger.yaml", "server: vllm", "set no model for it"),
        ("llm-thinking.yaml", "server: vllm", "set no model for it"),
        (None, "model: qwen3:4b", "llm.model belongs in the block"),
        (None, "server: openai", "'ollama' or 'vllm'"),
    ],
)
def test_wrong_llm_settings_stop(
    isolated: Path,
    monkeypatch: pytest.MonkeyPatch,
    eval_file: str | None,
    llm: str,
    message: str,
) -> None:
    override = isolated / "override.yaml"
    override.write_text(f"llm:\n  {llm}\n", encoding="utf-8")
    files = [str(REPO_EVAL / eval_file)] if eval_file else []
    monkeypatch.setenv(
        "CONFIG_FILE", config_files(str(REPO_CONFIG), *files, str(override))
    )
    with pytest.raises(ValidationError, match=message):
        Settings()


def test_repository_ollama_config_file_chooses_ollama_over_vllm(
    isolated: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    choice = isolated / "server.yaml"
    choice.write_text("llm:\n  server: vllm\n", encoding="utf-8")
    monkeypatch.setenv(
        "CONFIG_FILE",
        config_files(str(REPO_CONFIG), str(choice), str(REPO_EVAL / "ollama.yaml")),
    )
    llm = Settings().llm
    assert (llm.server, llm.url) == ("ollama", "http://localhost:11434/v1")


def test_llm_settings_of_old_result_files_ran_on_ollama() -> None:
    old = {
        "url": "http://localhost:11434/v1",
        "model": "qwen3:4b-instruct-2507-q4_K_M",
        "temperature": 0,
        "context_tokens": 8192,
        "answer_tokens": 512,
        "timeout_seconds": 600,
    }
    llm = LlmSettings.model_validate(old)
    assert llm.model_dump() == old | {"server": "ollama", "revision": None}


# Each chunking variant of step 17, as conf/eval/<dataset>-<variant>.yaml: the
# one setting it changes.
VARIANTS: dict[str, dict[str, Any]] = {
    "rows": {"tables": "rows"},
    "company": {"context": ["company"]},
    "year": {"context": ["year"]},
    "heading": {"context": ["heading"]},
}
VARIANT_FILES = [
    (dataset, variant)
    for dataset in ("finqa", "tatdqa", "financebench")
    for variant in ("rows", "company", "year")
] + [("financebench", "heading")]


@pytest.mark.parametrize(("dataset", "variant"), VARIANT_FILES)
def test_repository_variant_config_files(
    dataset: str, variant: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    files = [str(REPO_CONFIG), str(REPO_EVAL / f"{dataset}.yaml")]
    monkeypatch.setenv("CONFIG_FILE", config_files(*files))
    base = Settings()
    variant_file = str(REPO_EVAL / f"{dataset}-{variant}.yaml")
    monkeypatch.setenv("CONFIG_FILE", config_files(*files, variant_file))
    settings = Settings()

    assert settings.postgres_db == f"eval_{dataset}_{variant}"
    # One chunking setting differs, and nothing else: the same PDFs and the
    # same Docling output.
    assert settings.chunking == base.chunking.model_copy(update=VARIANTS[variant])
    others = {"postgres_db", "chunking"}
    assert settings.model_dump(exclude=others) == base.model_dump(exclude=others)


def test_every_eval_database_has_its_own_name(monkeypatch: pytest.MonkeyPatch) -> None:
    # The files over config.yaml for each database.
    overlays = [[f"{d}.yaml"] for d in ("finqa", "tatdqa", "financebench")] + [
        [f"{d}.yaml", f"{d}-{v}.yaml"] for d, v in VARIANT_FILES
    ]
    names = []
    for files in overlays:
        paths = [str(REPO_EVAL / name) for name in files]
        monkeypatch.setenv("CONFIG_FILE", config_files(str(REPO_CONFIG), *paths))
        names.append(Settings().postgres_db)
    assert len(set(names)) == len(names) == 13


def test_every_eval_config_file_is_tested() -> None:
    assert sorted(f.stem for f in REPO_EVAL.glob("*.yaml")) == sorted(
        [
            "financebench",
            "finqa",
            "ocr",
            "ollama",
            "tatdqa",
            *(f"llm-{name}" for name in MODELS),
            *(f"{dataset}-{variant}" for dataset, variant in VARIANT_FILES),
        ]
    )
