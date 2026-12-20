"""Typed settings: non-secret values from conf/config.yaml, secrets from the environment and .env."""

import os
from collections.abc import Sequence
from contextvars import ContextVar
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, Field, SecretStr, model_validator
from pydantic_settings import (
    BaseSettings,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

DEFAULT_CONFIG_FILE = "conf/config.yaml"
# The files load_settings gives the one Settings it creates; None: CONFIG_FILE's.
_FILES: ContextVar[Sequence[Path] | None] = ContextVar("config_files", default=None)


def config_files() -> list[Path]:
    """The config files CONFIG_FILE names, or conf/config.yaml without it.

    Relative to the current working directory, so run from the project root.
    Several files are separated like PATH, for example
    conf/config.yaml:conf/eval/finqa.yaml; later files win key by key.
    """
    names = os.environ.get("CONFIG_FILE", DEFAULT_CONFIG_FILE)
    return [Path(name) for name in names.split(os.pathsep)]


class LoggingSettings(BaseModel):
    level: Literal["debug", "info", "warning", "error", "critical"]
    format: Literal["json", "text"]


class DatabaseSettings(BaseModel):
    host: str
    port: int


class LlmSettings(BaseModel):
    """The chosen server's url, model and revision, and the settings both
    servers share. Result files store it in this form."""

    # Result files from before this setting have no server: they ran on Ollama.
    server: Literal["ollama", "vllm"] = "ollama"
    url: str
    model: str
    # The model's commit on Hugging Face; None for Ollama, which has none.
    revision: str | None = None
    temperature: float
    context_tokens: int
    answer_tokens: int
    timeout_seconds: float

    @model_validator(mode="before")
    @classmethod
    def _chosen_server(cls, data: Any) -> Any:
        """The config files' blocks ollama and vllm replaced by the values of
        the one that server names."""
        if not isinstance(data, dict) or not {"ollama", "vllm"} & data.keys():
            return data
        if ignored := {"url", "model", "revision"} & data.keys():
            raise ValueError(
                f"llm.{min(ignored)} belongs in the block llm.ollama or llm.vllm"
            )
        if "server" not in data:
            raise ValueError("llm.server is missing: ollama or vllm")
        server = data["server"]
        shared = {k: v for k, v in data.items() if k not in ("ollama", "vllm")}
        if server not in ("ollama", "vllm"):
            # The field's own check names the allowed values.
            return shared
        if not data.get(server):
            raise ValueError(
                f"llm.server is {server}, but these config files set no model for it"
            )
        return shared | data[server]


class ParsingSettings(BaseModel):
    ocr: bool


class EmbeddingsSettings(BaseModel):
    url: str
    timeout_seconds: float


class RerankerSettings(BaseModel):
    url: str
    timeout_seconds: float


def _each_once[T](items: list[T]) -> list[T]:
    if len(set(items)) < len(items):
        raise ValueError("a value is listed more than once")
    return items


# What the chunker can write above each chunk's text.
ContextField = Literal["company", "year", "heading"]


class ChunkingSettings(BaseModel):
    text_tokens: int
    max_tokens: int
    tables: Literal["whole", "rows"]
    context: Annotated[list[ContextField], AfterValidator(_each_once)]


# The two searches whose results are merged: BM25 and vectors.
Search = Literal["keyword", "vector"]
# How keyword search ranks: pg_textsearch's BM25, or Postgres's own ts_rank_cd.
KeywordRanking = Literal["bm25", "ts_rank_cd"]


class RetrievalSettings(BaseModel):
    candidates: int
    rrf_k: int
    results: int
    searches: Annotated[list[Search], Field(min_length=1), AfterValidator(_each_once)]
    keyword_ranking: KeywordRanking
    # The searches that get the question without its companies' names.
    names_removed_from: Annotated[list[Search], AfterValidator(_each_once)]
    # True: a table takes one place and comes back whole if it fits
    # table_tokens. False: each part or row is a result of its own.
    whole_tables: bool
    table_tokens: int
    # True: the reranker reorders the first rerank_candidates results.
    reranker: bool
    rerank_candidates: int


class ApiSettings(BaseModel):
    host: str
    port: int


class Settings(BaseSettings):
    # .env also holds the Docker Compose variables, which the app doesn't use.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    logging: LoggingSettings
    database: DatabaseSettings
    llm: LlmSettings
    parsing: ParsingSettings
    embeddings: EmbeddingsSettings
    reranker: RerankerSettings
    chunking: ChunkingSettings
    retrieval: RetrievalSettings
    api: ApiSettings
    # Stored document paths are relative to it. Not checked here, so commands
    # that don't read the archive also run where the folder doesn't exist.
    archive_root: Path
    # Docling's model weights, which `make models` downloads. Not checked here
    # either: only parsing needs them.
    docling_models: Path
    # Docling's output per PDF; created on the first write.
    parsed_root: Path
    # Public benchmark data, one folder per dataset; created by the download.
    benchmarks_root: Path
    # Evaluation reports; created on the first write.
    eval_root: Path
    # Only `benchmarks sec-download` needs it: the SEC asks for a name and an email
    # address in the User-Agent of every request.
    sec_user_agent: str | None = None
    # Only `api` needs it: the bearer token every route but /health requires.
    api_key: SecretStr | None = None
    # The same variables Compose uses to create the database, so each is set once.
    postgres_user: str
    postgres_password: SecretStr
    postgres_db: str

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        files = _FILES.get() or config_files()
        for config_file in files:
            if not config_file.is_file():
                raise FileNotFoundError(
                    f"Config file not found: {config_file.resolve()}. "
                    "Run from the project root or set CONFIG_FILE."
                )
        # The only override of config.yaml: LOGGING_LEVEL from the shell environment.
        level = os.environ.get("LOGGING_LEVEL")
        logging_level = InitSettingsSource(
            settings_cls, init_kwargs={"logging": {"level": level}} if level else {}
        )
        # Earlier sources win. config.yaml comes before the environment and .env,
        # so they only supply what it doesn't contain: the secrets.
        return (
            init_settings,
            logging_level,
            YamlConfigSettingsSource(settings_cls, yaml_file=files, deep_merge=True),
            env_settings,
            dotenv_settings,
        )


def load_settings(files: Sequence[Path]) -> Settings:
    """Settings from these config files instead of CONFIG_FILE's, such as a
    benchmark's variant database next to its own; the environment stays as it
    is."""
    token = _FILES.set(files)
    try:
        return Settings()
    finally:
        _FILES.reset(token)
