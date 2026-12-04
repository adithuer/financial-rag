"""Typed settings: non-secret values from conf/config.yaml, secrets from the environment and .env."""

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, SecretStr
from pydantic_settings import (
    BaseSettings,
    InitSettingsSource,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

DEFAULT_CONFIG_FILE = "conf/config.yaml"


class LoggingSettings(BaseModel):
    level: Literal["debug", "info", "warning", "error", "critical"]
    format: Literal["json", "text"]


class DatabaseSettings(BaseModel):
    host: str
    port: int


class LlmSettings(BaseModel):
    model: str


class ParsingSettings(BaseModel):
    ocr: bool


class EmbeddingsSettings(BaseModel):
    url: str
    timeout_seconds: float


class ChunkingSettings(BaseModel):
    text_tokens: int
    max_tokens: int
    tables: Literal["whole", "rows"]


class RetrievalSettings(BaseModel):
    candidates: int
    rrf_k: int
    results: int
    table_tokens: int
    # Only false until step 18 adds the reranker, so true stops at startup.
    reranker: Literal[False]


class Settings(BaseSettings):
    # .env also holds the Docker Compose variables, which the app doesn't use.
    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    logging: LoggingSettings
    database: DatabaseSettings
    llm: LlmSettings
    parsing: ParsingSettings
    embeddings: EmbeddingsSettings
    chunking: ChunkingSettings
    retrieval: RetrievalSettings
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
        # Relative to the current working directory, so run from the project root.
        # Several files are separated like PATH, for example
        # conf/config.yaml:conf/eval/finqa.yaml; later files win key by key.
        names = os.environ.get("CONFIG_FILE", DEFAULT_CONFIG_FILE)
        config_files = [Path(name) for name in names.split(os.pathsep)]
        for config_file in config_files:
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
            YamlConfigSettingsSource(
                settings_cls, yaml_file=config_files, deep_merge=True
            ),
            env_settings,
            dotenv_settings,
        )
