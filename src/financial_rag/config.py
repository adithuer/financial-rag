"""Typed settings, loaded from the environment, .env and conf/config.yaml."""

import os
from pathlib import Path
from typing import Literal

from pydantic import BaseModel
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
    YamlConfigSettingsSource,
)

DEFAULT_CONFIG_FILE = "conf/config.yaml"


class LoggingSettings(BaseModel):
    level: Literal["debug", "info", "warning", "error", "critical"]
    format: Literal["json", "text"]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_nested_delimiter="__")

    logging: LoggingSettings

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
        config_file = Path(os.environ.get("CONFIG_FILE", DEFAULT_CONFIG_FILE))
        if not config_file.is_file():
            raise FileNotFoundError(
                f"Config file not found: {config_file.resolve()}. "
                "Run from the project root or set CONFIG_FILE."
            )
        # Earlier sources win: environment, then .env, then config.yaml.
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(settings_cls, yaml_file=config_file),
        )
