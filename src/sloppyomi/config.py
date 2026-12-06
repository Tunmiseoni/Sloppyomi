"""Loads settings from a TOML file.

The real `config.toml` is gitignored so local paths never get committed;
`config.example.toml` documents every key.
"""

import os
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path("config.toml")
ENV_VAR = "SLOPPYOMI_CONFIG"


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class SuwayomiConfig:
    url: str
    downloads_dir: Path
    local_source_dir: Path


@dataclass(frozen=True)
class Config:
    suwayomi: SuwayomiConfig
    models_dir: Path
    data_dir: Path
    min_free_gb: float


def _path(value: str) -> Path:
    return Path(value).expanduser()


def _require(table: dict, key: str, section: str):
    if key not in table:
        raise ConfigError(f"missing key '{key}' in [{section}]")
    return table[key]


def parse(data: dict) -> Config:
    sw = data.get("suwayomi", {})
    paths = data.get("paths", {})
    jobs = data.get("jobs", {})
    return Config(
        suwayomi=SuwayomiConfig(
            url=sw.get("url", "http://127.0.0.1:4567").rstrip("/"),
            downloads_dir=_path(_require(sw, "downloads_dir", "suwayomi")),
            local_source_dir=_path(_require(sw, "local_source_dir", "suwayomi")),
        ),
        models_dir=_path(_require(paths, "models_dir", "paths")),
        data_dir=_path(paths.get("data_dir", "data")),
        min_free_gb=float(jobs.get("min_free_gb", 10)),
    )


def resolve_path(path: Path | None = None) -> Path:
    if path is not None:
        return path
    if env := os.environ.get(ENV_VAR):
        return Path(env).expanduser()
    return DEFAULT_PATH


def load(path: Path | None = None) -> Config:
    path = resolve_path(path)
    try:
        with path.open("rb") as f:
            data = tomllib.load(f)
    except FileNotFoundError:
        raise ConfigError(
            f"config file not found: {path} (copy config.example.toml to config.toml)"
        ) from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"invalid TOML in {path}: {e}") from None
    return parse(data)
