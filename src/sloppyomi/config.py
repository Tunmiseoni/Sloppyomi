"""Loads settings from a TOML file.

The real `config.toml` is gitignored so local paths never get committed;
`config.example.toml` documents every key.
"""

import os
import secrets
import tomllib
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path("config.toml")
ENV_VAR = "SLOPPYOMI_CONFIG"
TOKEN_ENV_VAR = "SLOPPYOMI_TOKEN"


class ConfigError(Exception):
    pass


@dataclass(frozen=True)
class SuwayomiConfig:
    url: str
    downloads_dir: Path
    local_source_dir: Path


@dataclass(frozen=True)
class ServerConfig:
    host: str
    port: int
    # Shared by the sidecar and its workers. None: generated into data_dir.
    worker_token: str | None
    # Start and supervise a worker process alongside the server.
    local_worker: bool

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


@dataclass(frozen=True)
class Config:
    suwayomi: SuwayomiConfig
    server: ServerConfig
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
    server = data.get("server", {})
    return Config(
        suwayomi=SuwayomiConfig(
            url=sw.get("url", "http://127.0.0.1:4567").rstrip("/"),
            downloads_dir=_path(_require(sw, "downloads_dir", "suwayomi")),
            local_source_dir=_path(_require(sw, "local_source_dir", "suwayomi")),
        ),
        server=ServerConfig(
            host=server.get("host", "127.0.0.1"),
            port=int(server.get("port", 4568)),
            worker_token=server.get("worker_token"),
            local_worker=bool(server.get("local_worker", True)),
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


def worker_token(cfg: Config) -> str:
    """The worker token: $SLOPPYOMI_TOKEN, the config value, or a generated one."""
    if env := os.environ.get(TOKEN_ENV_VAR):
        return env
    if cfg.server.worker_token:
        return cfg.server.worker_token
    path = cfg.data_dir / "worker_token"
    if path.is_file():
        return path.read_text().strip()
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    token = secrets.token_urlsafe(32)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(token)
    return token
