from pathlib import Path

import pytest

from sloppyomi import config
from sloppyomi.cli import main

EXAMPLE = Path(__file__).parent.parent / "config.example.toml"


def test_example_config_parses():
    cfg = config.load(EXAMPLE)
    assert cfg.suwayomi.url == "http://127.0.0.1:4567"
    assert not str(cfg.models_dir).startswith("~")
    assert cfg.min_free_gb == 10


def test_defaults_and_trailing_slash():
    cfg = config.parse(
        {
            "suwayomi": {"url": "http://host:4567/", "downloads_dir": "d", "local_source_dir": "l"},
            "paths": {"models_dir": "m"},
        }
    )
    assert cfg.suwayomi.url == "http://host:4567"
    assert cfg.data_dir == Path("data")


def test_missing_key():
    with pytest.raises(config.ConfigError, match="downloads_dir"):
        config.parse({"suwayomi": {"local_source_dir": "l"}, "paths": {"models_dir": "m"}})


def test_missing_file(tmp_path):
    with pytest.raises(config.ConfigError, match="not found"):
        config.load(tmp_path / "nope.toml")


def test_env_var(tmp_path, monkeypatch):
    path = tmp_path / "c.toml"
    path.write_text(EXAMPLE.read_text())
    monkeypatch.setenv(config.ENV_VAR, str(path))
    assert config.resolve_path() == path


def test_check_command(tmp_path, capsys):
    for name in ("dl", "local", "models"):
        (tmp_path / name).mkdir()
    path = tmp_path / "c.toml"
    path.write_text(
        f'[suwayomi]\ndownloads_dir = "{tmp_path / "dl"}"\n'
        f'local_source_dir = "{tmp_path / "local"}"\n'
        f'[paths]\nmodels_dir = "{tmp_path / "models"}"\n'
    )
    assert main(["--config", str(path), "check"]) == 0
    (tmp_path / "models").rmdir()
    assert main(["--config", str(path), "check"]) == 1
    assert "MISSING" in capsys.readouterr().out
