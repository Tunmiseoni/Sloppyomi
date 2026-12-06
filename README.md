# Sloppyomi

Scheduled processing jobs (starting with AI upscaling) for manga downloaded by
[Suwayomi](https://github.com/Suwayomi/Suwayomi-Server). Runs as a sidecar next
to the Suwayomi server; processed series are written into Suwayomi's local
source as separate entries, so originals are never touched.

Early development.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
cp config.example.toml config.toml   # then edit the paths
uv run sloppyomi check
```

## Development

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
