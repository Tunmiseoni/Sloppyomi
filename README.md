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

## Usage

```sh
uv run sloppyomi series                      # library series with downloads, with ids
uv run sloppyomi serve                       # server on 127.0.0.1:4568 plus a local worker
uv run sloppyomi job add <id> --preset manga-2x [--chapters 1-10] [--at 01:00]
uv run sloppyomi job list
uv run sloppyomi job show <job id>
uv run sloppyomi job cancel <job id>
```

Each processed series appears in Suwayomi's local source as
`<Title> [<preset name>]`. Chapters already processed with the same settings
are skipped. `sloppyomi presets` prints the starter presets as JSON; copy one
to a file and pass its path to `--preset` to customise it.

Workers talk to the server over HTTP only. `sloppyomi worker --server <url>
--token <token>` runs one elsewhere, but the server currently only listens on
loopback.

## Development

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
