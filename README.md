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
uv run sloppyomi serve                       # web UI on http://127.0.0.1:4568 plus a local worker
```

In the web UI, pick a series, choose a preset and preview it on a few sample
pages: the preview shows each page before and after, and estimates the output
size and run time for the whole series. Start the job from there, now or at a
set time, and follow it on the Jobs page. Presets are edited under Presets;
the two starter presets can be copied but not changed.

Each processed series appears in Suwayomi's local source as
`<Title> [<preset name>]`. Chapters already processed with the same settings
are skipped.

The same jobs can be managed from the command line while `serve` runs:

```sh
uv run sloppyomi series                      # library series with downloads, with ids
uv run sloppyomi job add <id> --preset manga-2x [--chapters 1-10] [--at 01:00]
uv run sloppyomi job list
uv run sloppyomi job show <job id>
uv run sloppyomi job cancel <job id>
```

`--preset` takes a starter preset key, the name of a preset saved in the UI,
or a preset JSON file (`sloppyomi presets` prints the starters as JSON).

Workers talk to the server over HTTP only. `sloppyomi worker --server <url>
--token <token>` runs one elsewhere, but the server currently only listens on
loopback.

## Development

```sh
uv run pytest
uv run ruff check . && uv run ruff format --check .
```
