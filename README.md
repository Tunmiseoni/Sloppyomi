# Sloppyomi

Scheduled processing jobs (starting with AI upscaling) for manga downloaded by
[Suwayomi](https://github.com/Suwayomi/Suwayomi-Server). Runs as a sidecar next
to the Suwayomi server; processed series are written into Suwayomi's local
source as separate entries, or replace the downloaded chapters in place, with
the originals kept so they can be restored.

Early development.

## Setup

Requires [uv](https://docs.astral.sh/uv/).

```sh
uv sync
cp config.example.toml config.toml   # then edit the paths
uv run sloppyomi check
```

## Models

Models aren't included. Sloppyomi runs any single-image upscaling model that
[spandrel](https://github.com/chaiNNer-org/spandrel) can load (`.pth` or
`.safetensors`), on Apple Silicon (MPS), NVIDIA (CUDA) or the CPU. Put them
anywhere under `models_dir` from `config.toml`; subfolders are searched, so
release zips can be unpacked as they are.

The starter presets use models from
[MangaJaNai](https://github.com/the-database/MangaJaNai):

| Preset | Pages | Model file |
|---|---|---|
| Manga 2x | grayscale | `2x_MangaJaNai_1200p_V1_ESRGAN_70k.pth` |
| Manga 2x, Webtoon 2x | colour | `2x_IllustrationJaNai_V3detail_FDAT_M_unshuffle_40k_fp16.safetensors` |

Manga 2x sends grayscale pages to MangaJaNai and colour pages (covers, colour
spreads) to IllustrationJaNai, since MangaJaNai turns colour pages grey.
To download both (about 750 MB):

```sh
cd /path/to/models_dir
base=https://github.com/the-database/MangaJaNai/releases/download
for f in 1.0.0/MangaJaNai_V1_ModelsOnly.zip 3.0.0/IllustrationJaNai_V3detail.zip; do
  n=$(basename "$f" .zip)
  curl -fL -o "$n.zip" "$base/$f" && unzip -oq "$n.zip" -d "$n" && rm "$n.zip"
done
```

Other models (from [OpenModelDB](https://openmodeldb.info), for example) can
be chosen per step in the preset editor. The models have their own licenses;
check them before sharing anything you make with them.

On Apple Silicon, `sloppyomi upscale <image> --model <file> --verify` checks a
model's output against the CPU first, since some GPU operations silently return
wrong results on MPS (Sloppyomi patches the one known case, in FDAT models).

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

Instead (or as well), a job can **replace the downloads in place** ("Write to"
in the UI, `--output replace` or `both` on the command line). The processed
pages then show up in the series you already read, keeping its reading
progress, tracking and updates. Before a chapter is replaced, its original is
copied to `data_dir/originals/`, and the job page can restore the originals or
delete them to free the space. Chapters Suwayomi is downloading are left
alone, and later jobs always read the kept originals, so pages are never
processed twice. A replaced chapter holds only its pages (renumbered `001`,
`002`, ... in reading order) and `ComicInfo.xml`, since Suwayomi counts every
file in a chapter folder as a page.

The same jobs can be managed from the command line while `serve` runs:

```sh
uv run sloppyomi series                      # library series with downloads, with ids
uv run sloppyomi job add <id> --preset manga-2x [--chapters 1-10] [--at 01:00] [--output replace]
uv run sloppyomi job list
uv run sloppyomi job show <job id>
uv run sloppyomi job cancel <job id>
uv run sloppyomi job restore <job id>            # put back the originals a job replaced
uv run sloppyomi job delete-originals <job id>   # or delete them once you're happy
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

## License

[MIT](LICENSE). The vendored [htmx](https://htmx.org) files are under htmx's
own license (Zero-Clause BSD).
