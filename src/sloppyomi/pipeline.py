"""Presets and running a preset over a chapter's pages.

A preset is a named, linear list of steps ending in `encode`. Running one over
a chapter writes the encoded pages to a temporary folder, zips them into a
`.cbz.part` file and renames it into place only when complete, so a partial
chapter never appears.
"""

import hashlib
import json
import os
import tempfile
import zipfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from sloppyomi.chapters import natural_key
from sloppyomi.steps import AnyStep, Encode, Page, Route, Upscale, Upscaler, encode, run_step

# Output CBZs carry their settings hash in the zip comment, so finished
# chapters can be recognised without the database.
_COMMENT_PREFIX = b"sloppyomi settings="

# Starter preset models, from github.com/the-database/MangaJaNai releases.
MANGAJANAI_2X = "2x_MangaJaNai_1200p_V1_ESRGAN_70k.pth"
ILLUSTRATIONJANAI_2X = "2x_IllustrationJaNai_V3detail_FDAT_M_unshuffle_40k_fp16.safetensors"


class Preset(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1)
    steps: list[AnyStep]

    @model_validator(mode="after")
    def _encode_last(self):
        kinds = [type(s) for s in self.steps]
        if not kinds or kinds[-1] is not Encode or kinds.count(Encode) != 1:
            raise ValueError("a preset needs exactly one encode step, and it must be last")
        return self

    @property
    def encode_step(self) -> Encode:
        return self.steps[-1]

    def model_names(self) -> list[str]:
        """Every model the preset can use, including inside route steps."""
        names: list[str] = []

        def walk(steps):
            for step in steps:
                if isinstance(step, Upscale) and step.model not in names:
                    names.append(step.model)
                elif isinstance(step, Route):
                    walk(step.grayscale)
                    walk(step.colour)

        walk(self.steps)
        return names

    def settings_hash(self) -> str:
        """Hash of the steps' settings (not the name), to tell whether output is stale."""
        steps = [s.model_dump(mode="json") for s in self.steps]
        canonical = json.dumps(steps, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]


STARTER_PRESETS = {
    "manga-2x": Preset.model_validate(
        {
            "name": "Manga 2x",
            "steps": [
                {
                    "type": "route",
                    "grayscale": [{"type": "upscale", "model": MANGAJANAI_2X}],
                    "colour": [
                        {
                            "type": "upscale",
                            "model": ILLUSTRATIONJANAI_2X,
                        }
                    ],
                },
                {"type": "encode", "format": "webp", "quality": 90},
            ],
        }
    ),
    "webtoon-2x": Preset.model_validate(
        {
            "name": "Webtoon 2x",
            "steps": [
                {
                    "type": "upscale",
                    "model": ILLUSTRATIONJANAI_2X,
                },
                {"type": "encode", "format": "webp", "quality": 90},
            ],
        }
    ),
}


def load_preset(name_or_path: str) -> Preset:
    """A starter preset by key, or a preset JSON file."""
    if name_or_path in STARTER_PRESETS:
        return STARTER_PRESETS[name_or_path]
    path = Path(name_or_path)
    if not path.is_file():
        known = ", ".join(STARTER_PRESETS)
        raise ValueError(f"unknown preset '{name_or_path}' (starter presets: {known})")
    return Preset.model_validate_json(path.read_text())


def run_pages(
    preset: Preset, pages: Iterable[Page], upscaler: Upscaler
) -> Iterator[tuple[Page, list]]:
    """Run each page through the preset, yielding it with its encoded files."""
    for page in pages:
        result = page
        for step in preset.steps[:-1]:
            result = run_step(step, result, upscaler)
        yield page, encode(preset.encode_step, result)


def run_chapter(
    preset: Preset,
    pages: Iterable[Page],
    output: Path,
    upscaler: Upscaler,
    work_dir: Path | None = None,
    extra_files: dict[str, bytes] | None = None,
    settings_hash: str | None = None,
    on_page: Callable[[int, Page], None] | None = None,
) -> Path:
    """Process a chapter's pages into `output` (a .cbz), atomically.

    `extra_files` (e.g. ComicInfo.xml) are added to the CBZ unchanged.
    """
    output.parent.mkdir(parents=True, exist_ok=True)
    if work_dir:
        work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work_dir, prefix="chapter-") as tmp:
        tmp_dir = Path(tmp)
        names: set[str] = set()
        for i, (page, files) in enumerate(run_pages(preset, pages, upscaler)):
            for f in files:
                if f.name in names:
                    raise ValueError(f"two pages would both be written as {f.name}")
                names.add(f.name)
                (tmp_dir / f.name).write_bytes(f.data)
            if on_page:
                on_page(i, page)

        part = output.with_name(output.name + ".part")
        with zipfile.ZipFile(part, "w", zipfile.ZIP_STORED) as zf:
            # Images are already compressed; storing keeps the CBZ fast to read.
            for name in sorted(names, key=natural_key):
                zf.write(tmp_dir / name, name)
            for name, data in (extra_files or {}).items():
                zf.writestr(name, data)
            if settings_hash:
                zf.comment = _COMMENT_PREFIX + settings_hash.encode()
        os.replace(part, output)
    return output


def output_settings_hash(path: Path) -> str | None:
    """The settings hash stamped into an output CBZ, if any."""
    try:
        with zipfile.ZipFile(path) as zf:
            comment = zf.comment
    except OSError, zipfile.BadZipFile:
        return None
    if comment.startswith(_COMMENT_PREFIX):
        return comment[len(_COMMENT_PREFIX) :].decode()
    return None
