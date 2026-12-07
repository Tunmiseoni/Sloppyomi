"""Presets and running a preset over a chapter's pages.

A preset is a named, linear list of steps ending in `encode`. Running one over
a chapter writes the encoded pages to a temporary folder, zips them into a
`.cbz.part` file and renames it into place only when complete, so a partial
chapter never appears.
"""

import hashlib
import json
import os
import re
import tempfile
import zipfile
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, model_validator

from sloppyomi.steps import AnyStep, Encode, Page, Upscaler, encode, is_grayscale, run_step

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".avif"}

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


def _natural_key(name: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def folder_pages(folder: Path) -> list[Path]:
    """Image files in a chapter folder, in reading order."""
    files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS]
    return sorted(files, key=lambda p: _natural_key(p.name))


def load_page(path: Path) -> Page:
    image = Image.open(path)
    image.load()
    return Page(name=path.stem, image=image, grayscale=is_grayscale(image))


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
    pages: Iterable[Path],
    output: Path,
    upscaler: Upscaler,
    work_dir: Path | None = None,
    on_page: Callable[[int, Page], None] | None = None,
) -> Path:
    """Process a chapter's pages into `output` (a .cbz), atomically."""
    output.parent.mkdir(parents=True, exist_ok=True)
    if work_dir:
        work_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work_dir, prefix="chapter-") as tmp:
        tmp_dir = Path(tmp)
        names: set[str] = set()
        loaded = (load_page(p) for p in pages)
        for i, (page, files) in enumerate(run_pages(preset, loaded, upscaler)):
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
            for name in sorted(names, key=_natural_key):
                zf.write(tmp_dir / name, name)
        os.replace(part, output)
    return output
