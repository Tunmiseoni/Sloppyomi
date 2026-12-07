"""Writes processed series into Suwayomi's local source.

Each processed series is its own entry, `<Title> [<preset name>]`, holding:
- `ComicInfo.xml`, which the local source reads for the title, author,
  description, genres and status (its <Series> sets the entry's title);
- `cover.<ext>`, copied from the original series;
- one CBZ per chapter, named `Ch. <number> - <name>.cbz`, because the local
  source parses chapter numbers from file names and prefers a `ch.` prefix.
"""

import os
from collections import Counter
from pathlib import Path
from xml.etree import ElementTree as ET

from sloppyomi.suwayomi import Chapter, Manga, valid_filename

COVER_EXTENSIONS = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}

# Suwayomi's MangaStatus enum -> ComicInfo PublishingStatusTachiyomi values.
_STATUS = {
    "ONGOING": "Ongoing",
    "COMPLETED": "Completed",
    "LICENSED": "Licensed",
    "PUBLISHING_FINISHED": "Publishing finished",
    "CANCELLED": "Cancelled",
    "ON_HIATUS": "On hiatus",
}
_TY_NS = "http://www.w3.org/2001/XMLSchema"


def entry_title(manga: Manga, preset_name: str) -> str:
    return f"{manga.title} [{preset_name}]"


def entry_dir(local_dir: Path, manga: Manga, preset_name: str) -> Path:
    return local_dir / valid_filename(entry_title(manga, preset_name))


def _number(n: float) -> str:
    return str(int(n)) if n == int(n) else str(n)


def chapter_file_names(chapters: list[Chapter]) -> dict[int, str]:
    """CBZ file name for each chapter id; adds the scanlator to tell duplicates apart."""

    def base(c: Chapter) -> str:
        return f"Ch. {_number(c.number)} - {c.name}" if c.number >= 0 else c.name

    counts = Counter(base(c) for c in chapters)
    names = {}
    for c in chapters:
        name = base(c)
        if counts[name] > 1:
            name = f"{name} ({c.scanlator or c.id})"
        names[c.id] = valid_filename(name) + ".cbz"
    return names


def comic_info_xml(manga: Manga, preset_name: str) -> bytes:
    ET.register_namespace("ty", _TY_NS)
    root = ET.Element("ComicInfo")
    fields = {
        "Series": entry_title(manga, preset_name),
        "Summary": manga.description,
        "Writer": manga.author,
        "Penciller": manga.artist,
        "Genre": ", ".join(manga.genre) or None,
    }
    for tag, value in fields.items():
        if value:
            ET.SubElement(root, tag).text = value
    if manga.status in _STATUS:
        ET.SubElement(root, f"{{{_TY_NS}}}PublishingStatusTachiyomi").text = _STATUS[manga.status]
    ET.indent(root)
    return ET.tostring(root, encoding="utf-8", xml_declaration=True)


def _write_atomic(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".part")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def write_series(
    local_dir: Path,
    manga: Manga,
    preset_name: str,
    cover: tuple[bytes, str] | None = None,
) -> Path:
    """Create or refresh the entry's folder, metadata and cover. Returns the folder."""
    folder = entry_dir(local_dir, manga, preset_name)
    folder.mkdir(parents=True, exist_ok=True)
    _write_atomic(folder / "ComicInfo.xml", comic_info_xml(manga, preset_name))
    if cover:
        data, media_type = cover
        ext = COVER_EXTENSIONS.get(media_type)
        if ext:
            for old in folder.glob("cover.*"):
                if old.suffix != ext:
                    old.unlink()
            _write_atomic(folder / f"cover{ext}", data)
    return folder
