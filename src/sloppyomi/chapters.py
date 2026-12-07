"""Reads chapters from Suwayomi's download folder (image folders or CBZ).

This is the one module that knows Suwayomi's download layout:
`<downloads>/mangas/<source>/<title>/<scanlator>_<chapter>` as a folder, or the
same path plus `.cbz`. Whether a chapter is downloaded is decided by what is on
disk, not by Suwayomi's `isDownloaded` flag, which can be stale.
"""

import io
import re
import zipfile
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from PIL import Image

from sloppyomi.steps import Page, is_grayscale
from sloppyomi.suwayomi import Chapter, Manga, valid_filename

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".bmp", ".avif"}
COMIC_INFO = "ComicInfo.xml"


def natural_key(name: str) -> list:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", name)]


def is_page(name: str) -> bool:
    path = PurePosixPath(name)
    hidden = any(part.startswith((".", "__MACOSX")) for part in path.parts)
    return not hidden and path.suffix.lower() in IMAGE_EXTENSIONS


@dataclass(frozen=True)
class StoredChapter:
    """A chapter's files on disk: a folder of images or a CBZ."""

    path: Path
    chapter: Chapter | None = None

    @property
    def is_cbz(self) -> bool:
        return self.path.suffix.lower() == ".cbz"

    def page_names(self) -> list[str]:
        if self.is_cbz:
            with zipfile.ZipFile(self.path) as zf:
                names = [n for n in zf.namelist() if not n.endswith("/") and is_page(n)]
        else:
            names = [p.name for p in self.path.iterdir() if p.is_file() and is_page(p.name)]
        return sorted(names, key=natural_key)

    def pages(self) -> Iterator[Page]:
        """Pages in reading order, loaded one at a time."""
        names = self.page_names()
        if self.is_cbz:
            with zipfile.ZipFile(self.path) as zf:
                for name in names:
                    with zf.open(name) as f:
                        yield _page(PurePosixPath(name).stem, f)
        else:
            for name in names:
                yield _page(PurePosixPath(name).stem, self.path / name)

    def read(self, name: str) -> bytes:
        """One page's file contents. `name` must be one of `page_names()`."""
        if name not in self.page_names():
            raise KeyError(name)
        if self.is_cbz:
            with zipfile.ZipFile(self.path) as zf:
                return zf.read(name)
        return (self.path / name).read_bytes()

    def page(self, name: str) -> Page:
        return _page(PurePosixPath(name).stem, io.BytesIO(self.read(name)))

    def page_bytes(self, name: str) -> int:
        if self.is_cbz:
            with zipfile.ZipFile(self.path) as zf:
                return zf.getinfo(name).file_size
        return (self.path / name).stat().st_size

    def comic_info(self) -> bytes | None:
        if self.is_cbz:
            with zipfile.ZipFile(self.path) as zf:
                return zf.read(COMIC_INFO) if COMIC_INFO in zf.namelist() else None
        path = self.path / COMIC_INFO
        return path.read_bytes() if path.is_file() else None

    def size_bytes(self) -> int:
        if self.is_cbz:
            return self.path.stat().st_size
        return sum(p.stat().st_size for p in self.path.iterdir() if p.is_file())


def _page(name: str, source) -> Page:
    with Image.open(source) as image:
        image.load()
    return Page(name=name, image=image, grayscale=is_grayscale(image))


def manga_dir(downloads_dir: Path, manga: Manga) -> Path:
    return downloads_dir / "mangas" / manga.source_dir / manga.title_dir


def _entries(folder: Path) -> dict[str, Path]:
    """Chapter downloads in a series folder, by name (folder name or CBZ stem)."""
    entries: dict[str, Path] = {}
    for path in folder.iterdir():
        if path.name.startswith("."):
            continue
        if path.is_dir():
            entries.setdefault(path.name, path)
        elif path.suffix.lower() == ".cbz":
            entries.setdefault(path.stem, path)
    return entries


def downloaded(downloads_dir: Path, manga: Manga, chapters: list[Chapter]) -> list[StoredChapter]:
    """The chapters (in the given order) whose files are on disk.

    A chapter is found under the name Suwayomi expects, or else under its old
    name if its scanlator changed after downloading ("Unknown_Chapter 5" for
    what is now "Official_Chapter 5", or "Chapter 5" from before a scanlator
    was set). Suwayomi reports those as not downloaded. An old name is used
    only if exactly one folder matches and no other chapter expects that name.
    """
    folder = manga_dir(downloads_dir, manga)
    if not folder.is_dir():
        return []
    entries = _entries(folder)
    expected = {c.dir_name for c in chapters}
    found = []
    for chapter in chapters:
        path = entries.get(chapter.dir_name)
        if path is None:
            name = valid_filename(chapter.name)
            old = [
                n for n in entries if n not in expected and (n == name or n.endswith("_" + name))
            ]
            path = entries[old[0]] if len(old) == 1 else None
        if path is not None:
            stored = StoredChapter(path, chapter)
            if stored.page_names():
                found.append(stored)
    return found
