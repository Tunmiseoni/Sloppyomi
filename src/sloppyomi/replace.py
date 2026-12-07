"""Replace in place: processed pages go into the chapter's own Suwayomi download.

This keeps the original entry's reading progress, tracking and updates. The
original is never overwritten without a backup: it is copied into
`<data_dir>/originals/<chapter id>/` first, and can be restored from there.

Suwayomi lists every file in a chapter folder (or CBZ) as a page, sorted by
file name, so a replacement holds nothing but pages, renamed 001, 002, ... to
sort in reading order, plus `ComicInfo.xml`. All other state lives in
Sloppyomi's database. After a swap, `fetchChapterPages` makes Suwayomi re-read
the chapter and take the new page count (webtoon pages split in two add pages).

Each replaced chapter has a record with a fingerprint (page names and sizes)
of what was written. While the download matches it, the download holds
Sloppyomi's pages and later jobs read the backed-up original instead. If
Suwayomi re-downloads the chapter, the fingerprint no longer matches, and the
download counts as an original again.
"""

import hashlib
import logging
import os
import secrets
import shutil
import zipfile
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath

from sloppyomi import chapters, suwayomi
from sloppyomi.chapters import COMIC_INFO, StoredChapter
from sloppyomi.jobs import Lease, Replacement, Store

log = logging.getLogger("sloppyomi.replace")

# Files that operating systems drop into folders. Suwayomi would count them
# as pages, so they are left out when an original is restored.
JUNK = {".DS_Store", "Thumbs.db", "desktop.ini"}


class ReplaceError(Exception):
    pass


def fingerprint(path: Path) -> str:
    """Page names and sizes of a chapter folder or CBZ (empty string if missing)."""
    if not path.exists():
        return ""
    stored = StoredChapter(path)
    listing = "\n".join(f"{n}\t{stored.page_bytes(n)}" for n in stored.page_names())
    return hashlib.sha256(listing.encode()).hexdigest()[:16]


def backup_root(data_dir: Path) -> Path:
    return data_dir / "originals"


@dataclass(frozen=True)
class Download:
    """A downloaded chapter, and where its original pages are."""

    stored: StoredChapter  # the original pages: the download itself, or its backup
    path: Path  # the download in Suwayomi's folder
    replaced_with: str | None = None  # settings hash, if the download holds processed pages


def originals(store: Store, on_disk: list[StoredChapter]) -> list[Download]:
    """Each downloaded chapter with its original pages.

    Chapters replaced in place whose originals were deleted are left out:
    processing them again would process processed pages.
    """
    found = []
    for stored in on_disk:
        record = store.replacement(stored.chapter.id)
        if record is None or fingerprint(stored.path) != record.fingerprint:
            found.append(Download(stored, stored.path))
        elif record.backup_path and Path(record.backup_path).exists():
            backup = StoredChapter(Path(record.backup_path), stored.chapter)
            found.append(Download(backup, stored.path, record.settings_hash))
    return found


def _check_not_downloading(client: suwayomi.Client, chapter_id: int) -> None:
    if chapter_id in client.downloading():
        raise ReplaceError("Suwayomi is downloading this chapter")


def _write_pages(cbz: Path, dest: Path, as_cbz: bool) -> None:
    """The pages of an output CBZ, renumbered in reading order, plus ComicInfo.xml."""
    with zipfile.ZipFile(cbz) as zf:
        names = sorted((n for n in zf.namelist() if chapters.is_page(n)), key=chapters.natural_key)
        width = max(3, len(str(len(names))))
        files = [
            (f"{i:0{width}d}{PurePosixPath(n).suffix.lower()}", n) for i, n in enumerate(names, 1)
        ]
        if COMIC_INFO in zf.namelist():
            files.append((COMIC_INFO, COMIC_INFO))
        if as_cbz:
            with zipfile.ZipFile(dest, "w", zipfile.ZIP_STORED) as out:
                for new, old in files:
                    out.writestr(new, zf.read(old))
        else:
            dest.mkdir()
            for new, old in files:
                (dest / new).write_bytes(zf.read(old))


def _copy(src: Path, dest: Path, skip: set[str] = frozenset()) -> None:
    if src.is_dir():
        shutil.copytree(src, dest, ignore=lambda _, names: [n for n in names if n in skip])
    else:
        shutil.copy2(src, dest)


def _remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def _swap(staged: Path, target: Path) -> None:
    """Put `staged` at `target`, removing whatever was there. Both are in one folder,
    so each step is a rename; the old content is deleted only after the swap."""
    old = target.with_name(f".sloppyomi-old-{secrets.token_hex(4)}")
    if target.exists():
        os.replace(target, old)
    os.replace(staged, target)
    _remove(old)


def _refresh(client: suwayomi.Client, chapter_id: int) -> None:
    try:
        client.fetch_chapter_pages(chapter_id)
    except suwayomi.SuwayomiError as e:
        # Suwayomi re-reads the chapter when it is next opened anyway.
        log.warning("chapter %s replaced, but Suwayomi did not re-read it: %s", chapter_id, e)


def apply(
    data_dir: Path,
    store: Store,
    client: suwayomi.Client,
    lease: Lease,
    cbz: Path,
) -> None:
    """Replace a leased chapter's download with the pages of `cbz`."""
    target = Path(lease.target_path)
    if not target.exists():
        raise ReplaceError("the download is gone")
    if fingerprint(target) != lease.target_fingerprint:
        raise ReplaceError("the download changed after the job was planned")
    _check_not_downloading(client, lease.chapter_id)

    record = store.replacement(lease.chapter_id)
    folder = backup_root(data_dir) / str(lease.chapter_id)
    if record is None and folder.exists():
        # Left by an interrupted replacement; it may be the only original.
        raise ReplaceError(f"an unrecorded backup is in the way: {folder}")
    staged = target.with_name(f".sloppyomi-new-{secrets.token_hex(4)}{target.suffix}")
    try:
        _write_pages(cbz, staged, as_cbz=StoredChapter(target).is_cbz)
        if record and record.fingerprint == lease.target_fingerprint:
            # The download holds earlier processed pages; the backup is the original.
            if not (record.backup_path and Path(record.backup_path).exists()):
                raise ReplaceError("the original was deleted; this would reprocess processed pages")
            backup = Path(record.backup_path)
            backup_bytes = record.backup_bytes
        else:
            # Any backup here belongs to a download Suwayomi has since replaced.
            _remove(folder)
            folder.mkdir(parents=True)
            backup = folder / target.name
            _copy(target, backup)
            if fingerprint(backup) != lease.target_fingerprint:
                raise ReplaceError("the backup copy of the original does not match it")
            backup_bytes = StoredChapter(backup).size_bytes()
        _swap(staged, target)
    except BaseException:
        _remove(staged)
        raise
    store.save_replacement(
        Replacement(
            chapter_id=lease.chapter_id,
            manga_id=lease.manga_id,
            job_id=lease.job_id,
            name=lease.chapter_name,
            target_path=str(target),
            backup_path=str(backup),
            backup_bytes=backup_bytes,
            settings_hash=lease.settings_hash,
            fingerprint=fingerprint(target),
            replaced_at=store.clock(),
        )
    )
    _refresh(client, lease.chapter_id)


def restore(store: Store, client: suwayomi.Client, record: Replacement) -> None:
    """Put a replaced chapter's original back, and delete the backup."""
    target = Path(record.target_path)
    backup = Path(record.backup_path) if record.backup_path else None
    if backup is None or not backup.exists():
        raise ReplaceError("the original was deleted")
    if target.exists() and fingerprint(target) != record.fingerprint:
        raise ReplaceError(f"the download changed after it was replaced; original kept in {backup}")
    _check_not_downloading(client, record.chapter_id)

    target.parent.mkdir(parents=True, exist_ok=True)
    staged = target.with_name(f".sloppyomi-restore-{secrets.token_hex(4)}{target.suffix}")
    try:
        _copy(backup, staged, skip=JUNK)
        _swap(staged, target)
    except BaseException:
        _remove(staged)
        raise
    store.delete_replacement(record.chapter_id)
    shutil.rmtree(backup.parent, ignore_errors=True)
    _refresh(client, record.chapter_id)


def delete_original(store: Store, record: Replacement) -> None:
    """Delete a replaced chapter's backed-up original. It can't be restored after this."""
    if record.backup_path:
        shutil.rmtree(Path(record.backup_path).parent, ignore_errors=True)
    store.forget_backup(record.chapter_id)


@dataclass
class Outcome:
    done: int = 0
    errors: list[str] = field(default_factory=list)


def restore_job(store: Store, client: suwayomi.Client, job_id: int) -> Outcome:
    """Restore every chapter this job (last) replaced. Errors are per chapter."""
    outcome = Outcome()
    for record in store.replacements(job_id=job_id):
        try:
            restore(store, client, record)
            outcome.done += 1
        except (ReplaceError, OSError, suwayomi.SuwayomiError) as e:
            outcome.errors.append(f"{record.name}: {e}")
    return outcome


def delete_job_originals(store: Store, job_id: int) -> Outcome:
    outcome = Outcome()
    for record in store.replacements(job_id=job_id):
        if record.backup_path:
            delete_original(store, record)
            outcome.done += 1
    return outcome
