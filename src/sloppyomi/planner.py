"""Turns "this preset over this series" into a job, and checks it will fit on disk."""

import datetime as dt
import hashlib
import random
import secrets
import shutil
import statistics
from dataclasses import dataclass
from pathlib import Path

from sloppyomi import chapters, local, pipeline, replace, suwayomi, upscale
from sloppyomi.config import Config
from sloppyomi.jobs import ChapterPlan, Store

# Output/input size ratio assumed until a preset has finished a few chapters
# (2x WebP q90 measured ~3.7x on 800x1000 JPEG pages).
DEFAULT_OUTPUT_RATIO = 4.0

# Where a job's results go: a new local-source entry, the chapters' own
# downloads (originals backed up; see replace.py), or both.
OUTPUT_MODES = ("entry", "replace", "both")


class PlanError(Exception):
    pass


def sha256_file(path: Path, store: Store | None = None) -> str:
    if store and (cached := store.cached_hash(path)):
        return cached
    h = hashlib.sha256()
    with path.open("rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    digest = h.hexdigest()
    if store:
        store.store_hash(path, digest)
    return digest


def model_hashes(preset: pipeline.Preset, models_dir: Path, store: Store | None = None) -> dict:
    hashes = {}
    for name in preset.model_names():
        try:
            path = upscale.find_model(name, models_dir)
        except FileNotFoundError as e:
            raise PlanError(str(e)) from None
        hashes[name] = sha256_file(path, store)
    return hashes


def parse_range(text: str | None) -> tuple[float, float]:
    """A chapter number or range ("5", "1-10", "2.5-3"); empty means all."""
    if not text:
        return float("-inf"), float("inf")
    low, _, high = text.partition("-")
    try:
        return float(low), float(high) if high else float(low)
    except ValueError:
        raise PlanError(f"bad chapter range '{text}'") from None


def parse_start(text: str | None, now: dt.datetime | None = None) -> float | None:
    """'01:00' (next occurrence) or an ISO date-time, as a Unix timestamp."""
    if not text:
        return None
    now = now or dt.datetime.now().astimezone()
    try:
        t = dt.time.fromisoformat(text)
    except ValueError:
        try:
            when = dt.datetime.fromisoformat(text)
        except ValueError:
            raise PlanError(f"start time '{text}' is not HH:MM or an ISO date-time") from None
        if when.tzinfo is None:
            when = when.astimezone()
        return when.timestamp()
    when = now.replace(hour=t.hour, minute=t.minute, second=0, microsecond=0)
    if when <= now:
        when += dt.timedelta(days=1)
    return when.timestamp()


@dataclass(frozen=True)
class SpaceCheck:
    free_bytes: int
    needed_bytes: int
    min_free_bytes: int

    @property
    def ok(self) -> bool:
        return self.free_bytes - self.needed_bytes >= self.min_free_bytes

    def __str__(self) -> str:
        gb = 1024**3
        return (
            f"{self.free_bytes / gb:.1f} GB free, about {self.needed_bytes / gb:.1f} GB needed, "
            f"keeping {self.min_free_bytes / gb:.0f} GB free"
        )


def low_disk(cfg: Config) -> str | None:
    """Why work must pause for disk space, or None if there is enough."""
    free = shutil.disk_usage(cfg.suwayomi.local_source_dir).free
    if free < cfg.min_free_gb * 1024**3:
        return f"low disk space: {free / 1024**3:.1f} GB free, minimum {cfg.min_free_gb:g} GB"
    return None


def check_space(cfg: Config, store: Store, extra_bytes: int, ratio: float) -> SpaceCheck:
    """Free space after this job and every queued one, against the configured minimum."""
    free = shutil.disk_usage(cfg.suwayomi.local_source_dir).free
    queued = store.pending_bytes() * DEFAULT_OUTPUT_RATIO
    return SpaceCheck(free, int(extra_bytes * ratio + queued), int(cfg.min_free_gb * 1024**3))


def create_job(
    cfg: Config,
    store: Store,
    client: suwayomi.Client,
    manga_id: int,
    preset: pipeline.Preset,
    low: float = float("-inf"),
    high: float = float("inf"),
    start_at: float | None = None,
    output_mode: str = "entry",
) -> tuple[int, list[ChapterPlan]]:
    """Plan and queue a job. Writes the entry's metadata and cover straight away.

    Chapters are always read from their original pages, so a chapter already
    replaced in place is processed from its backup, never processed twice.
    """
    if output_mode not in OUTPUT_MODES:
        raise PlanError(f"output must be one of {', '.join(OUTPUT_MODES)}")
    to_entry, in_place = output_mode != "replace", output_mode != "entry"
    manga = client.manga(manga_id)
    chapter_list = client.chapters(manga_id)
    on_disk = chapters.downloaded(cfg.suwayomi.downloads_dir, manga, chapter_list)
    selected = [
        d for d in replace.originals(store, on_disk) if low <= d.stored.chapter.number <= high
    ]
    if not selected:
        raise PlanError(f"{manga.title}: no downloaded chapters in that range")
    if in_place and (busy := client.downloading() & {d.stored.chapter.id for d in selected}):
        names = [d.stored.chapter.name for d in selected if d.stored.chapter.id in busy]
        raise PlanError(f"Suwayomi is downloading {', '.join(names)}; try again when it is done")

    settings_hash = preset.settings_hash()
    models = model_hashes(preset, cfg.models_dir, store)
    folder = local.entry_dir(cfg.suwayomi.local_source_dir, manga, preset.name)
    names = local.chapter_file_names(chapter_list)

    plans = []
    for d in selected:
        stored = d.stored
        output = folder / names[stored.chapter.id]
        entry_done = not to_entry or (
            output.is_file() and pipeline.output_settings_hash(output) == settings_hash
        )
        replace_done = not in_place or d.replaced_with == settings_hash
        plans.append(
            ChapterPlan(
                chapter_id=stored.chapter.id,
                name=stored.chapter.name,
                number=stored.chapter.number,
                source_path=str(stored.path),
                output_path=str(output) if to_entry else "",
                pages=len(stored.page_names()),
                source_bytes=stored.size_bytes(),
                skip=entry_done and replace_done,
                target_path=str(d.path) if in_place else None,
                target_fingerprint=replace.fingerprint(d.path) if in_place else None,
            )
        )

    # Replacing writes about as much as a new entry: the processed pages, plus
    # a backup the size of the download it replaces.
    todo = sum(p.source_bytes for p in plans if not p.skip)
    ratio = store.output_ratio(settings_hash) or DEFAULT_OUTPUT_RATIO
    space = check_space(cfg, store, todo, ratio * (2 if output_mode == "both" else 1))
    if not space.ok:
        raise PlanError(f"not enough disk space: {space}")

    if to_entry:
        try:
            cover = client.thumbnail(manga.id)
        except suwayomi.SuwayomiError:
            cover = None
        local.write_series(cfg.suwayomi.local_source_dir, manga, preset.name, cover)

    downloads = chapters.manga_dir(cfg.suwayomi.downloads_dir, manga)
    job_id = store.create_job(
        manga_id=manga.id,
        title=manga.title,
        preset_json=preset.model_dump_json(),
        settings_hash=settings_hash,
        models=models,
        output_dir=str(folder if to_entry else downloads),
        chapters=plans,
        start_at=start_at,
        output_mode=output_mode,
    )
    return job_id, plans


def resolve_preset(ref: str, store: Store) -> pipeline.Preset:
    """A preset from 'starter:<key>', 'saved:<id>', a saved preset's name, a starter
    key, or a preset JSON file."""
    kind, _, value = ref.partition(":")
    if kind == "starter" and value in pipeline.STARTER_PRESETS:
        return pipeline.STARTER_PRESETS[value]
    if kind == "saved" and value.isdigit() and (saved := store.preset(int(value))):
        return pipeline.Preset.model_validate_json(saved["preset_json"])
    if saved := store.preset_by_name(ref):
        return pipeline.Preset.model_validate_json(saved["preset_json"])
    return pipeline.load_preset(ref)


# --- previews ---

PREVIEW_PAGES = 3
# How far into the first chapter to look for a colour page (usually the cover).
COLOUR_SCAN_PAGES = 30
PREVIEW_KEEP_SECONDS = 24 * 3600


def series_on_disk(
    cfg: Config, store: Store, client: suwayomi.Client, manga_id: int
) -> tuple[suwayomi.Manga, list[suwayomi.Chapter], list[chapters.StoredChapter]]:
    """A series and its downloaded chapters' original pages (backups, for
    chapters replaced in place)."""
    manga = client.manga(manga_id)
    chapter_list = client.chapters(manga_id)
    on_disk = chapters.downloaded(cfg.suwayomi.downloads_dir, manga, chapter_list)
    return manga, chapter_list, [d.stored for d in replace.originals(store, on_disk)]


def pick_samples(
    on_disk: list[chapters.StoredChapter],
    count: int = PREVIEW_PAGES,
    rng: random.Random | None = None,
) -> list[tuple[chapters.StoredChapter, str]]:
    """Pages to preview: the first colour page, if one is near the start, plus
    random grayscale pages (any pages if few are grayscale).

    Random picks skip pages under half their chapter's median file size:
    those are blank, credits or filler pages, which say little about the
    result and skew the size and time estimates.
    """
    rng = rng or random.Random()
    picks: list[tuple[chapters.StoredChapter, str]] = []
    if not on_disk:
        return picks
    first = on_disk[0]
    for name in first.page_names()[:COLOUR_SCAN_PAGES]:
        if not first.page(name).grayscale:
            picks.append((first, name))
            break

    medians: dict[chapters.StoredChapter, float] = {}

    def typical(stored: chapters.StoredChapter, name: str) -> bool:
        if stored not in medians:
            medians[stored] = statistics.median(stored.page_bytes(n) for n in stored.page_names())
        return stored.page_bytes(name) >= medians[stored] / 2

    candidates = [(s, n) for s in on_disk for n in s.page_names()]
    rng.shuffle(candidates)
    # Prefer typical grayscale pages, decoding a bounded number of images to find
    # them; then fill any remaining slots with whatever comes next.
    decoded = 0
    for stored, name in candidates:
        if len(picks) >= count or decoded >= count * 10:
            break
        if (stored, name) in picks or not typical(stored, name):
            continue
        decoded += 1
        if stored.page(name).grayscale:
            picks.append((stored, name))
    for candidate in candidates:
        if len(picks) >= count:
            break
        if candidate not in picks:
            picks.append(candidate)
    return picks


def prune_previews(cfg: Config, store: Store) -> None:
    root = (cfg.data_dir / "previews").resolve()
    for folder in store.delete_previews(store.clock() - PREVIEW_KEEP_SECONDS):
        path = Path(folder).resolve()
        if path.parent == root:
            shutil.rmtree(path, ignore_errors=True)


def create_preview(
    cfg: Config,
    store: Store,
    client: suwayomi.Client,
    manga_id: int,
    preset: pipeline.Preset,
    samples: list[tuple[int, str]],
) -> int:
    """Queue a preview of `preset` on the given (chapter id, page name) samples.

    The preview also records each downloaded chapter's number, page count and
    size, so the page can estimate a full run over any chapter range.
    """
    if not samples:
        raise PlanError("pick at least one page to preview")
    manga, _, on_disk = series_on_disk(cfg, store, client, manga_id)
    by_id = {s.chapter.id: s for s in on_disk}
    models = model_hashes(preset, cfg.models_dir, store)
    prune_previews(cfg, store)
    folder = cfg.data_dir / "previews" / secrets.token_hex(8)

    plans = []
    for i, (chapter_id, page) in enumerate(samples):
        stored = by_id.get(chapter_id)
        if stored is None or page not in stored.page_names():
            raise PlanError(f"page {page!r} of chapter {chapter_id} is not on disk")
        plans.append(
            ChapterPlan(
                chapter_id=chapter_id,
                name=stored.chapter.name,
                number=stored.chapter.number,
                source_path=str(stored.path),
                output_path=str(folder / f"{i}.cbz"),
                pages=1,
                source_bytes=stored.page_bytes(page),
                page=page,
            )
        )
    info = {"chapters": [[s.chapter.number, len(s.page_names()), s.size_bytes()] for s in on_disk]}
    return store.create_job(
        manga_id=manga.id,
        title=manga.title,
        preset_json=preset.model_dump_json(),
        settings_hash=preset.settings_hash(),
        models=models,
        output_dir=str(folder),
        chapters=plans,
        kind="preview",
        info=info,
    )
