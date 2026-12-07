"""Turns "this preset over this series" into a job, and checks it will fit on disk."""

import datetime as dt
import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

from sloppyomi import chapters, local, pipeline, suwayomi, upscale
from sloppyomi.config import Config
from sloppyomi.jobs import ChapterPlan, Store

# Output/input size ratio assumed until a preset has finished a few chapters
# (2x WebP q90 measured ~3.7x on 800x1000 JPEG pages).
DEFAULT_OUTPUT_RATIO = 4.0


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
) -> tuple[int, list[ChapterPlan]]:
    """Plan and queue a job. Writes the series' metadata and cover straight away."""
    manga = client.manga(manga_id)
    chapter_list = client.chapters(manga_id)
    on_disk = chapters.downloaded(cfg.suwayomi.downloads_dir, manga, chapter_list)
    selected = [s for s in on_disk if low <= s.chapter.number <= high]
    if not selected:
        raise PlanError(f"{manga.title}: no downloaded chapters in that range")

    settings_hash = preset.settings_hash()
    models = model_hashes(preset, cfg.models_dir, store)
    folder = local.entry_dir(cfg.suwayomi.local_source_dir, manga, preset.name)
    names = local.chapter_file_names(chapter_list)

    plans = []
    for stored in selected:
        output = folder / names[stored.chapter.id]
        done = output.is_file() and pipeline.output_settings_hash(output) == settings_hash
        plans.append(
            ChapterPlan(
                chapter_id=stored.chapter.id,
                name=stored.chapter.name,
                number=stored.chapter.number,
                source_path=str(stored.path),
                output_path=str(output),
                pages=len(stored.page_names()),
                source_bytes=stored.size_bytes(),
                skip=done,
            )
        )

    todo = sum(p.source_bytes for p in plans if not p.skip)
    ratio = store.output_ratio(settings_hash) or DEFAULT_OUTPUT_RATIO
    space = check_space(cfg, store, todo, ratio)
    if not space.ok:
        raise PlanError(f"not enough disk space: {space}")

    try:
        cover = client.thumbnail(manga.id)
    except suwayomi.SuwayomiError:
        cover = None
    local.write_series(cfg.suwayomi.local_source_dir, manga, preset.name, cover)

    job_id = store.create_job(
        manga_id=manga.id,
        title=manga.title,
        preset_json=preset.model_dump_json(),
        settings_hash=settings_hash,
        models=models,
        output_dir=str(folder),
        chapters=plans,
        start_at=start_at,
    )
    return job_id, plans
