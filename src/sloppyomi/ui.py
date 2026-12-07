"""Web UI: server-rendered pages with htmx, and live updates over server-sent events.

Pages: series list -> series (choose a preset and sample pages) -> preview
(before/after, estimated size and time) -> start a job; the job list and job
pages with live progress; the preset list and editor.

Previews run on a worker like any chapter (see jobs.py), so the server never
loads a model itself.
"""

import asyncio
import datetime as dt
import mimetypes
import random
import shutil
import statistics
import time
import zipfile
from pathlib import Path
from urllib.parse import urlencode

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import ValidationError

from sloppyomi import chapters, pipeline, planner, replace, suwayomi
from sloppyomi.config import Config
from sloppyomi.jobs import Store
from sloppyomi.steps import Encode, Resize, Upscale

HERE = Path(__file__).parent
MODEL_SUFFIXES = {".pth", ".pt", ".safetensors", ".ckpt"}
# Series details (chapter list plus a walk of the download folder) are reused
# this long, since sample swaps and page images ask for them repeatedly.
SERIES_CACHE_SECONDS = 60
SSE_INTERVAL = 1.0

# Settings each step type starts with in the editor.
STEP_DEFAULTS = {
    "upscale": {
        k: f.default for k, f in Upscale.model_fields.items() if k not in ("type", "model")
    },
    "resize": {k: f.default for k, f in Resize.model_fields.items() if k != "type"},
    "route": {"grayscale": [], "colour": []},
    "encode": {k: f.default for k, f in Encode.model_fields.items() if k != "type"},
}
STEP_TYPES = set(STEP_DEFAULTS)


# --- formatting ---


def fmt_bytes(n: float | None) -> str:
    if n is None:
        return "–"
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.0f} {unit}" if unit in ("B", "KB") else f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} TB"


def fmt_duration(seconds: float | None) -> str:
    if seconds is None:
        return "–"
    s = round(seconds)
    if s < 60:
        return f"{s} s"
    minutes = round(s / 60)
    if minutes < 60:
        return f"{minutes} min"
    hours, minutes = divmod(minutes, 60)
    return f"{hours} h {minutes} min" if minutes else f"{hours} h"


def fmt_time(ts: float | None) -> str:
    if not ts:
        return "–"
    when = dt.datetime.fromtimestamp(ts)
    if when.date() == dt.date.today():
        return when.strftime("%H:%M")
    return when.strftime("%-d %b %H:%M")


def fmt_number(n: float) -> str:
    return str(int(n)) if n == int(n) else str(n)


# --- preset editor form ---


def form_data(items: list[tuple[str, str]]) -> dict:
    """Editor form fields ('name', 'steps.0.tile', 'steps.0.grayscale.1.model', ...)
    as a preset dict. Empty fields are left out, so step defaults apply."""
    root: dict = {}
    for key, value in items:
        if key != "name" and not key.startswith("steps."):
            continue
        parts = key.split(".")
        node = root
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value.strip()

    def lists(node):
        if not isinstance(node, dict):
            return node
        node = {k: lists(v) for k, v in node.items()}
        if node and all(k.isdigit() for k in node):
            return [node[k] for k in sorted(node, key=int)]
        return {k: v for k, v in node.items() if v != ""}

    data = lists(root)
    data.setdefault("steps", [])
    return data


def _step_list(data: dict, path: str) -> list:
    node = data
    for part in path.split("."):
        node = node[int(part)] if isinstance(node, list) else node.setdefault(part, [])
    if not isinstance(node, list):
        raise ValueError(f"not a step list: {path}")
    return node


def new_step(kind: str, models: list[str]) -> dict:
    step = {"type": kind, **STEP_DEFAULTS[kind]}
    if kind == "upscale":
        step["model"] = models[0] if models else ""
    return step


def apply_op(data: dict, op: str, models: list[str]) -> None:
    """An editor button: 'add:<list path>:<type>', or 'remove'/'up'/'down:<step path>'."""
    action, _, rest = op.partition(":")
    if action == "add":
        path, _, kind = rest.rpartition(":")
        if kind not in STEP_TYPES - {"encode"} or (kind == "route" and path != "steps"):
            raise ValueError(f"cannot add {kind} there")
        steps = _step_list(data, path)
        at = len(steps)
        if path == "steps" and steps and steps[-1].get("type") == "encode":
            at -= 1
        steps.insert(at, new_step(kind, models))
        return
    path, _, index = rest.rpartition(".")
    steps, i = _step_list(data, path), int(index)
    if not 0 <= i < len(steps) or steps[i].get("type") == "encode":
        raise ValueError("no such step")
    if action == "remove":
        del steps[i]
    elif action == "up" and i > 0:
        steps[i - 1], steps[i] = steps[i], steps[i - 1]
    elif action == "down" and i + 1 < len(steps) and steps[i + 1].get("type") != "encode":
        steps[i + 1], steps[i] = steps[i], steps[i + 1]


def with_defaults(data: dict) -> dict:
    """A copy for rendering: every step has every setting, and encode comes last."""

    def fill(steps: list) -> list:
        out = []
        for step in steps:
            kind = step.get("type")
            if kind not in STEP_TYPES:
                continue
            filled = {**STEP_DEFAULTS[kind], **step}
            if kind == "route":
                filled["grayscale"] = fill(filled["grayscale"])
                filled["colour"] = fill(filled["colour"])
            out.append(filled)
        return out

    steps = fill(data.get("steps", []))
    encodes = [s for s in steps if s["type"] == "encode"]
    steps = [s for s in steps if s["type"] != "encode"]
    steps.append(encodes[0] if encodes else new_step("encode", []))
    return {"name": data.get("name", ""), "steps": steps}


def error_messages(e: ValidationError) -> list[str]:
    messages = []
    for err in e.errors():
        where, loc = [], [p for p in err["loc"] if p not in STEP_TYPES]
        i = 0
        while i < len(loc):
            part = loc[i]
            nxt = loc[i + 1] if i + 1 < len(loc) else None
            if part in ("steps", "grayscale", "colour") and isinstance(nxt, int):
                label = "step" if part == "steps" else f"{part} step"
                where.append(f"{label} {nxt + 1}")
                i += 2
                continue
            where.append(str(part).replace("_", " "))
            i += 1
        text = err["msg"].removeprefix("Value error, ")
        messages.append(f"{', '.join(where).capitalize()}: {text}" if where else text)
    return messages


def describe(step: dict) -> str:
    """One step as a short phrase, for preset summaries."""
    match step["type"]:
        case "upscale":
            return f"Upscale with {Path(step['model']).stem}"
        case "resize":
            bits = []
            if step.get("scale"):
                bits.append(f"×{fmt_number(step['scale'])}")
            if step.get("max_width"):
                bits.append(f"max {step['max_width']} px wide")
            if step.get("max_height"):
                bits.append(f"max {step['max_height']} px tall")
            return "Resize " + (", ".join(bits) or "(no change)")
        case "route":
            return "Route by page type"
        case "encode":
            quality = "lossless" if step.get("lossless") else f"quality {step['quality']}"
            fmt = {"webp": "WebP", "jpeg": "JPEG", "png": "PNG"}[step["format"]]
            return f"Save as {fmt}" + ("" if step["format"] == "png" else f", {quality}")
    return step["type"]


# --- helpers ---


def list_models(models_dir: Path) -> list[str]:
    if not models_dir.is_dir():
        return []
    names = {p.name for p in models_dir.rglob("*") if p.suffix.lower() in MODEL_SUFFIXES}
    return sorted(names, key=str.lower)


def preview_estimate(job: dict, rows: list[dict]) -> dict:
    """Output size ratio and time per page measured by a preview, and what they
    mean for every downloaded chapter of the series."""
    done = [r for r in rows if r["status"] == "done"]
    ratio = spp = None
    if done:
        source = sum(r["source_bytes"] for r in done)
        ratio = sum(r["output_bytes"] or 0 for r in done) / source if source else None
        # The median ignores the first page's model loading time.
        spp = statistics.median(r["seconds"] or 0 for r in done)
    chapter_info = (job.get("info") or {}).get("chapters", [])
    pages = sum(c[1] for c in chapter_info)
    source_bytes = sum(c[2] for c in chapter_info)
    return {
        "measured": len(done),
        "ratio": ratio,
        "seconds_per_page": spp,
        "chapters": chapter_info,
        "pages": pages,
        "source_bytes": source_bytes,
        "output_bytes": source_bytes * ratio if ratio is not None else None,
        "seconds": pages * spp if spp is not None else None,
    }


def output_pages(path: str) -> list[str]:
    try:
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if chapters.is_page(n)]
    except OSError, zipfile.BadZipFile:
        return []
    return sorted(names, key=chapters.natural_key)


def _image(data: bytes, name: str) -> Response:
    media_type = mimetypes.guess_type(name)[0] or "application/octet-stream"
    return Response(data, media_type=media_type, headers={"Cache-Control": "max-age=3600"})


def _safe_next(url: str | None, fallback: str) -> str:
    return url if url and url.startswith("/") and not url.startswith("//") else fallback


def _see_other(url: str) -> RedirectResponse:
    return RedirectResponse(url, status_code=303)


class _SeriesCache:
    def __init__(self, cfg: Config, store: Store, client: suwayomi.Client):
        self.cfg, self.store, self.client = cfg, store, client
        self._items: dict[int, tuple[float, tuple]] = {}

    def get(self, manga_id: int, fresh: bool = False):
        hit = self._items.get(manga_id)
        if hit and not fresh and time.monotonic() - hit[0] < SERIES_CACHE_SECONDS:
            return hit[1]
        value = planner.series_on_disk(self.cfg, self.store, self.client, manga_id)
        self._items[manga_id] = (time.monotonic(), value)
        return value

    def chapter(self, manga_id: int, chapter_id: int) -> chapters.StoredChapter:
        _, _, on_disk = self.get(manga_id)
        for stored in on_disk:
            if stored.chapter.id == chapter_id:
                return stored
        raise HTTPException(404, "chapter not on disk")


def add_routes(app: FastAPI, cfg: Config, store: Store, client: suwayomi.Client) -> None:
    templates = Jinja2Templates(directory=HERE / "templates")
    templates.env.filters.update(
        bytes=fmt_bytes, duration=fmt_duration, time=fmt_time, number=fmt_number
    )
    templates.env.globals.update(
        describe=describe,
        step_titles={
            "upscale": "Upscale",
            "resize": "Resize",
            "route": "Route by page type",
            "encode": "Save pages",
        },
    )
    app.mount("/static", StaticFiles(directory=HERE / "static"), name="static")
    series_cache = _SeriesCache(cfg, store, client)

    def render(request: Request, name: str, status_code: int = 200, **context):
        return templates.TemplateResponse(request, name, context, status_code=status_code)

    def fragment(name: str, **context) -> str:
        return templates.get_template(name).render(**context)

    def preset_options() -> list[tuple[str, str]]:
        options = [
            (f"starter:{key}", f"{p.name} (starter)") for key, p in pipeline.STARTER_PRESETS.items()
        ]
        return options + [(f"saved:{p['id']}", p["name"]) for p in store.presets()]

    def events(request: Request, render_fragment, finished=lambda: False):
        """Send the fragment whenever it changes, until the client leaves or it finishes."""

        async def stream():
            last = None
            while not await request.is_disconnected():
                html = await asyncio.to_thread(render_fragment)
                if html != last:
                    data = "".join(f"data: {line}\n" for line in html.splitlines())
                    yield f"event: update\n{data}\n"
                    last = html
                if await asyncio.to_thread(finished):
                    yield "event: close\ndata: \n\n"
                    return
                await asyncio.sleep(SSE_INTERVAL)

        return StreamingResponse(
            stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache"}
        )

    @app.get("/", include_in_schema=False)
    def home():
        return _see_other("/series")

    # --- series ---

    @app.get("/series", response_class=HTMLResponse, include_in_schema=False)
    def series_list(request: Request):
        error = None
        rows = []
        try:
            library = client.library()
        except suwayomi.SuwayomiError as e:
            library, error = [], str(e)
        for manga in library:
            folder = chapters.manga_dir(cfg.suwayomi.downloads_dir, manga)
            if not folder.is_dir():
                continue
            count = sum(
                1
                for p in folder.iterdir()
                if not p.name.startswith(".") and (p.is_dir() or p.suffix.lower() == ".cbz")
            )
            if count:
                rows.append({"manga": manga, "chapters": count})
        rows.sort(key=lambda r: r["manga"].title.lower())
        latest: dict[int, dict] = {}
        for job in store.jobs():
            latest.setdefault(job["manga_id"], job)
        return render(
            request,
            "series_list.html",
            rows=rows,
            latest=latest,
            library_size=len(library),
            error=error,
        )

    @app.get("/series/{manga_id}/cover", include_in_schema=False)
    def cover(manga_id: int):
        try:
            data, media_type = client.thumbnail(manga_id)
        except suwayomi.SuwayomiError:
            raise HTTPException(404, "no cover") from None
        return Response(data, media_type=media_type, headers={"Cache-Control": "max-age=86400"})

    def sample(manga_id: int, slot: int, stored: chapters.StoredChapter, page: str) -> dict:
        names = stored.page_names()
        return {
            "slot": slot,
            "manga_id": manga_id,
            "chapter": stored.chapter,
            "page": page,
            "page_no": names.index(page) + 1,
            "page_count": len(names),
            "src": f"/series/{manga_id}/page?"
            + urlencode({"chapter": stored.chapter.id, "page": page}),
        }

    def series_page(
        request: Request,
        manga_id: int,
        preset_ref: str | None = None,
        picked: list[tuple[int, str]] | None = None,
        error: str | None = None,
        status_code: int = 200,
        form: dict | None = None,
    ):
        try:
            manga, chapter_list, on_disk = series_cache.get(manga_id, fresh=picked is None)
        except suwayomi.SuwayomiError as e:
            return render(request, "error.html", 502, message=str(e))
        samples = []
        if picked:
            by_id = {s.chapter.id: s for s in on_disk}
            for chapter_id, page in picked:
                stored = by_id.get(chapter_id)
                if stored and page in stored.page_names():
                    samples.append(sample(manga_id, len(samples), stored, page))
        else:
            for stored, page in planner.pick_samples(on_disk):
                samples.append(sample(manga_id, len(samples), stored, page))
        jobs = [j for j in store.jobs() if j["manga_id"] == manga_id]
        return render(
            request,
            "series.html",
            status_code,
            manga=manga,
            on_disk=on_disk,
            flagged=sum(c.is_downloaded for c in chapter_list),
            replaced=len(store.replacements(manga_id=manga_id)),
            samples=samples,
            presets=preset_options(),
            preset_ref=preset_ref,
            jobs=jobs[:5],
            error=error,
            form=form or {},
            free_bytes=shutil.disk_usage(cfg.suwayomi.local_source_dir).free,
            now=time.time(),
            low_disk=planner.low_disk(cfg),
        )

    @app.get("/series/{manga_id}", response_class=HTMLResponse, include_in_schema=False)
    def series(request: Request, manga_id: int, preset: str | None = None):
        return series_page(request, manga_id, preset)

    @app.get("/series/{manga_id}/sample", response_class=HTMLResponse, include_in_schema=False)
    def swap_sample(
        manga_id: int,
        slot: int,
        chapter: int | None = None,
        page_no: int | None = None,
        shuffle: bool = False,
    ):
        _, _, on_disk = series_cache.get(manga_id)
        if not on_disk:
            raise HTTPException(404, "nothing on disk")
        if shuffle or chapter is None:
            stored = random.choice(on_disk)
            names = stored.page_names()
            page = random.choice(names)
        else:
            stored = series_cache.chapter(manga_id, chapter)
            names = stored.page_names()
            page = names[min(max(page_no or 1, 1), len(names)) - 1]
        return fragment("_sample.html", s=sample(manga_id, slot, stored, page), on_disk=on_disk)

    @app.get("/series/{manga_id}/page", include_in_schema=False)
    def series_page_image(manga_id: int, chapter: int, page: str):
        stored = series_cache.chapter(manga_id, chapter)
        try:
            return _image(stored.read(page), page)
        except KeyError:
            raise HTTPException(404, "no such page") from None

    def picked_samples(form) -> list[tuple[int, str]]:
        ids, pages = form.getlist("sample_chapter"), form.getlist("sample_page")
        return [(int(c), p) for c, p in zip(ids, pages, strict=False) if c.isdigit()]

    @app.post("/series/{manga_id}/preview", include_in_schema=False)
    async def new_preview(request: Request, manga_id: int):
        form = await request.form()
        ref = str(form.get("preset", ""))
        picked = picked_samples(form)
        try:
            preset = planner.resolve_preset(ref, store)
            job_id = await asyncio.to_thread(
                planner.create_preview, cfg, store, client, manga_id, preset, picked
            )
        except (ValueError, planner.PlanError, suwayomi.SuwayomiError) as e:
            return series_page(request, manga_id, ref, picked, str(e), 400, dict(form))
        return _see_other(f"/previews/{job_id}")

    @app.post("/series/{manga_id}/jobs", include_in_schema=False)
    async def new_job(request: Request, manga_id: int):
        form = await request.form()
        ref = str(form.get("preset", ""))
        try:
            preset = planner.resolve_preset(ref, store)
            low, high = planner.parse_range(str(form.get("chapters", "")).strip() or None)
            start_at = planner.parse_start(str(form.get("start", "")).strip() or None)
            job_id, _ = await asyncio.to_thread(
                planner.create_job,
                cfg,
                store,
                client,
                manga_id,
                preset,
                low,
                high,
                start_at,
                str(form.get("output", "entry")),
            )
        except (ValueError, planner.PlanError, suwayomi.SuwayomiError) as e:
            picked = picked_samples(form)
            return series_page(request, manga_id, ref, picked, str(e), 400, dict(form))
        return _see_other(f"/jobs/{job_id}")

    # --- previews ---

    def get_preview(job_id: int) -> dict:
        job = store.job(job_id)
        if job is None or job["kind"] != "preview":
            raise HTTPException(404, "no such preview")
        return job

    def preview_context(job_id: int) -> dict:
        job = get_preview(job_id)
        rows = store.job_chapters(job_id)
        for row in rows:
            row["parts"] = output_pages(row["output_path"]) if row["status"] == "done" else []
        return {
            "job": job,
            "rows": rows,
            "estimate": preview_estimate(job, rows),
            "preset": pipeline.Preset.model_validate_json(job["preset_json"]),
            "active": job["status"] in ("queued", "running"),
        }

    @app.get("/previews/{job_id}", response_class=HTMLResponse, include_in_schema=False)
    def preview(request: Request, job_id: int):
        return render(request, "preview.html", **preview_context(job_id))

    @app.get("/previews/{job_id}/events", include_in_schema=False)
    def preview_events(request: Request, job_id: int):
        get_preview(job_id)
        return events(
            request,
            lambda: fragment("_preview_samples.html", **preview_context(job_id)),
            lambda: get_preview(job_id)["status"] not in ("queued", "running"),
        )

    def preview_row(job_id: int, position: int) -> dict:
        get_preview(job_id)
        rows = store.job_chapters(job_id)
        if not 0 <= position < len(rows):
            raise HTTPException(404, "no such page")
        return rows[position]

    @app.get("/previews/{job_id}/{position}/before", include_in_schema=False)
    def preview_before(job_id: int, position: int):
        row = preview_row(job_id, position)
        stored = chapters.StoredChapter(Path(row["source_path"]))
        try:
            return _image(stored.read(row["page"]), row["page"])
        except KeyError, OSError:
            raise HTTPException(404, "source page is gone") from None

    @app.get("/previews/{job_id}/{position}/after/{part}", include_in_schema=False)
    def preview_after(job_id: int, position: int, part: int):
        row = preview_row(job_id, position)
        parts = output_pages(row["output_path"])
        if not 0 <= part < len(parts):
            raise HTTPException(404, "not processed yet")
        with zipfile.ZipFile(row["output_path"]) as zf:
            return _image(zf.read(parts[part]), parts[part])

    @app.post("/previews/{job_id}/start", include_in_schema=False)
    async def start_from_preview(request: Request, job_id: int):
        form = await request.form()
        job = get_preview(job_id)
        try:
            preset = pipeline.Preset.model_validate_json(job["preset_json"])
            low, high = planner.parse_range(str(form.get("chapters", "")).strip() or None)
            start_at = planner.parse_start(str(form.get("start", "")).strip() or None)
            new_id, _ = await asyncio.to_thread(
                planner.create_job,
                cfg,
                store,
                client,
                job["manga_id"],
                preset,
                low,
                high,
                start_at,
                str(form.get("output", "entry")),
            )
        except (ValueError, planner.PlanError, suwayomi.SuwayomiError) as e:
            return render(
                request,
                "preview.html",
                400,
                error=str(e),
                form=dict(form),
                **preview_context(job_id),
            )
        return _see_other(f"/jobs/{new_id}")

    # --- jobs ---

    def jobs_context() -> dict:
        return {"jobs": store.jobs(), "workers": store.workers(), "now": time.time()}

    @app.get("/jobs", response_class=HTMLResponse, include_in_schema=False)
    def jobs_page(request: Request):
        return render(request, "jobs.html", low_disk=planner.low_disk(cfg), **jobs_context())

    @app.get("/jobs/events", include_in_schema=False)
    def jobs_events(request: Request):
        return events(request, lambda: fragment("_jobs.html", **jobs_context()))

    def job_context(job_id: int) -> dict:
        job = next((j for j in store.jobs() if j["id"] == job_id), None)
        if job is None:
            raise HTTPException(404, "no such job")
        return {"job": job, "rows": store.job_chapters(job_id), "now": time.time()}

    def job_page_response(request: Request, job_id: int, message: str | None = None):
        return render(
            request,
            "job.html",
            low_disk=planner.low_disk(cfg),
            replaced=store.replacements(job_id=job_id),
            message=message,
            **job_context(job_id),
        )

    @app.get("/jobs/{job_id}", response_class=HTMLResponse, include_in_schema=False)
    def job_page(request: Request, job_id: int):
        return job_page_response(request, job_id)

    @app.get("/jobs/{job_id}/events", include_in_schema=False)
    def job_events(request: Request, job_id: int):
        job_context(job_id)
        return events(request, lambda: fragment("_job.html", **job_context(job_id)))

    @app.post("/jobs/{job_id}/cancel", include_in_schema=False)
    async def cancel_job(request: Request, job_id: int):
        form = await request.form()
        store.cancel_job(job_id)
        return _see_other(_safe_next(form.get("next"), f"/jobs/{job_id}"))

    def finished(job_id: int) -> None:
        if job_context(job_id)["job"]["status"] in ("queued", "running"):
            raise HTTPException(409, "cancel the job first")

    @app.post("/jobs/{job_id}/restore", response_class=HTMLResponse, include_in_schema=False)
    async def restore_job(request: Request, job_id: int):
        finished(job_id)
        outcome = await asyncio.to_thread(replace.restore_job, store, client, job_id)
        message = f"Restored the originals of {outcome.done} chapter(s)."
        if outcome.errors:
            message += " Not restored: " + "; ".join(outcome.errors)
        return job_page_response(request, job_id, message)

    @app.post(
        "/jobs/{job_id}/delete-originals", response_class=HTMLResponse, include_in_schema=False
    )
    async def delete_originals(request: Request, job_id: int):
        finished(job_id)
        outcome = await asyncio.to_thread(replace.delete_job_originals, store, job_id)
        return job_page_response(
            request, job_id, f"Deleted the kept originals of {outcome.done} chapter(s)."
        )

    # --- presets ---

    @app.get("/presets", response_class=HTMLResponse, include_in_schema=False)
    def presets_page(request: Request):
        starters = [
            {"ref": f"starter:{key}", "preset": p.model_dump(mode="json")}
            for key, p in pipeline.STARTER_PRESETS.items()
        ]
        saved = [
            {
                "id": row["id"],
                "ref": f"saved:{row['id']}",
                "preset": pipeline.Preset.model_validate_json(row["preset_json"]).model_dump(
                    mode="json"
                ),
            }
            for row in store.presets()
        ]
        return render(request, "presets.html", starters=starters, saved=saved)

    def editor(
        request: Request,
        data: dict,
        preset_id: int | None,
        errors: list[str] | None = None,
        status_code: int = 200,
    ):
        models = list_models(cfg.models_dir)
        name = "_preset_editor.html" if request.headers.get("hx-request") else "preset_edit.html"
        return render(
            request,
            name,
            status_code,
            data=with_defaults(data),
            preset_id=preset_id,
            models=models,
            errors=errors or [],
        )

    @app.get("/presets/new", response_class=HTMLResponse, include_in_schema=False)
    def new_preset(request: Request, copy: str | None = None):
        if copy:
            try:
                base = planner.resolve_preset(copy, store)
            except ValueError:
                raise HTTPException(404, "no such preset") from None
            data = base.model_dump(mode="json")
            data["name"] = f"{base.name} copy"
        else:
            models = list_models(cfg.models_dir)
            data = {"name": "", "steps": [new_step("upscale", models), new_step("encode", models)]}
        return editor(request, data, None)

    @app.get("/presets/{preset_id}", response_class=HTMLResponse, include_in_schema=False)
    def edit_preset(request: Request, preset_id: int):
        row = store.preset(preset_id)
        if row is None:
            raise HTTPException(404, "no such preset")
        return editor(
            request,
            pipeline.Preset.model_validate_json(row["preset_json"]).model_dump(mode="json"),
            preset_id,
        )

    @app.post("/presets/editor", include_in_schema=False)
    async def preset_editor(request: Request):
        form = await request.form()
        raw_id = str(form.get("id", ""))
        preset_id = int(raw_id) if raw_id.isdigit() else None
        data = form_data([(k, str(v)) for k, v in form.multi_items()])
        op = str(form.get("op", "save"))
        if op != "save":
            try:
                apply_op(data, op, list_models(cfg.models_dir))
            except (ValueError, IndexError, KeyError) as e:
                return editor(request, data, preset_id, [str(e)], 400)
            return editor(request, data, preset_id)

        try:
            preset = pipeline.Preset.model_validate(with_defaults(data))
        except ValidationError as e:
            return editor(request, data, preset_id, error_messages(e), 400)
        starter_names = {p.name.lower() for p in pipeline.STARTER_PRESETS.values()}
        if preset.name.lower() in starter_names:
            return editor(request, data, preset_id, ["That name belongs to a starter preset."], 400)
        try:
            store.save_preset(preset_id, preset.name, preset.model_dump_json())
        except ValueError as e:
            return editor(request, data, preset_id, [str(e)], 400)
        if request.headers.get("hx-request"):
            return Response(status_code=204, headers={"HX-Redirect": "/presets"})
        return _see_other("/presets")

    @app.post("/presets/{preset_id}/delete", include_in_schema=False)
    def delete_preset(preset_id: int):
        store.delete_preset(preset_id)
        return _see_other("/presets")
