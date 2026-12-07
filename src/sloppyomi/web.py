"""Web server: the worker API, the job API used by the CLI, and the web UI.

Worker endpoints need the worker token. Job endpoints and the UI have no
login yet, so the server refuses to listen anywhere but loopback until they
do. Since any web page the user visits can still send requests to loopback,
non-worker requests must name a loopback host (against DNS rebinding) and
changes must not come from another site (against cross-site requests).
"""

import asyncio
import ipaddress
import os
import secrets
import tempfile
import zipfile
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, PlainTextResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from sloppyomi import chapters, pipeline, planner, replace, suwayomi, ui
from sloppyomi.config import Config
from sloppyomi.jobs import Store


def is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class WorkerHello(BaseModel):
    name: str
    device: str
    memory_mb: int | None = None


class Heartbeat(BaseModel):
    progress: int = 0


class Failure(BaseModel):
    error: str
    retry: bool = True


class NewJob(BaseModel):
    manga_id: int
    preset: str  # starter key, saved preset name, or a preset file path on the server
    chapters: str | None = None  # "5" or "1-10"
    start: str | None = None  # "01:00" or an ISO date-time
    output: str = "entry"  # "entry", "replace" (the downloads, keeping backups) or "both"


def _zip_source(stored: chapters.StoredChapter, page: str | None) -> Path:
    """A chapter folder (pages plus ComicInfo.xml), or one page, as a temporary CBZ."""
    fd, name = tempfile.mkstemp(suffix=".cbz")
    os.close(fd)
    with zipfile.ZipFile(name, "w", zipfile.ZIP_STORED) as zf:
        if page is not None:
            zf.writestr(page, stored.read(page))
        else:
            for p in stored.page_names():
                zf.write(stored.path / p, p)
            if info := stored.comic_info():
                zf.writestr(chapters.COMIC_INFO, info)
    return Path(name)


def _host_name(host_header: str) -> str:
    if host_header.startswith("["):
        return host_header[1 : host_header.find("]")]
    return host_header.rsplit(":", 1)[0]


def _check_output(path: Path, settings_hash: str) -> None:
    try:
        with zipfile.ZipFile(path) as zf:
            if zf.testzip() is not None:
                raise ValueError("corrupt entry")
            if not any(chapters.is_page(n) for n in zf.namelist()):
                raise ValueError("no pages")
    except (zipfile.BadZipFile, ValueError) as e:
        raise HTTPException(400, f"result is not a valid CBZ: {e}") from None
    if pipeline.output_settings_hash(path) != settings_hash:
        raise HTTPException(400, "result was made with different settings")


def create_app(
    cfg: Config, store: Store, token: str, client: suwayomi.Client | None = None
) -> FastAPI:
    app = FastAPI(title="Sloppyomi")
    client = client or suwayomi.Client(cfg.suwayomi.url)

    @app.middleware("http")
    async def same_site_only(request: Request, call_next):
        if request.url.path.startswith("/api/worker/"):
            return await call_next(request)  # token-protected; may be remote later
        host = request.headers.get("host", "")
        if not is_loopback(_host_name(host)):
            return PlainTextResponse("unexpected Host header", status_code=421)
        if request.method not in ("GET", "HEAD", "OPTIONS"):
            site = request.headers.get("sec-fetch-site")
            origin = request.headers.get("origin")
            if (site and site not in ("same-origin", "none")) or (
                origin and urlsplit(origin).netloc != host
            ):
                return PlainTextResponse("cross-site request refused", status_code=403)
        return await call_next(request)

    def worker_auth(authorization: str = Header("")) -> None:
        scheme, _, given = authorization.partition(" ")
        if scheme.lower() != "bearer" or not secrets.compare_digest(given, token):
            raise HTTPException(401, "bad worker token")

    def live_lease(lease_token: str):
        lease = store.get_lease(lease_token)
        if lease is None:
            raise HTTPException(409, "lease expired, finished or cancelled")
        return lease

    # --- worker API ---

    @app.post("/api/worker/lease", dependencies=[Depends(worker_auth)])
    def lease(hello: WorkerHello):
        store.worker_seen(hello.name, hello.device, hello.memory_mb)
        # Previews are a few pages, so they still run when disk space is low.
        low = planner.low_disk(cfg)
        lease = store.lease(hello.name, previews_only=low is not None)
        if lease is None:
            return Response(status_code=204, headers={"X-Reason": low} if low else None)
        return {
            "token": lease.token,
            "job_id": lease.job_id,
            "chapter": lease.chapter_name + (f" (page {lease.page})" if lease.page else ""),
            "pages": lease.pages,
            "preset": pipeline.Preset.model_validate_json(lease.preset_json).model_dump(),
            "settings_hash": lease.settings_hash,
            "models": lease.models,
        }

    @app.get("/api/worker/leases/{lease_token}/source", dependencies=[Depends(worker_auth)])
    def source(lease_token: str):
        lease = live_lease(lease_token)
        stored = chapters.StoredChapter(Path(lease.source_path))
        if stored.is_cbz and lease.page is None:
            return FileResponse(stored.path, media_type="application/vnd.comicbook+zip")
        path = _zip_source(stored, lease.page)
        return FileResponse(
            path,
            media_type="application/vnd.comicbook+zip",
            background=BackgroundTask(path.unlink, missing_ok=True),
        )

    @app.post("/api/worker/leases/{lease_token}/heartbeat", dependencies=[Depends(worker_auth)])
    def heartbeat(lease_token: str, beat: Heartbeat):
        return {"continue": store.heartbeat(lease_token, beat.progress)}

    @app.put("/api/worker/leases/{lease_token}/result", dependencies=[Depends(worker_auth)])
    async def result(lease_token: str, request: Request, x_seconds: float = Header(0.0)):
        lease = live_lease(lease_token)
        # Jobs that only replace downloads have no entry output; stage in the data dir.
        output = Path(lease.output_path) if lease.output_path else None
        staging = output.parent if output else cfg.data_dir / "tmp"
        staging.mkdir(parents=True, exist_ok=True)
        part = staging / f"{output.name if output else 'replace'}.{lease_token[:8]}.part"
        try:
            with part.open("wb") as f:
                async for chunk in request.stream():
                    f.write(chunk)
            _check_output(part, lease.settings_hash)
            # Re-check: the lease may have expired or been cancelled during upload.
            live_lease(lease_token)
            size = part.stat().st_size
            if output:
                os.replace(part, output)
            if lease.target_path:
                try:
                    await asyncio.to_thread(
                        replace.apply, cfg.data_dir, store, client, lease, output or part
                    )
                except (replace.ReplaceError, OSError, suwayomi.SuwayomiError) as e:
                    written = " (written to the new entry)" if output else ""
                    store.fail(lease_token, f"download not replaced{written}: {e}", retry=False)
                    raise HTTPException(409, f"download not replaced: {e}") from None
        finally:
            part.unlink(missing_ok=True)
        store.complete(lease_token, size, x_seconds)
        return Response(status_code=204)

    @app.post("/api/worker/leases/{lease_token}/fail", dependencies=[Depends(worker_auth)])
    def fail(lease_token: str, failure: Failure):
        if not store.fail(lease_token, failure.error[:2000], failure.retry):
            raise HTTPException(409, "lease expired, finished or cancelled")
        return Response(status_code=204)

    # --- job API ---

    @app.get("/api/jobs")
    def list_jobs():
        return store.jobs()

    @app.get("/api/jobs/{job_id}")
    def get_job(job_id: int):
        job = store.job(job_id)
        if job is None or job["kind"] != "job":
            raise HTTPException(404, "no such job")
        job.pop("preset_json")
        job["chapter_list"] = store.job_chapters(job_id)
        return job

    @app.post("/api/jobs", status_code=201)
    def new_job(new: NewJob):
        try:
            preset = planner.resolve_preset(new.preset, store)
            low, high = planner.parse_range(new.chapters)
            start_at = planner.parse_start(new.start)
            job_id, plans = planner.create_job(
                cfg, store, client, new.manga_id, preset, low, high, start_at, new.output
            )
        except (ValueError, planner.PlanError) as e:
            raise HTTPException(400, str(e)) from None
        except suwayomi.SuwayomiError as e:
            raise HTTPException(502, str(e)) from None
        return {
            "id": job_id,
            "chapters": len(plans),
            "skipped": sum(p.skip for p in plans),
            "start_at": start_at,
        }

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel(job_id: int):
        if not store.cancel_job(job_id):
            raise HTTPException(409, "job is not queued or running")
        return Response(status_code=204)

    def finished_job(job_id: int) -> dict:
        job = store.job(job_id)
        if job is None or job["kind"] != "job":
            raise HTTPException(404, "no such job")
        if job["status"] in ("queued", "running"):
            raise HTTPException(409, "cancel the job first")
        return job

    @app.post("/api/jobs/{job_id}/restore")
    def restore(job_id: int):
        finished_job(job_id)
        outcome = replace.restore_job(store, client, job_id)
        return {"restored": outcome.done, "errors": outcome.errors}

    @app.post("/api/jobs/{job_id}/delete-originals")
    def delete_originals(job_id: int):
        finished_job(job_id)
        return {"deleted": replace.delete_job_originals(store, job_id).done}

    @app.get("/api/workers")
    def workers():
        return store.workers()

    ui.add_routes(app, cfg, store, client)
    return app
