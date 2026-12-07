"""Web server: the worker API, and the job API used by the CLI (and the UI later).

Worker endpoints need the worker token. Job endpoints have no login yet, so
the server refuses to listen anywhere but loopback until it does.
"""

import ipaddress
import os
import secrets
import tempfile
import zipfile
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse
from pydantic import BaseModel
from starlette.background import BackgroundTask

from sloppyomi import chapters, pipeline, planner, suwayomi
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
    preset: str  # starter preset key or a preset file path on the server
    chapters: str | None = None  # "5" or "1-10"
    start: str | None = None  # "01:00" or an ISO date-time


def _zip_folder(stored: chapters.StoredChapter) -> Path:
    """A chapter folder as a temporary CBZ (pages plus ComicInfo.xml)."""
    fd, name = tempfile.mkstemp(suffix=".cbz")
    os.close(fd)
    with zipfile.ZipFile(name, "w", zipfile.ZIP_STORED) as zf:
        for page in stored.page_names():
            zf.write(stored.path / page, page)
        if info := stored.comic_info():
            zf.writestr(chapters.COMIC_INFO, info)
    return Path(name)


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
        if reason := planner.low_disk(cfg):
            return Response(status_code=204, headers={"X-Reason": reason})
        lease = store.lease(hello.name)
        if lease is None:
            return Response(status_code=204)
        return {
            "token": lease.token,
            "job_id": lease.job_id,
            "chapter": lease.chapter_name,
            "pages": lease.pages,
            "preset": pipeline.Preset.model_validate_json(lease.preset_json).model_dump(),
            "settings_hash": lease.settings_hash,
            "models": lease.models,
        }

    @app.get("/api/worker/leases/{lease_token}/source", dependencies=[Depends(worker_auth)])
    def source(lease_token: str):
        stored = chapters.StoredChapter(Path(live_lease(lease_token).source_path))
        if stored.is_cbz:
            return FileResponse(stored.path, media_type="application/vnd.comicbook+zip")
        path = _zip_folder(stored)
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
        output = Path(lease.output_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        part = output.with_name(f"{output.name}.{lease_token[:8]}.part")
        try:
            with part.open("wb") as f:
                async for chunk in request.stream():
                    f.write(chunk)
            _check_output(part, lease.settings_hash)
            # Re-check: the lease may have expired or been cancelled during upload.
            live_lease(lease_token)
            os.replace(part, output)
        finally:
            part.unlink(missing_ok=True)
        store.complete(lease_token, output.stat().st_size, x_seconds)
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
        job = next((j for j in store.jobs() if j["id"] == job_id), None)
        if job is None:
            raise HTTPException(404, "no such job")
        job["chapter_list"] = store.job_chapters(job_id)
        return job

    @app.post("/api/jobs", status_code=201)
    def new_job(new: NewJob):
        try:
            preset = pipeline.load_preset(new.preset)
            low, high = planner.parse_range(new.chapters)
            start_at = planner.parse_start(new.start)
            job_id, plans = planner.create_job(
                cfg, store, client, new.manga_id, preset, low, high, start_at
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

    @app.get("/api/workers")
    def workers():
        return store.workers()

    return app
