"""Inference worker: leases chapters from the web server over HTTP and runs presets.

The worker only talks HTTP, so the same program runs next to the server or on
another machine. For each lease it downloads the chapter as a CBZ, checks it
has the exact models the job names (by SHA-256), runs the preset, and uploads
the finished CBZ. A background thread sends heartbeats so long pages don't let
the lease expire; if the server says stop (job cancelled, lease lost), the
chapter is abandoned at the next page.
"""

import contextlib
import logging
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx

from sloppyomi import pipeline
from sloppyomi.chapters import COMIC_INFO, StoredChapter
from sloppyomi.planner import sha256_file
from sloppyomi.steps import Upscaler

log = logging.getLogger("sloppyomi.worker")

HEARTBEAT_SECONDS = 30
IDLE_SECONDS = 3


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


class Stopped(Exception):
    """The server told the worker to stop this chapter."""


class ServerClient:
    def __init__(self, url: str, token: str, http: httpx.Client | None = None):
        self.http = http or httpx.Client(base_url=url, timeout=httpx.Timeout(60, read=600))
        self.headers = {"Authorization": f"Bearer {token}"}
        self._idle_reason: str | None = None

    def lease(self, name: str, device: str, memory_mb: int | None) -> dict | None:
        r = self.http.post(
            "/api/worker/lease",
            json={"name": name, "device": device, "memory_mb": memory_mb},
            headers=self.headers,
        )
        r.raise_for_status()
        reason = r.headers.get("X-Reason") if r.status_code == 204 else None
        # Log why there is no work once, not on every poll.
        if reason and reason.split(":")[0] != (self._idle_reason or "").split(":")[0]:
            log.info("no work: %s", reason)
        self._idle_reason = reason
        if r.status_code == 204:
            return None
        return r.json()

    def download_source(self, token: str, dest: Path) -> None:
        with self.http.stream(
            "GET", f"/api/worker/leases/{token}/source", headers=self.headers
        ) as r:
            r.raise_for_status()
            with dest.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)

    def heartbeat(self, token: str, progress: int) -> bool:
        r = self.http.post(
            f"/api/worker/leases/{token}/heartbeat",
            json={"progress": progress},
            headers=self.headers,
        )
        r.raise_for_status()
        return r.json()["continue"]

    def upload(self, token: str, path: Path, seconds: float) -> None:
        with path.open("rb") as f:
            r = self.http.put(
                f"/api/worker/leases/{token}/result",
                content=f,
                headers={**self.headers, "X-Seconds": f"{seconds:.1f}"},
            )
        r.raise_for_status()

    def fail(self, token: str, error: str, retry: bool = True) -> None:
        r = self.http.post(
            f"/api/worker/leases/{token}/fail",
            json={"error": error, "retry": retry},
            headers=self.headers,
        )
        if r.status_code != 409:  # lease already gone: nothing to report to
            r.raise_for_status()


class _Heartbeat(threading.Thread):
    """Keeps a lease alive; sets `stopped` when the server says to stop."""

    def __init__(self, client: ServerClient, token: str, interval: float):
        super().__init__(daemon=True)
        self.client, self.token, self.interval = client, token, interval
        self.progress = 0
        self.stopped = threading.Event()
        self._done = threading.Event()

    def run(self) -> None:
        while not self._done.wait(self.interval):
            try:
                if not self.client.heartbeat(self.token, self.progress):
                    self.stopped.set()
                    return
            except httpx.HTTPError as e:
                # Keep trying; the lease only expires after several misses.
                log.warning("heartbeat failed: %s", e)

    def finish(self) -> None:
        self._done.set()


@contextlib.contextmanager
def keep_awake():
    """Stop macOS idle sleep while working (no-op elsewhere)."""
    if sys.platform != "darwin":
        yield
        return
    proc = subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])
    try:
        yield
    finally:
        proc.terminate()


class Worker:
    def __init__(
        self,
        client: ServerClient,
        models_dir: Path,
        work_dir: Path,
        upscaler: Upscaler | None = None,
        name: str | None = None,
        heartbeat_seconds: float = HEARTBEAT_SECONDS,
    ):
        self.client = client
        self.models_dir = models_dir
        self.work_dir = work_dir
        self._upscaler = upscaler
        self.name = name or f"{socket.gethostname()}-{os.getpid()}"
        self.heartbeat_seconds = heartbeat_seconds
        self._hashes: dict[tuple, str] = {}

    @property
    def upscaler(self) -> Upscaler:
        if self._upscaler is None:
            from sloppyomi.upscale import ModelUpscaler

            self._upscaler = ModelUpscaler(self.models_dir)
        return self._upscaler

    def device(self) -> tuple[str, int | None]:
        from sloppyomi.upscale import device_info

        return device_info()

    def missing_models(self, models: dict[str, str]) -> list[str]:
        """Models the job needs that this worker lacks or has a different version of."""
        from sloppyomi.upscale import find_model

        problems = []
        for name, expected in models.items():
            try:
                path = find_model(name, self.models_dir)
            except FileNotFoundError:
                problems.append(f"{name} (not found)")
                continue
            st = path.stat()
            key = (path, st.st_size, st.st_mtime)
            if key not in self._hashes:
                self._hashes[key] = sha256_file(path)
            if self._hashes[key] != expected:
                problems.append(f"{name} (different file)")
        return problems

    def run_once(self) -> bool:
        """Lease and process one chapter. False if there was no work."""
        device, memory_mb = self.device()
        lease = self.client.lease(self.name, device, memory_mb)
        if lease is None:
            return False
        token = lease["token"]
        log.info("job %s: %s (%s pages)", lease["job_id"], lease["chapter"], lease["pages"])

        if problems := self.missing_models(lease["models"]):
            self.client.fail(token, "worker lacks models: " + ", ".join(problems), retry=False)
            return True

        beat = _Heartbeat(self.client, token, self.heartbeat_seconds)
        beat.start()
        try:
            with keep_awake():
                self._process(lease, beat)
        except Stopped:
            log.info("stopped by the server")
        except Exception as e:
            log.exception("chapter failed")
            self.client.fail(token, f"{type(e).__name__}: {e}")
        finally:
            beat.finish()
        return True

    def _process(self, lease: dict, beat: _Heartbeat) -> None:
        token = lease["token"]
        preset = pipeline.Preset.model_validate(lease["preset"])
        if preset.settings_hash() != lease["settings_hash"]:
            raise ValueError("preset does not match its settings hash")

        self.work_dir.mkdir(parents=True, exist_ok=True)
        prefix = f"lease-{os.getpid()}-"
        with tempfile.TemporaryDirectory(dir=self.work_dir, prefix=prefix) as tmp:
            source = Path(tmp) / "source.cbz"
            output = Path(tmp) / "output.cbz"
            self.client.download_source(token, source)
            stored = StoredChapter(source)
            comic_info = stored.comic_info()

            def on_page(i: int, page) -> None:
                beat.progress = i + 1
                if beat.stopped.is_set():
                    raise Stopped

            start = time.perf_counter()
            pipeline.run_chapter(
                preset,
                stored.pages(),
                output,
                self.upscaler,
                work_dir=Path(tmp),
                extra_files={COMIC_INFO: comic_info} if comic_info else None,
                settings_hash=lease["settings_hash"],
                on_page=on_page,
            )
            seconds = time.perf_counter() - start
            if beat.stopped.is_set():
                raise Stopped
            self.client.upload(token, output, seconds)
            log.info("done in %.0f s", seconds)

    def clean_stale_work(self) -> None:
        """Remove temp folders left by workers that died mid-chapter."""
        if not self.work_dir.is_dir():
            return
        for path in self.work_dir.glob("lease-*-*"):
            pid = path.name.split("-")[1]
            if pid.isdigit() and not _alive(int(pid)):
                shutil.rmtree(path, ignore_errors=True)

    def run_forever(self, stop: threading.Event | None = None) -> None:
        stop = stop or threading.Event()
        self.clean_stale_work()
        log.info("worker %s polling for work", self.name)
        while not stop.is_set():
            try:
                busy = self.run_once()
            except httpx.HTTPError as e:
                log.warning("server unreachable: %s", e)
                busy = False
            if not busy:
                stop.wait(IDLE_SECONDS)
