"""Job and per-chapter state, stored in SQLite.

A job is one preset over one series' chapters. Each chapter moves through
pending -> leased -> done, or failed after too many attempts; chapters whose
output is already up to date start as skipped.

Workers lease one chapter at a time. A lease has a random token and an
expiry; heartbeats extend it. If a worker goes silent (crash, sleep), the
lease expires and the chapter goes back to pending. A stale worker's late
result is refused because its token no longer matches.
"""

import json
import secrets
import sqlite3
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

LEASE_SECONDS = 180
MAX_ATTEMPTS = 3

_SCHEMA = """
CREATE TABLE IF NOT EXISTS jobs (
    id INTEGER PRIMARY KEY,
    manga_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    preset_json TEXT NOT NULL,
    settings_hash TEXT NOT NULL,
    models_json TEXT NOT NULL,
    output_dir TEXT NOT NULL,
    status TEXT NOT NULL,
    start_at REAL,
    created_at REAL NOT NULL,
    finished_at REAL,
    error TEXT
);
CREATE TABLE IF NOT EXISTS job_chapters (
    id INTEGER PRIMARY KEY,
    job_id INTEGER NOT NULL REFERENCES jobs(id),
    position INTEGER NOT NULL,
    chapter_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    number REAL NOT NULL,
    source_path TEXT NOT NULL,
    output_path TEXT NOT NULL,
    pages INTEGER NOT NULL,
    source_bytes INTEGER NOT NULL,
    status TEXT NOT NULL,
    attempts INTEGER NOT NULL DEFAULT 0,
    lease_token TEXT UNIQUE,
    worker TEXT,
    lease_expires REAL,
    progress INTEGER NOT NULL DEFAULT 0,
    output_bytes INTEGER,
    seconds REAL,
    error TEXT
);
CREATE INDEX IF NOT EXISTS job_chapters_job ON job_chapters(job_id, status, position);
CREATE TABLE IF NOT EXISTS workers (
    name TEXT PRIMARY KEY,
    device TEXT,
    memory_mb INTEGER,
    last_seen REAL
);
CREATE TABLE IF NOT EXISTS model_hashes (
    path TEXT PRIMARY KEY,
    size INTEGER NOT NULL,
    mtime REAL NOT NULL,
    sha256 TEXT NOT NULL
);
"""


@dataclass(frozen=True)
class ChapterPlan:
    chapter_id: int
    name: str
    number: float
    source_path: str
    output_path: str
    pages: int
    source_bytes: int
    skip: bool = False


@dataclass(frozen=True)
class Lease:
    token: str
    job_id: int
    chapter_row: int
    chapter_name: str
    source_path: str
    output_path: str
    pages: int
    preset_json: str
    settings_hash: str
    models: dict[str, str]  # model file name -> sha256


class Store:
    """All job state. Safe to share between threads."""

    def __init__(self, path: Path | str, clock: Callable[[], float] = time.time):
        self.clock = clock
        self._lock = threading.Lock()
        self._db = sqlite3.connect(path, check_same_thread=False, isolation_level=None)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("PRAGMA foreign_keys=ON")
        self._db.executescript(_SCHEMA)

    def _tx(self):
        return _Transaction(self._db, self._lock)

    # --- jobs ---

    def create_job(
        self,
        manga_id: int,
        title: str,
        preset_json: str,
        settings_hash: str,
        models: dict[str, str],
        output_dir: str,
        chapters: list[ChapterPlan],
        start_at: float | None = None,
    ) -> int:
        now = self.clock()
        with self._tx() as db:
            job_id = db.execute(
                """INSERT INTO jobs (manga_id, title, preset_json, settings_hash, models_json,
                       output_dir, status, start_at, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?)""",
                (
                    manga_id,
                    title,
                    preset_json,
                    settings_hash,
                    json.dumps(models),
                    output_dir,
                    start_at,
                    now,
                ),
            ).lastrowid
            db.executemany(
                """INSERT INTO job_chapters (job_id, position, chapter_id, name, number,
                       source_path, output_path, pages, source_bytes, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        job_id,
                        i,
                        c.chapter_id,
                        c.name,
                        c.number,
                        c.source_path,
                        c.output_path,
                        c.pages,
                        c.source_bytes,
                        "skipped" if c.skip else "pending",
                    )
                    for i, c in enumerate(chapters)
                ],
            )
            self._finish_if_complete(db, job_id, now)
        return job_id

    def cancel_job(self, job_id: int) -> bool:
        with self._tx() as db:
            cur = db.execute(
                """UPDATE jobs SET status = 'cancelled', finished_at = ?
                   WHERE id = ? AND status IN ('queued', 'running')""",
                (self.clock(), job_id),
            )
            db.execute(
                """UPDATE job_chapters SET status = 'pending', lease_token = NULL, worker = NULL,
                       lease_expires = NULL
                   WHERE job_id = ? AND status = 'leased'""",
                (job_id,),
            )
            return cur.rowcount > 0

    def jobs(self) -> list[dict]:
        """Every job, newest first, with chapter counts by status."""
        self.expire_leases()
        with self._tx() as db:
            rows = db.execute("SELECT * FROM jobs ORDER BY id DESC").fetchall()
            counts = db.execute(
                """SELECT job_id, status, COUNT(*) AS n
                   FROM job_chapters GROUP BY job_id, status"""
            ).fetchall()
        by_job: dict[int, dict] = {}
        for c in counts:
            by_job.setdefault(c["job_id"], {})[c["status"]] = c["n"]
        result = []
        for r in rows:
            job = dict(r)
            job.pop("preset_json")
            job["models"] = json.loads(job.pop("models_json"))
            job["chapters"] = by_job.get(r["id"], {})
            result.append(job)
        return result

    def job_chapters(self, job_id: int) -> list[dict]:
        with self._tx() as db:
            rows = db.execute(
                "SELECT * FROM job_chapters WHERE job_id = ? ORDER BY position", (job_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def output_ratio(self, settings_hash: str, minimum_samples: int = 3) -> float | None:
        """Output/input size ratio of finished chapters with these settings."""
        with self._tx() as db:
            row = db.execute(
                """SELECT COUNT(*) AS n, SUM(c.output_bytes) AS out, SUM(c.source_bytes) AS src
                   FROM job_chapters c JOIN jobs j ON j.id = c.job_id
                   WHERE c.status = 'done' AND j.settings_hash = ? AND c.output_bytes IS NOT NULL""",
                (settings_hash,),
            ).fetchone()
        if row["n"] < minimum_samples or not row["src"]:
            return None
        return row["out"] / row["src"]

    def pending_bytes(self) -> int:
        """Source size of every chapter still to be processed in active jobs."""
        with self._tx() as db:
            row = db.execute(
                """SELECT COALESCE(SUM(c.source_bytes), 0) AS n
                   FROM job_chapters c JOIN jobs j ON j.id = c.job_id
                   WHERE j.status IN ('queued', 'running') AND c.status IN ('pending', 'leased')"""
            ).fetchone()
        return row["n"]

    # --- leases ---

    def expire_leases(self) -> int:
        with self._tx() as db:
            cur = db.execute(
                """UPDATE job_chapters SET status = 'pending', lease_token = NULL, worker = NULL,
                       lease_expires = NULL, progress = 0
                   WHERE status = 'leased' AND lease_expires < ?""",
                (self.clock(),),
            )
            return cur.rowcount

    def lease(self, worker: str) -> Lease | None:
        """Give the worker the next chapter, or None if nothing is ready.

        Jobs run in the order they were created; a job with a start time
        waits until then, without holding up later jobs that may start now.
        """
        self.expire_leases()
        now = self.clock()
        with self._tx() as db:
            row = db.execute(
                """SELECT c.id AS chapter_row, c.name, c.source_path, c.output_path, c.pages,
                          j.id AS job_id, j.preset_json, j.settings_hash, j.models_json
                   FROM job_chapters c JOIN jobs j ON j.id = c.job_id
                   WHERE j.status IN ('queued', 'running')
                     AND (j.start_at IS NULL OR j.start_at <= ?)
                     AND c.status = 'pending'
                   ORDER BY j.id, c.position
                   LIMIT 1""",
                (now,),
            ).fetchone()
            if row is None:
                return None
            token = secrets.token_urlsafe(24)
            db.execute(
                """UPDATE job_chapters SET status = 'leased', lease_token = ?, worker = ?,
                       lease_expires = ?, attempts = attempts + 1, progress = 0, error = NULL
                   WHERE id = ?""",
                (token, worker, now + LEASE_SECONDS, row["chapter_row"]),
            )
            db.execute(
                "UPDATE jobs SET status = 'running' WHERE id = ? AND status = 'queued'",
                (row["job_id"],),
            )
        return Lease(
            token=token,
            job_id=row["job_id"],
            chapter_row=row["chapter_row"],
            chapter_name=row["name"],
            source_path=row["source_path"],
            output_path=row["output_path"],
            pages=row["pages"],
            preset_json=row["preset_json"],
            settings_hash=row["settings_hash"],
            models=json.loads(row["models_json"]),
        )

    def get_lease(self, token: str) -> Lease | None:
        """A live lease by token (None if expired, finished or cancelled)."""
        with self._tx() as db:
            row = db.execute(
                """SELECT c.id AS chapter_row, c.name, c.source_path, c.output_path, c.pages,
                          j.id AS job_id, j.preset_json, j.settings_hash, j.models_json
                   FROM job_chapters c JOIN jobs j ON j.id = c.job_id
                   WHERE c.lease_token = ? AND c.status = 'leased' AND c.lease_expires >= ?
                     AND j.status = 'running'""",
                (token, self.clock()),
            ).fetchone()
        if row is None:
            return None
        return Lease(
            token=token,
            job_id=row["job_id"],
            chapter_row=row["chapter_row"],
            chapter_name=row["name"],
            source_path=row["source_path"],
            output_path=row["output_path"],
            pages=row["pages"],
            preset_json=row["preset_json"],
            settings_hash=row["settings_hash"],
            models=json.loads(row["models_json"]),
        )

    def heartbeat(self, token: str, progress: int) -> bool:
        """Extend a lease. False means the worker should stop (expired or cancelled)."""
        now = self.clock()
        with self._tx() as db:
            cur = db.execute(
                """UPDATE job_chapters SET lease_expires = ?, progress = ?
                   WHERE lease_token = ? AND status = 'leased' AND lease_expires >= ?
                     AND job_id IN (SELECT id FROM jobs WHERE status = 'running')""",
                (now + LEASE_SECONDS, progress, token, now),
            )
            return cur.rowcount > 0

    def complete(self, token: str, output_bytes: int, seconds: float) -> bool:
        now = self.clock()
        with self._tx() as db:
            row = db.execute(
                "SELECT id, job_id, pages FROM job_chapters WHERE lease_token = ? AND status = 'leased'",
                (token,),
            ).fetchone()
            if row is None:
                return False
            db.execute(
                """UPDATE job_chapters SET status = 'done', lease_token = NULL, lease_expires = NULL,
                       progress = pages, output_bytes = ?, seconds = ?
                   WHERE id = ?""",
                (output_bytes, seconds, row["id"]),
            )
            self._finish_if_complete(db, row["job_id"], now)
            return True

    def fail(self, token: str, error: str, retry: bool = True) -> bool:
        """Record a failed attempt. The chapter is retried unless out of attempts."""
        now = self.clock()
        with self._tx() as db:
            row = db.execute(
                """SELECT id, job_id, attempts FROM job_chapters
                   WHERE lease_token = ? AND status = 'leased'""",
                (token,),
            ).fetchone()
            if row is None:
                return False
            give_up = not retry or row["attempts"] >= MAX_ATTEMPTS
            db.execute(
                """UPDATE job_chapters SET status = ?, lease_token = NULL, worker = NULL,
                       lease_expires = NULL, progress = 0, error = ?
                   WHERE id = ?""",
                ("failed" if give_up else "pending", error, row["id"]),
            )
            self._finish_if_complete(db, row["job_id"], now)
            return True

    @staticmethod
    def _finish_if_complete(db, job_id: int, now: float) -> None:
        left = db.execute(
            """SELECT COUNT(*) FROM job_chapters
               WHERE job_id = ? AND status IN ('pending', 'leased')""",
            (job_id,),
        ).fetchone()[0]
        if left:
            return
        failed = db.execute(
            "SELECT COUNT(*) FROM job_chapters WHERE job_id = ? AND status = 'failed'", (job_id,)
        ).fetchone()[0]
        db.execute(
            """UPDATE jobs SET status = ?, finished_at = ?,
                   error = CASE WHEN ? > 0 THEN ? || ' chapter(s) failed' ELSE error END
               WHERE id = ? AND status IN ('queued', 'running')""",
            ("failed" if failed else "done", now, failed, failed, job_id),
        )

    # --- workers and models ---

    def worker_seen(self, name: str, device: str, memory_mb: int | None) -> None:
        with self._tx() as db:
            db.execute(
                """INSERT INTO workers (name, device, memory_mb, last_seen) VALUES (?, ?, ?, ?)
                   ON CONFLICT(name) DO UPDATE SET device = excluded.device,
                       memory_mb = excluded.memory_mb, last_seen = excluded.last_seen""",
                (name, device, memory_mb, self.clock()),
            )

    def workers(self) -> list[dict]:
        with self._tx() as db:
            return [dict(r) for r in db.execute("SELECT * FROM workers ORDER BY name")]

    def cached_hash(self, path: Path) -> str | None:
        st = path.stat()
        with self._tx() as db:
            row = db.execute(
                "SELECT sha256 FROM model_hashes WHERE path = ? AND size = ? AND mtime = ?",
                (str(path), st.st_size, st.st_mtime),
            ).fetchone()
        return row["sha256"] if row else None

    def store_hash(self, path: Path, sha256: str) -> None:
        st = path.stat()
        with self._tx() as db:
            db.execute(
                "INSERT OR REPLACE INTO model_hashes (path, size, mtime, sha256) VALUES (?, ?, ?, ?)",
                (str(path), st.st_size, st.st_mtime, sha256),
            )


class _Transaction:
    """Serialises access and wraps the block in BEGIN IMMEDIATE ... COMMIT."""

    def __init__(self, db: sqlite3.Connection, lock: threading.Lock):
        self.db, self.lock = db, lock

    def __enter__(self) -> sqlite3.Connection:
        self.lock.acquire()
        self.db.execute("BEGIN IMMEDIATE")
        return self.db

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            self.db.execute("ROLLBACK" if exc_type else "COMMIT")
        finally:
            self.lock.release()
