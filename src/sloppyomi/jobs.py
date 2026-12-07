"""Job and per-chapter state, stored in SQLite.

A job is one preset over one series' chapters. Each chapter moves through
pending -> leased -> done, or failed after too many attempts; chapters whose
output is already up to date start as skipped.

Workers lease one chapter at a time. A lease has a random token and an
expiry; heartbeats extend it. If a worker goes silent (crash, sleep), the
lease expires and the chapter goes back to pending. A stale worker's late
result is refused because its token no longer matches.

A preview is stored as a job of kind 'preview' whose rows are single pages
(`page` names the page inside the chapter). Workers lease preview pages
before any chapter, and otherwise treat them as one-page chapters.

A job's `output_mode` says where results go: a new local-source entry
('entry'), the chapter's own download ('replace', see replace.py), or both.
Chapters replaced in place are recorded in `replacements`, one row per
chapter, with where its original is kept.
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
    kind TEXT NOT NULL DEFAULT 'job',
    output_mode TEXT NOT NULL DEFAULT 'entry',
    info_json TEXT,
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
    page TEXT,
    output_path TEXT NOT NULL,
    target_path TEXT,
    target_fingerprint TEXT,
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
CREATE TABLE IF NOT EXISTS presets (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    preset_json TEXT NOT NULL,
    updated_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS replacements (
    chapter_id INTEGER PRIMARY KEY,
    manga_id INTEGER NOT NULL,
    job_id INTEGER NOT NULL,
    name TEXT NOT NULL,
    target_path TEXT NOT NULL,
    backup_path TEXT,
    backup_bytes INTEGER NOT NULL,
    settings_hash TEXT NOT NULL,
    fingerprint TEXT NOT NULL,
    replaced_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS model_hashes (
    path TEXT PRIMARY KEY,
    size INTEGER NOT NULL,
    mtime REAL NOT NULL,
    sha256 TEXT NOT NULL
);
"""

# Columns added after the first release, for databases created before them.
_MIGRATIONS = {
    "jobs": {
        "kind": "TEXT NOT NULL DEFAULT 'job'",
        "info_json": "TEXT",
        "output_mode": "TEXT NOT NULL DEFAULT 'entry'",
    },
    "job_chapters": {"page": "TEXT", "target_path": "TEXT", "target_fingerprint": "TEXT"},
}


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
    page: str | None = None  # a single page (previews)
    # The download to replace, and its fingerprint when planned (replace.py).
    target_path: str | None = None
    target_fingerprint: str | None = None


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
    page: str | None = None  # set for a preview page: only this page is processed
    manga_id: int = 0
    chapter_id: int = 0
    target_path: str | None = None  # set when replacing the download in place
    target_fingerprint: str | None = None


@dataclass(frozen=True)
class Replacement:
    """A chapter whose download holds Sloppyomi's pages."""

    chapter_id: int
    manga_id: int
    job_id: int
    name: str
    target_path: str
    backup_path: str | None  # None once the original was deleted
    backup_bytes: int
    settings_hash: str
    fingerprint: str  # of the pages written (replace.fingerprint)
    replaced_at: float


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
        for table, columns in _MIGRATIONS.items():
            have = {r["name"] for r in self._db.execute(f"PRAGMA table_info({table})")}
            for column, definition in columns.items():
                if column not in have:
                    self._db.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")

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
        kind: str = "job",
        info: dict | None = None,
        output_mode: str = "entry",
    ) -> int:
        now = self.clock()
        with self._tx() as db:
            job_id = db.execute(
                """INSERT INTO jobs (manga_id, title, preset_json, settings_hash, models_json,
                       output_dir, status, kind, output_mode, info_json, start_at, created_at)
                   VALUES (?, ?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?)""",
                (
                    manga_id,
                    title,
                    preset_json,
                    settings_hash,
                    json.dumps(models),
                    output_dir,
                    kind,
                    output_mode,
                    json.dumps(info) if info is not None else None,
                    start_at,
                    now,
                ),
            ).lastrowid
            db.executemany(
                """INSERT INTO job_chapters (job_id, position, chapter_id, name, number,
                       source_path, page, output_path, target_path, target_fingerprint,
                       pages, source_bytes, status)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        job_id,
                        i,
                        c.chapter_id,
                        c.name,
                        c.number,
                        c.source_path,
                        c.page,
                        c.output_path,
                        c.target_path,
                        c.target_fingerprint,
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

    def jobs(self, kind: str = "job") -> list[dict]:
        """Every job of this kind, newest first, with chapter and page counts."""
        self.expire_leases()
        with self._tx() as db:
            rows = db.execute(
                "SELECT * FROM jobs WHERE kind = ? ORDER BY id DESC", (kind,)
            ).fetchall()
            counts = db.execute(
                """SELECT c.job_id, c.status, COUNT(*) AS n, SUM(c.pages) AS pages,
                          SUM(c.progress) AS progress
                   FROM job_chapters c JOIN jobs j ON j.id = c.job_id
                   WHERE j.kind = ? GROUP BY c.job_id, c.status""",
                (kind,),
            ).fetchall()
        by_job: dict[int, dict] = {}
        pages: dict[int, dict] = {}
        for c in counts:
            by_job.setdefault(c["job_id"], {})[c["status"]] = c["n"]
            # done: pages in finished chapters; active: pages done in leased ones.
            p = pages.setdefault(c["job_id"], {"total": 0, "done": 0, "active": 0})
            p["total"] += c["pages"]
            if c["status"] in ("done", "skipped"):
                p["done"] += c["pages"]
            elif c["status"] == "leased":
                p["active"] += c["progress"]
        return [self._job_dict(r, by_job.get(r["id"], {}), pages.get(r["id"])) for r in rows]

    def job(self, job_id: int) -> dict | None:
        """One job (of any kind), including its preset."""
        self.expire_leases()
        with self._tx() as db:
            row = db.execute("SELECT * FROM jobs WHERE id = ?", (job_id,)).fetchone()
            counts = db.execute(
                "SELECT status, COUNT(*) AS n FROM job_chapters WHERE job_id = ? GROUP BY status",
                (job_id,),
            ).fetchall()
        if row is None:
            return None
        job = self._job_dict(row, {c["status"]: c["n"] for c in counts})
        job["preset_json"] = row["preset_json"]
        return job

    @staticmethod
    def _job_dict(row, counts: dict, pages: dict | None = None) -> dict:
        job = dict(row)
        job["preset_name"] = json.loads(job.pop("preset_json")).get("name", "")
        job["models"] = json.loads(job.pop("models_json"))
        info = job.pop("info_json")
        job["info"] = json.loads(info) if info else None
        job["chapters"] = counts
        if pages is not None:
            job["pages"] = pages
        return job

    def job_chapters(self, job_id: int) -> list[dict]:
        with self._tx() as db:
            rows = db.execute(
                "SELECT * FROM job_chapters WHERE job_id = ? ORDER BY position", (job_id,)
            ).fetchall()
        return [dict(r) for r in rows]

    def delete_previews(self, before: float) -> list[str]:
        """Delete previews created before a time that are not running.

        Returns their output folders, for the caller to remove.
        """
        with self._tx() as db:
            rows = db.execute(
                """SELECT id, output_dir FROM jobs
                   WHERE kind = 'preview' AND created_at < ? AND status NOT IN ('queued', 'running')""",
                (before,),
            ).fetchall()
            ids = [(r["id"],) for r in rows]
            db.executemany("DELETE FROM job_chapters WHERE job_id = ?", ids)
            db.executemany("DELETE FROM jobs WHERE id = ?", ids)
        return [r["output_dir"] for r in rows]

    def output_ratio(self, settings_hash: str, minimum_samples: int = 3) -> float | None:
        """Output/input size ratio of finished chapters (or preview pages) with these settings."""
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

    def lease(self, worker: str, previews_only: bool = False) -> Lease | None:
        """Give the worker the next chapter, or None if nothing is ready.

        Preview pages come first, since someone is waiting on them. Jobs run
        in the order they were created; a job with a start time waits until
        then, without holding up later jobs that may start now.
        """
        self.expire_leases()
        now = self.clock()
        with self._tx() as db:
            row = db.execute(
                f"""SELECT {_LEASE_COLUMNS}
                   FROM job_chapters c JOIN jobs j ON j.id = c.job_id
                   WHERE j.status IN ('queued', 'running')
                     AND (j.start_at IS NULL OR j.start_at <= ?)
                     AND c.status = 'pending'
                     AND (? = 0 OR j.kind = 'preview')
                   ORDER BY j.kind = 'preview' DESC, j.id, c.position
                   LIMIT 1""",
                (now, previews_only),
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
        return _lease(token, row)

    def get_lease(self, token: str) -> Lease | None:
        """A live lease by token (None if expired, finished or cancelled)."""
        with self._tx() as db:
            row = db.execute(
                f"""SELECT {_LEASE_COLUMNS}
                   FROM job_chapters c JOIN jobs j ON j.id = c.job_id
                   WHERE c.lease_token = ? AND c.status = 'leased' AND c.lease_expires >= ?
                     AND j.status = 'running'""",
                (token, self.clock()),
            ).fetchone()
        return None if row is None else _lease(token, row)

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

    # --- saved presets ---

    def presets(self) -> list[dict]:
        with self._tx() as db:
            rows = db.execute("SELECT * FROM presets ORDER BY name COLLATE NOCASE").fetchall()
        return [dict(r) for r in rows]

    def preset(self, preset_id: int) -> dict | None:
        with self._tx() as db:
            row = db.execute("SELECT * FROM presets WHERE id = ?", (preset_id,)).fetchone()
        return dict(row) if row else None

    def preset_by_name(self, name: str) -> dict | None:
        with self._tx() as db:
            row = db.execute("SELECT * FROM presets WHERE name = ?", (name,)).fetchone()
        return dict(row) if row else None

    def save_preset(self, preset_id: int | None, name: str, preset_json: str) -> int:
        """Insert (no id) or update a preset. ValueError if the name is taken."""
        try:
            with self._tx() as db:
                if preset_id is None:
                    return db.execute(
                        "INSERT INTO presets (name, preset_json, updated_at) VALUES (?, ?, ?)",
                        (name, preset_json, self.clock()),
                    ).lastrowid
                cur = db.execute(
                    "UPDATE presets SET name = ?, preset_json = ?, updated_at = ? WHERE id = ?",
                    (name, preset_json, self.clock(), preset_id),
                )
                if cur.rowcount == 0:
                    raise ValueError(f"no saved preset {preset_id}")
                return preset_id
        except sqlite3.IntegrityError:
            raise ValueError(f"a preset named '{name}' already exists") from None

    def delete_preset(self, preset_id: int) -> bool:
        with self._tx() as db:
            return db.execute("DELETE FROM presets WHERE id = ?", (preset_id,)).rowcount > 0

    # --- chapters replaced in place ---

    def replacement(self, chapter_id: int) -> Replacement | None:
        with self._tx() as db:
            row = db.execute(
                "SELECT * FROM replacements WHERE chapter_id = ?", (chapter_id,)
            ).fetchone()
        return Replacement(**dict(row)) if row else None

    def replacements(
        self, job_id: int | None = None, manga_id: int | None = None
    ) -> list[Replacement]:
        """Replaced chapters, of one job (the last to replace them) or one series."""
        with self._tx() as db:
            rows = db.execute(
                """SELECT * FROM replacements
                   WHERE (? IS NULL OR job_id = ?) AND (? IS NULL OR manga_id = ?)
                   ORDER BY replaced_at""",
                (job_id, job_id, manga_id, manga_id),
            ).fetchall()
        return [Replacement(**dict(r)) for r in rows]

    def save_replacement(self, r: Replacement) -> None:
        with self._tx() as db:
            db.execute(
                """INSERT OR REPLACE INTO replacements (chapter_id, manga_id, job_id, name,
                       target_path, backup_path, backup_bytes, settings_hash, fingerprint,
                       replaced_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    r.chapter_id,
                    r.manga_id,
                    r.job_id,
                    r.name,
                    r.target_path,
                    r.backup_path,
                    r.backup_bytes,
                    r.settings_hash,
                    r.fingerprint,
                    r.replaced_at,
                ),
            )

    def delete_replacement(self, chapter_id: int) -> None:
        with self._tx() as db:
            db.execute("DELETE FROM replacements WHERE chapter_id = ?", (chapter_id,))

    def forget_backup(self, chapter_id: int) -> None:
        with self._tx() as db:
            db.execute(
                "UPDATE replacements SET backup_path = NULL, backup_bytes = 0 WHERE chapter_id = ?",
                (chapter_id,),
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


_LEASE_COLUMNS = """c.id AS chapter_row, c.chapter_id, c.name, c.source_path, c.page,
       c.output_path, c.target_path, c.target_fingerprint, c.pages,
       j.id AS job_id, j.manga_id, j.preset_json, j.settings_hash, j.models_json"""


def _lease(token: str, row) -> Lease:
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
        page=row["page"],
        manga_id=row["manga_id"],
        chapter_id=row["chapter_id"],
        target_path=row["target_path"],
        target_fingerprint=row["target_fingerprint"],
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
