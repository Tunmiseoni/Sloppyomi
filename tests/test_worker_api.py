import datetime as dt
import os
import threading
import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from sloppyomi import config, pipeline, planner
from sloppyomi.jobs import Store
from sloppyomi.suwayomi import Chapter, Manga
from sloppyomi.web import create_app, is_loopback
from sloppyomi.worker import ServerClient, Worker
from tests.test_pipeline import ROUTED, FakeUpscaler

TOKEN = "secret"
MANGA = Manga(id=5, title="Test Series", source_name="Src", source_lang="en")


class FakeSuwayomi:
    def __init__(self, chapters):
        self._chapters = chapters

    def manga(self, manga_id):
        return MANGA

    def chapters(self, manga_id):
        return self._chapters

    def thumbnail(self, manga_id):
        return b"cover", "image/jpeg"


@pytest.fixture
def env(tmp_path):
    """Config, store and app over a fake download folder with two chapters."""
    downloads = tmp_path / "Downloads"
    series = downloads / "mangas" / "Src (EN)" / "Test Series"
    for n in (1, 2):
        folder = series / f"Chapter {n}"
        folder.mkdir(parents=True)
        for p in (1, 2, 3):
            Image.new("RGB", (20, 30), (120, 120, 120)).save(folder / f"{p}.jpg")
        (folder / "ComicInfo.xml").write_text("<ComicInfo/>")
    models = tmp_path / "models"
    models.mkdir()
    for name in ("bw.pth", "col.pth"):
        (models / name).write_bytes(name.encode())
    (tmp_path / "Local").mkdir()
    cfg = config.parse(
        {
            "suwayomi": {
                "downloads_dir": str(downloads),
                "local_source_dir": str(tmp_path / "Local"),
            },
            "paths": {"models_dir": str(models), "data_dir": str(tmp_path / "data")},
            "jobs": {"min_free_gb": 0},
        }
    )
    store = Store(tmp_path / "db.sqlite")
    suwayomi = FakeSuwayomi([Chapter(n, f"Chapter {n}", None, n, n, True) for n in (1, 2)])
    http = TestClient(create_app(cfg, store, TOKEN, suwayomi), base_url="http://127.0.0.1:4568")
    return cfg, store, suwayomi, http


def preset_file(tmp_path):
    path = tmp_path / "preset.json"
    path.write_text(ROUTED.model_dump_json())
    return str(path)


def worker(env, token=TOKEN, upscaler=None):
    cfg, _, _, http = env
    return Worker(
        ServerClient("", token, http=http),
        cfg.models_dir,
        cfg.data_dir / "tmp",
        upscaler=upscaler or FakeUpscaler(),
        name="test",
        heartbeat_seconds=0.05,
    )


def test_full_job_through_http(env, tmp_path):
    cfg, store, _, http = env
    r = http.post("/api/jobs", json={"manga_id": 5, "preset": preset_file(tmp_path)})
    assert r.status_code == 201, r.text
    job_id = r.json()["id"]
    entry = cfg.suwayomi.local_source_dir / "Test Series [t]"
    assert (entry / "ComicInfo.xml").is_file() and (entry / "cover.jpg").is_file()

    w = worker(env)
    assert w.run_once() and w.run_once()
    assert not w.run_once()

    job = http.get(f"/api/jobs/{job_id}").json()
    assert job["status"] == "done"
    assert [c["status"] for c in job["chapter_list"]] == ["done", "done"]
    out = entry / "Ch. 1 - Chapter 1.cbz"
    with zipfile.ZipFile(out) as zf:
        assert zf.namelist() == ["1.png", "2.png", "3.png", "ComicInfo.xml"]
    assert pipeline.output_settings_hash(out) == ROUTED.settings_hash()
    assert http.get("/api/workers").json()[0]["name"] == "test"

    # A second job over the same chapters finds them up to date.
    r = http.post("/api/jobs", json={"manga_id": 5, "preset": preset_file(tmp_path)})
    assert r.json()["skipped"] == 2
    assert not w.run_once()


def test_chapter_range_and_bad_requests(env, tmp_path):
    _, _, _, http = env
    r = http.post(
        "/api/jobs", json={"manga_id": 5, "preset": preset_file(tmp_path), "chapters": "2"}
    )
    assert r.json()["chapters"] == 1
    bad = {"manga_id": 5, "preset": preset_file(tmp_path), "chapters": "x-y"}
    assert http.post("/api/jobs", json=bad).status_code == 400
    assert http.post("/api/jobs", json={"manga_id": 5, "preset": "nope"}).status_code == 400
    none = {"manga_id": 5, "preset": preset_file(tmp_path), "chapters": "50"}
    assert http.post("/api/jobs", json=none).status_code == 400


def test_worker_api_needs_token(env):
    _, _, _, http = env
    hello = {"name": "x", "device": "cpu"}
    assert http.post("/api/worker/lease", json=hello).status_code == 401
    bad = {"Authorization": "Bearer wrong"}
    assert http.post("/api/worker/lease", json=hello, headers=bad).status_code == 401


def test_missing_model_fails_without_retry(env, tmp_path):
    cfg, store, _, http = env
    http.post("/api/jobs", json={"manga_id": 5, "preset": preset_file(tmp_path)})
    (cfg.models_dir / "col.pth").write_bytes(b"a different model")
    w = worker(env)
    assert w.run_once()
    chapter = store.job_chapters(1)[0]
    assert chapter["status"] == "failed"
    assert "col.pth (different file)" in chapter["error"]


def test_cancel_stops_worker_mid_chapter(env, tmp_path):
    _, store, _, http = env
    http.post("/api/jobs", json={"manga_id": 5, "preset": preset_file(tmp_path)})
    started = threading.Event()
    release = threading.Event()

    class Slow(FakeUpscaler):
        def upscale(self, image, step):
            started.set()
            release.wait(5)
            return super().upscale(image, step)

    w = worker(env, upscaler=Slow())
    t = threading.Thread(target=w.run_once)
    t.start()
    assert started.wait(5)
    assert http.post("/api/jobs/1/cancel").status_code == 204
    threading.Event().wait(0.3)  # let a heartbeat see the cancel
    release.set()
    t.join(5)
    assert not (
        env[0].suwayomi.local_source_dir / "Test Series [t]" / "Ch. 1 - Chapter 1.cbz"
    ).exists()
    assert store.jobs()[0]["status"] == "cancelled"


def test_result_with_wrong_settings_is_rejected(env, tmp_path):
    _, store, _, http = env
    http.post("/api/jobs", json={"manga_id": 5, "preset": preset_file(tmp_path)})
    headers = {"Authorization": f"Bearer {TOKEN}"}
    lease = http.post("/api/worker/lease", json={"name": "x", "device": "cpu"}, headers=headers)
    token = lease.json()["token"]
    fake = tmp_path / "fake.cbz"
    with zipfile.ZipFile(fake, "w") as zf:
        zf.writestr("1.png", b"not checked")
    r = http.put(f"/api/worker/leases/{token}/result", content=fake.read_bytes(), headers=headers)
    assert r.status_code == 400
    assert store.get_lease(token) is not None  # still leased; the worker can retry or fail


def test_parse_start():
    now = dt.datetime(2026, 12, 7, 22, 30).astimezone()
    one_am = planner.parse_start("01:00", now)
    assert dt.datetime.fromtimestamp(one_am).astimezone() == now.replace(day=8, hour=1, minute=0)
    later_today = planner.parse_start("23:00", now)
    assert dt.datetime.fromtimestamp(later_today).astimezone().day == 7
    assert planner.parse_start(None) is None
    with pytest.raises(planner.PlanError):
        planner.parse_start("tonight")


def test_is_loopback():
    assert is_loopback("127.0.0.1") and is_loopback("localhost") and is_loopback("::1")
    assert not is_loopback("0.0.0.0") and not is_loopback("100.64.1.2")


def test_clean_stale_work(env, tmp_path):
    w = worker(env)
    w.work_dir.mkdir(parents=True)
    dead = w.work_dir / "lease-999999-abc"  # no such process
    mine = w.work_dir / f"lease-{os.getpid()}-def"
    other = w.work_dir / "chapter-xyz"
    for d in (dead, mine, other):
        d.mkdir()
    w.clean_stale_work()
    assert not dead.exists() and mine.exists() and other.exists()
