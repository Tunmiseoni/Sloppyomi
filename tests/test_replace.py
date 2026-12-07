import zipfile

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from sloppyomi import pipeline
from sloppyomi.web import create_app
from tests.test_pipeline import ROUTED
from tests.test_worker_api import TOKEN, FakeSuwayomi, preset_file, worker
from tests.test_worker_api import env as worker_env  # noqa: F401  (fixture)


class Suwayomi(FakeSuwayomi):
    def __init__(self, chapters):
        super().__init__(chapters)
        self.queue: set[int] = set()
        self.refreshed: list[int] = []

    def downloading(self):
        return self.queue

    def fetch_chapter_pages(self, chapter_id):
        self.refreshed.append(chapter_id)
        return 0


@pytest.fixture
def env(worker_env, tmp_path):  # noqa: F811
    cfg, store, fake, _ = worker_env
    suwayomi = Suwayomi(fake._chapters)
    http = TestClient(create_app(cfg, store, TOKEN, suwayomi), base_url="http://127.0.0.1:4568")
    return cfg, store, suwayomi, http


def series_dir(cfg):
    return cfg.suwayomi.downloads_dir / "mangas" / "Src (EN)" / "Test Series"


def files(path):
    return sorted(p.name for p in path.iterdir())


def add(http, tmp_path, output="replace", **extra):
    body = {"manga_id": 5, "preset": preset_file(tmp_path), "output": output, **extra}
    return http.post("/api/jobs", json=body)


def run_all(env):
    w = worker(env)
    while w.run_once():
        pass


def test_replace_in_place_keeps_original(env, tmp_path):
    cfg, store, suwayomi, http = env
    r = add(http, tmp_path)
    assert r.status_code == 201, r.text
    run_all(env)

    job = http.get(f"/api/jobs/{r.json()['id']}").json()
    assert job["status"] == "done" and job["output_mode"] == "replace"
    chapter = series_dir(cfg) / "Chapter 1"
    assert files(chapter) == ["001.png", "002.png", "003.png", "ComicInfo.xml"]
    assert Image.open(chapter / "001.png").size == (40, 60)  # the fake upscaler doubles
    backup = cfg.data_dir / "originals" / "1" / "Chapter 1"
    assert files(backup) == ["1.jpg", "2.jpg", "3.jpg", "ComicInfo.xml"]
    assert suwayomi.refreshed == [1, 2]
    # Nothing in the local source, and no leftovers next to the downloads.
    assert not any(cfg.suwayomi.local_source_dir.iterdir())
    assert files(series_dir(cfg)) == ["Chapter 1", "Chapter 2"]
    assert [x.name for x in store.replacements(job_id=job["id"])] == ["Chapter 1", "Chapter 2"]

    # The same settings again: up to date.
    assert add(http, tmp_path).json()["skipped"] == 2
    # Any later job reads the originals, not the processed pages.
    r = add(http, tmp_path, output="entry")
    rows = http.get(f"/api/jobs/{r.json()['id']}").json()["chapter_list"]
    assert rows[0]["source_path"] == str(backup)


def test_restore_puts_original_back(env, tmp_path):
    cfg, store, suwayomi, http = env
    (series_dir(cfg) / "Chapter 1" / ".DS_Store").write_bytes(b"junk")
    job_id = add(http, tmp_path).json()["id"]
    run_all(env)
    suwayomi.refreshed.clear()

    r = http.post(f"/api/jobs/{job_id}/restore")
    assert r.json() == {"restored": 2, "errors": []}
    # Restored without the junk file, which Suwayomi would count as a page.
    assert files(series_dir(cfg) / "Chapter 1") == ["1.jpg", "2.jpg", "3.jpg", "ComicInfo.xml"]
    assert not any((cfg.data_dir / "originals").iterdir())
    assert store.replacements() == [] and suwayomi.refreshed == [1, 2]
    assert add(http, tmp_path).json()["skipped"] == 0


def test_restore_refuses_while_running_and_changed_downloads(env, tmp_path):
    cfg, _, _, http = env
    job_id = add(http, tmp_path).json()["id"]
    assert http.post(f"/api/jobs/{job_id}/restore").status_code == 409
    run_all(env)
    (series_dir(cfg) / "Chapter 2" / "004.png").write_bytes(b"x")  # e.g. a re-download
    r = http.post(f"/api/jobs/{job_id}/restore").json()
    assert r["restored"] == 1 and "Chapter 2: the download changed" in r["errors"][0]
    assert (cfg.data_dir / "originals" / "2" / "Chapter 2").is_dir()


def test_delete_originals(env, tmp_path):
    cfg, store, _, http = env
    job_id = add(http, tmp_path).json()["id"]
    run_all(env)
    assert http.post(f"/api/jobs/{job_id}/delete-originals").json() == {"deleted": 2}
    assert not any((cfg.data_dir / "originals").iterdir())
    assert all(r.backup_path is None for r in store.replacements())
    # Those chapters can't be processed again: the originals are gone.
    assert add(http, tmp_path, output="entry").status_code == 400
    assert http.post(f"/api/jobs/{job_id}/restore").json()["restored"] == 0


def test_download_changed_after_planning_is_left_alone(env, tmp_path):
    cfg, store, _, http = env
    job_id = add(http, tmp_path, chapters="1").json()["id"]
    chapter = series_dir(cfg) / "Chapter 1"
    Image.new("RGB", (20, 30)).save(chapter / "4.jpg")
    run_all(env)
    row = store.job_chapters(job_id)[0]
    assert row["status"] == "failed" and "changed after the job was planned" in row["error"]
    assert files(chapter) == ["1.jpg", "2.jpg", "3.jpg", "4.jpg", "ComicInfo.xml"]
    assert store.replacements() == []


def test_chapters_suwayomi_is_downloading(env, tmp_path):
    cfg, store, suwayomi, http = env
    suwayomi.queue = {2}
    r = add(http, tmp_path)
    assert r.status_code == 400 and "downloading Chapter 2" in r.json()["detail"]
    assert add(http, tmp_path, output="entry").status_code == 201  # entries don't care

    job_id = add(http, tmp_path, chapters="1").json()["id"]
    suwayomi.queue = {1}  # queued again after planning
    run_all(env)
    assert "Suwayomi is downloading" in store.job_chapters(job_id)[0]["error"]
    assert files(series_dir(cfg) / "Chapter 1")[0] == "1.jpg"


def test_both_writes_entry_and_replaces(env, tmp_path):
    cfg, _, _, http = env
    add(http, tmp_path, output="both")
    run_all(env)
    entry = cfg.suwayomi.local_source_dir / "Test Series [t]" / "Ch. 1 - Chapter 1.cbz"
    assert pipeline.output_settings_hash(entry) == ROUTED.settings_hash()
    assert files(series_dir(cfg) / "Chapter 1")[0] == "001.png"
    assert add(http, tmp_path, output="both").json()["skipped"] == 2
    # A replace-only job finds the downloads up to date too.
    assert add(http, tmp_path, output="replace").json()["skipped"] == 2


def test_cbz_download_stays_a_cbz(env, tmp_path):
    cfg, _, _, http = env
    folder = series_dir(cfg) / "Chapter 1"
    cbz = folder.with_suffix(".cbz")
    with zipfile.ZipFile(cbz, "w") as zf:
        for p in sorted(folder.iterdir()):
            zf.write(p, p.name)
    for p in folder.iterdir():
        p.unlink()
    folder.rmdir()

    add(http, tmp_path, chapters="1")
    run_all(env)
    with zipfile.ZipFile(cbz) as zf:
        assert zf.namelist() == ["001.png", "002.png", "003.png", "ComicInfo.xml"]
    assert (cfg.data_dir / "originals" / "1" / "Chapter 1.cbz").is_file()


def test_redownloaded_chapter_counts_as_original(env, tmp_path):
    cfg, store, _, http = env
    add(http, tmp_path, chapters="1")
    run_all(env)
    # Suwayomi deletes and re-downloads the chapter: the download is an original again.
    chapter = series_dir(cfg) / "Chapter 1"
    for p in chapter.iterdir():
        p.unlink()
    for n in (1, 2):
        Image.new("RGB", (10, 10), (50, 50, 50)).save(chapter / f"{n}.jpg")

    r = add(http, tmp_path, chapters="1")
    assert r.json()["skipped"] == 0
    rows = http.get(f"/api/jobs/{r.json()['id']}").json()["chapter_list"]
    assert rows[0]["source_path"] == str(chapter)
    run_all(env)
    assert files(chapter) == ["001.png", "002.png"]
    # The backup now holds the re-downloaded original.
    assert files(cfg.data_dir / "originals" / "1" / "Chapter 1") == ["1.jpg", "2.jpg"]


def test_unrecorded_backup_is_never_overwritten(env, tmp_path):
    cfg, store, _, http = env
    stray = cfg.data_dir / "originals" / "1" / "Chapter 1"
    stray.mkdir(parents=True)
    (stray / "1.jpg").write_bytes(b"maybe the only original")
    job_id = add(http, tmp_path, chapters="1").json()["id"]
    run_all(env)
    assert "unrecorded backup" in store.job_chapters(job_id)[0]["error"]
    assert (stray / "1.jpg").read_bytes() == b"maybe the only original"
    assert files(series_dir(cfg) / "Chapter 1")[0] == "1.jpg"


def test_bad_output_mode(env, tmp_path):
    _, _, _, http = env
    assert add(http, tmp_path, output="sideways").status_code == 400


def test_ui_replace_and_restore(env, tmp_path):
    cfg, _, _, http = env
    form = {"preset": preset_file(tmp_path), "output": "replace", "chapters": "", "start": ""}
    r = http.post("/series/5/jobs", data=form, follow_redirects=False)
    assert r.status_code == 303, r.text
    job_url = r.headers["location"]
    run_all(env)
    page = http.get(job_url).text
    assert "Processed pages replace the chapters' downloads" in page
    assert "Restore originals" in page and "Delete originals" in page
    assert "replaced 2 chapter downloads in place" in page

    page = http.post(job_url + "/restore").text
    assert "Restored the originals of 2 chapter(s)." in page
    assert "Restore originals" not in page
    assert files(series_dir(cfg) / "Chapter 1")[0] == "1.jpg"
    assert "been replaced in place" not in http.get("/series/5").text
