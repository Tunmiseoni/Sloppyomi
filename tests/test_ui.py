import io
import random
import sqlite3
import zipfile

import numpy as np
from PIL import Image

from sloppyomi import planner, ui
from sloppyomi.chapters import StoredChapter
from sloppyomi.jobs import Store
from tests.test_pipeline import ROUTED
from tests.test_worker_api import MANGA, env, preset_file, worker  # noqa: F401

SAME_SITE = {"Sec-Fetch-Site": "same-origin"}


def library(suwayomi):
    suwayomi.library = lambda: [MANGA]
    return suwayomi


def save_routed(store):
    return store.save_preset(None, "t", ROUTED.model_dump_json())


# --- request guard ---


def test_cross_site_and_rebinding_requests_are_refused(env, tmp_path):  # noqa: F811
    _, _, _, http = env
    body = {"manga_id": 5, "preset": preset_file(tmp_path)}
    r = http.post("/api/jobs", json=body, headers={"Origin": "https://evil.example"})
    assert r.status_code == 403
    r = http.post("/api/jobs", json=body, headers={"Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 403
    assert http.get("/api/jobs", headers={"Host": "evil.example"}).status_code == 421
    # Same-site form posts and plain API clients (the CLI) are fine.
    assert http.post("/api/jobs", json=body, headers=SAME_SITE).status_code == 201
    r = http.post("/api/jobs", json=body, headers={"Origin": "http://127.0.0.1:4568"})
    assert r.status_code == 201


def test_worker_api_ignores_host_check(env):  # noqa: F811
    _, _, _, http = env
    r = http.post(
        "/api/worker/lease",
        json={"name": "x", "device": "cpu"},
        headers={"Host": "10.0.0.5:4568", "Authorization": "Bearer secret"},
    )
    assert r.status_code == 204


# --- pages ---


def test_series_pages(env):  # noqa: F811
    _, _, suwayomi, http = env
    library(suwayomi)
    r = http.get("/series")
    assert r.status_code == 200 and "Test Series" in r.text and "2 chapters downloaded" in r.text
    r = http.get("/series/5")
    assert r.status_code == 200
    assert r.text.count('name="sample_chapter"') == 3
    assert "Manga 2x (starter)" in r.text
    r = http.get("/series/5/sample", params={"slot": 1, "chapter": 2, "page_no": 3})
    assert 'id="sample-1"' in r.text and "Page 3 of 3" in r.text
    r = http.get("/series/5/page", params={"chapter": 2, "page": "3.jpg"})
    assert r.headers["content-type"] == "image/jpeg"
    assert http.get("/series/5/page", params={"chapter": 2, "page": "../x"}).status_code == 404


def test_jobs_pages(env, tmp_path):  # noqa: F811
    _, _, _, http = env
    http.post("/api/jobs", json={"manga_id": 5, "preset": preset_file(tmp_path)})
    r = http.get("/jobs")
    assert r.status_code == 200 and "Test Series" in r.text and "0 / 6" in r.text
    r = http.get("/jobs/1")
    assert "Test Series [t]" in r.text and "Chapter 2" in r.text
    r = http.post("/jobs/1/cancel", headers=SAME_SITE, follow_redirects=False)
    assert r.status_code == 303
    assert "Cancelled" in http.get("/jobs/1").text


# --- previews ---


def test_preview_runs_first_and_estimates(env):  # noqa: F811
    cfg, store, _, http = env
    saved = save_routed(store)
    # A job queued earlier still waits behind the preview.
    http.post("/api/jobs", json={"manga_id": 5, "preset": "t"})
    r = http.post(
        "/series/5/preview",
        data={
            "preset": f"saved:{saved}",
            "sample_chapter": ["1", "2"],
            "sample_page": ["1.jpg", "3.jpg"],
        },
        headers=SAME_SITE,
        follow_redirects=False,
    )
    assert r.status_code == 303, r.text
    url = r.headers["location"]
    preview_id = int(url.rsplit("/", 1)[1])
    assert "Processing sample pages: 0 of 2" in http.get(url).text

    w = worker(env)
    assert w.run_once() and w.run_once()
    rows = store.job_chapters(preview_id)
    assert [r["status"] for r in rows] == ["done", "done"]
    assert all(c["status"] == "pending" for c in store.job_chapters(1))
    with zipfile.ZipFile(rows[0]["output_path"]) as zf:
        assert zf.namelist() == ["1.png"]  # one page, no ComicInfo.xml

    page = http.get(url).text
    assert "Processing" not in page and "per page" in page
    assert 'class="compare"' in page
    before = http.get(f"{url}/0/before")
    after = http.get(f"{url}/1/after/0")
    assert before.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(after.content)).size == (40, 60)
    assert http.get(f"{url}/1/after/1").status_code == 404

    estimate = ui.preview_estimate(store.job(preview_id), rows)
    assert estimate["measured"] == 2 and estimate["pages"] == 6
    assert estimate["output_bytes"] > 0
    # Previews are not jobs.
    assert [j["id"] for j in store.jobs()] == [1]

    r = http.post(f"{url}/start", data={"chapters": "2"}, headers=SAME_SITE, follow_redirects=False)
    assert r.status_code == 303
    new_job = store.job(int(r.headers["location"].rsplit("/", 1)[1]))
    assert new_job["kind"] == "job" and new_job["settings_hash"] == ROUTED.settings_hash()
    assert len(store.job_chapters(new_job["id"])) == 1


def test_preview_bad_page_rerenders_with_error(env):  # noqa: F811
    _, _, _, http = env
    r = http.post(
        "/series/5/preview",
        data={"preset": "starter:manga-2x", "sample_chapter": ["1"], "sample_page": ["9.jpg"]},
        headers=SAME_SITE,
    )
    assert r.status_code == 400
    # The starter's models aren't in the test models folder.
    assert "model not found" in r.text


def test_previews_still_run_when_disk_is_low(env, monkeypatch):  # noqa: F811
    cfg, store, _, http = env
    save_routed(store)
    http.post("/api/jobs", json={"manga_id": 5, "preset": "t"})
    monkeypatch.setattr(planner, "low_disk", lambda cfg: "low disk space")
    headers = {"Authorization": "Bearer secret"}
    hello = {"name": "x", "device": "cpu"}
    r = http.post("/api/worker/lease", json=hello, headers=headers)
    assert r.status_code == 204 and r.headers["X-Reason"] == "low disk space"
    planner.create_preview(cfg, store, env[2], 5, ROUTED, [(1, "2.jpg")])
    r = http.post("/api/worker/lease", json=hello, headers=headers)
    assert r.status_code == 200 and r.json()["pages"] == 1


def test_old_previews_are_pruned(env):  # noqa: F811
    cfg, store, suwayomi, _ = env
    first = planner.create_preview(cfg, store, suwayomi, 5, ROUTED, [(1, "1.jpg")])
    store.cancel_job(first)
    folder = cfg.data_dir / "previews"
    old = store.job(first)["output_dir"]
    (folder / old.rsplit("/", 1)[1]).mkdir(parents=True)
    store.clock = lambda: 10**10
    planner.create_preview(cfg, store, suwayomi, 5, ROUTED, [(1, "1.jpg")])
    [kept] = store.jobs(kind="preview")
    assert kept["output_dir"] != old
    assert not (folder / old.rsplit("/", 1)[1]).exists()


def test_pick_samples_prefers_a_colour_page(tmp_path):
    folders = []
    for n in (1, 2):
        folder = tmp_path / f"c{n}"
        folder.mkdir()
        for p in range(1, 6):
            colour = (n, p) == (1, 3)
            Image.new("RGB", (20, 20), (200, 30, 30) if colour else (90, 90, 90)).save(
                folder / f"{p}.png"
            )
        folders.append(StoredChapter(folder))
    picks = planner.pick_samples(folders, rng=random.Random(1))
    assert len(picks) == 3 and len(set(picks)) == 3
    assert picks[0] == (folders[0], "3.png")
    assert all(s.page(name).grayscale for s, name in picks[1:])


def test_pick_samples_skips_blank_pages(tmp_path):
    """Random picks avoid pages far smaller than their chapter's typical page."""
    rng = np.random.default_rng(0)
    folder = tmp_path / "c"
    folder.mkdir()
    for p in range(1, 11):
        if p in (1, 2, 3, 4):  # blank (credits, filler): tiny files
            Image.new("L", (64, 64), 255).save(folder / f"{p:02d}.png")
        else:  # drawn pages: noise compresses poorly, so the files are large
            Image.fromarray(rng.integers(0, 256, (64, 64), dtype=np.uint8)).save(
                folder / f"{p:02d}.png"
            )
    stored = StoredChapter(folder)
    for seed in range(20):
        picks = planner.pick_samples([stored], rng=random.Random(seed))
        assert {name for _, name in picks}.isdisjoint({"01.png", "02.png", "03.png", "04.png"})


# --- preset editor ---


def test_form_data_and_ops():
    data = ui.form_data(
        [
            ("name", " Mine "),
            ("id", "4"),
            ("steps.0.type", "route"),
            ("steps.0.grayscale.0.type", "upscale"),
            ("steps.0.grayscale.0.model", "bw.pth"),
            ("steps.0.grayscale.0.tile", "512"),
            ("steps.1.type", "resize"),
            ("steps.1.scale", ""),
            ("steps.2.type", "encode"),
            ("steps.2.lossless", "true"),
        ]
    )
    assert data == {
        "name": "Mine",
        "steps": [
            {"type": "route", "grayscale": [{"type": "upscale", "model": "bw.pth", "tile": "512"}]},
            {"type": "resize"},
            {"type": "encode", "lossless": "true"},
        ],
    }
    ui.apply_op(data, "add:steps:upscale", ["m.pth"])
    assert [s["type"] for s in data["steps"]] == ["route", "resize", "upscale", "encode"]
    ui.apply_op(data, "add:steps.0.colour:resize", [])
    assert data["steps"][0]["colour"][0]["type"] == "resize"
    ui.apply_op(data, "up:steps.2", [])
    assert [s["type"] for s in data["steps"]] == ["route", "upscale", "resize", "encode"]
    ui.apply_op(data, "down:steps.2", [])  # encode stays last
    assert data["steps"][3]["type"] == "encode"
    ui.apply_op(data, "remove:steps.0.grayscale.0", [])
    assert data["steps"][0]["grayscale"] == []
    for bad in ("remove:steps.3", "add:steps.0.colour:route", "add:steps:encode"):
        try:
            ui.apply_op(data, bad, [])
        except ValueError:
            continue
        raise AssertionError(bad)


def test_editor_saves_presets(env):  # noqa: F811
    _, store, _, http = env
    assert "bw.pth" in http.get("/presets/new").text
    form = {
        "name": "Mine",
        "steps.0.type": "upscale",
        "steps.0.model": "bw.pth",
        "steps.0.tile": "512",
        "steps.0.overlap": "32",
        "steps.1.type": "encode",
        "steps.1.format": "png",
    }
    r = http.post(
        "/presets/editor",
        data={**form, "op": "add:steps:resize"},
        headers={**SAME_SITE, "HX-Request": "true"},
    )
    assert r.status_code == 200 and r.text.lstrip().startswith("<form")
    assert 'name="steps.1.type" value="resize"' in r.text

    bad = http.post(
        "/presets/editor", data={**form, "steps.0.overlap": "400", "op": "save"}, headers=SAME_SITE
    )
    assert bad.status_code == 400 and "Step 1, upscale" not in bad.text
    assert "Step 1: overlap must be less than half the tile size" in bad.text

    r = http.post(
        "/presets/editor", data={**form, "op": "save"}, headers=SAME_SITE, follow_redirects=False
    )
    assert r.status_code == 303
    saved = store.preset_by_name("mine")
    assert '"tile":512' in saved["preset_json"]
    assert "Mine" in http.get("/presets").text

    dup = http.post("/presets/editor", data={**form, "op": "save"}, headers=SAME_SITE)
    assert dup.status_code == 400 and "already exists" in dup.text
    starter = http.post(
        "/presets/editor", data={**form, "name": "manga 2x", "op": "save"}, headers=SAME_SITE
    )
    assert "belongs to a starter preset" in starter.text

    # Saved presets can be used by name from the CLI.
    r = http.post("/api/jobs", json={"manga_id": 5, "preset": "Mine"})
    assert r.status_code == 201, r.text

    r = http.post(f"/presets/{saved['id']}/delete", headers=SAME_SITE, follow_redirects=False)
    assert r.status_code == 303 and store.presets() == []


def test_copying_a_starter(env):  # noqa: F811
    _, _, _, http = env
    r = http.get("/presets/new", params={"copy": "starter:manga-2x"})
    assert 'value="Manga 2x copy"' in r.text
    assert "2x_MangaJaNai_1200p_V1_ESRGAN_70k.pth (not in the models folder)" in r.text


# --- storage ---


def test_old_database_is_migrated(tmp_path):
    path = tmp_path / "old.db"
    db = sqlite3.connect(path)
    db.executescript(
        """CREATE TABLE jobs (id INTEGER PRIMARY KEY, manga_id INTEGER NOT NULL,
               title TEXT NOT NULL, preset_json TEXT NOT NULL, settings_hash TEXT NOT NULL,
               models_json TEXT NOT NULL, output_dir TEXT NOT NULL, status TEXT NOT NULL,
               start_at REAL, created_at REAL NOT NULL, finished_at REAL, error TEXT);
           CREATE TABLE job_chapters (id INTEGER PRIMARY KEY, job_id INTEGER NOT NULL,
               position INTEGER NOT NULL, chapter_id INTEGER NOT NULL, name TEXT NOT NULL,
               number REAL NOT NULL, source_path TEXT NOT NULL, output_path TEXT NOT NULL,
               pages INTEGER NOT NULL, source_bytes INTEGER NOT NULL, status TEXT NOT NULL,
               attempts INTEGER NOT NULL DEFAULT 0, lease_token TEXT UNIQUE, worker TEXT,
               lease_expires REAL, progress INTEGER NOT NULL DEFAULT 0, output_bytes INTEGER,
               seconds REAL, error TEXT);
           INSERT INTO jobs VALUES (1, 5, 'Old', '{"name": "p"}', 'h', '{}', '/o', 'done',
               NULL, 0, 1, NULL);"""
    )
    db.close()
    store = Store(path)
    [job] = store.jobs()
    assert job["kind"] == "job" and job["preset_name"] == "p"
