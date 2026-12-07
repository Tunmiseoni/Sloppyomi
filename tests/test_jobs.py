import pytest

from sloppyomi.jobs import LEASE_SECONDS, MAX_ATTEMPTS, ChapterPlan, Store


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def store(tmp_path, clock):
    return Store(tmp_path / "db.sqlite", clock)


def plan(n, skip=False, size=100):
    return ChapterPlan(n, f"Chapter {n}", n, f"/src/{n}", f"/out/{n}.cbz", 10, size, skip)


def add_job(store, chapters, start_at=None, title="Series"):
    return store.create_job(1, title, "{}", "hash", {"m.pth": "abc"}, "/out", chapters, start_at)


def statuses(store, job_id):
    return [c["status"] for c in store.job_chapters(job_id)]


def job(store, job_id):
    return next(j for j in store.jobs() if j["id"] == job_id)


def test_leases_in_order_and_completes(store):
    job_id = add_job(store, [plan(1), plan(2, skip=True), plan(3)])
    a = store.lease("w")
    assert a.chapter_name == "Chapter 1" and a.models == {"m.pth": "abc"}
    assert job(store, job_id)["status"] == "running"
    b = store.lease("w")
    assert b.chapter_name == "Chapter 3"
    assert store.lease("w") is None
    assert store.complete(a.token, 500, 12.0)
    assert store.complete(b.token, 500, 12.0)
    assert statuses(store, job_id) == ["done", "skipped", "done"]
    assert job(store, job_id)["status"] == "done"


def test_all_skipped_job_is_done_immediately(store):
    job_id = add_job(store, [plan(1, skip=True)])
    assert job(store, job_id)["status"] == "done"


def test_expired_lease_goes_back_and_old_token_is_refused(store, clock):
    job_id = add_job(store, [plan(1)])
    old = store.lease("sleepy")
    clock.now += LEASE_SECONDS + 1
    new = store.lease("other")
    assert new is not None and new.chapter_row == old.chapter_row
    assert not store.heartbeat(old.token, 5)
    assert not store.complete(old.token, 1, 1)
    assert store.complete(new.token, 1, 1)
    assert statuses(store, job_id) == ["done"]


def test_heartbeat_extends_lease(store, clock):
    add_job(store, [plan(1)])
    lease = store.lease("w")
    for _ in range(5):
        clock.now += LEASE_SECONDS - 10
        assert store.heartbeat(lease.token, 3)
    assert store.get_lease(lease.token) is not None


def test_failures_retry_then_give_up(store):
    job_id = add_job(store, [plan(1)])
    for attempt in range(1, MAX_ATTEMPTS + 1):
        lease = store.lease("w")
        assert lease is not None, attempt
        store.fail(lease.token, "boom")
    assert store.lease("w") is None
    chapter = store.job_chapters(job_id)[0]
    assert chapter["status"] == "failed" and chapter["error"] == "boom"
    assert job(store, job_id)["status"] == "failed"


def test_fail_without_retry(store):
    job_id = add_job(store, [plan(1), plan(2)])
    store.fail(store.lease("w").token, "no model", retry=False)
    assert statuses(store, job_id) == ["failed", "pending"]


def test_cancel_stops_worker_and_frees_chapters(store):
    job_id = add_job(store, [plan(1), plan(2)])
    lease = store.lease("w")
    assert store.cancel_job(job_id)
    assert not store.heartbeat(lease.token, 1)
    assert store.get_lease(lease.token) is None
    assert store.lease("w") is None
    assert not store.cancel_job(job_id)


def test_start_time_waits_without_blocking_later_jobs(store, clock):
    later = add_job(store, [plan(1)], start_at=clock.now + 3600, title="Tonight")
    now = add_job(store, [plan(2)], title="Now")
    assert store.lease("w").job_id == now
    assert store.lease("w") is None
    clock.now += 3600
    assert store.lease("w").job_id == later


def test_output_ratio_and_pending_bytes(store):
    add_job(store, [plan(n, size=100) for n in range(1, 5)])
    assert store.pending_bytes() == 400
    assert store.output_ratio("hash") is None
    for _ in range(3):
        store.complete(store.lease("w").token, 350, 1)
    assert store.output_ratio("hash") == pytest.approx(3.5)
    assert store.pending_bytes() == 100


def test_workers_and_hash_cache(store, tmp_path):
    store.worker_seen("mac", "mps", 8192)
    store.worker_seen("mac", "mps", 8192)
    assert [w["name"] for w in store.workers()] == ["mac"]
    model = tmp_path / "m.pth"
    model.write_bytes(b"weights")
    assert store.cached_hash(model) is None
    store.store_hash(model, "abc")
    assert store.cached_hash(model) == "abc"
    model.write_bytes(b"new weights!")
    assert store.cached_hash(model) is None
