"""Command-line entry point."""

import argparse
import contextlib
import sys
from pathlib import Path

from sloppyomi import __version__, config


def cmd_check(args: argparse.Namespace) -> int:
    """Load the config and report whether each configured folder exists."""
    try:
        cfg = config.load(args.config)
    except config.ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    folders = {
        "suwayomi.downloads_dir": cfg.suwayomi.downloads_dir,
        "suwayomi.local_source_dir": cfg.suwayomi.local_source_dir,
        "paths.models_dir": cfg.models_dir,
    }
    ok = True
    for name, path in folders.items():
        exists = path.is_dir()
        ok &= exists
        print(f"{'ok     ' if exists else 'MISSING'}  {name} = {path}")
    print(f"         suwayomi.url = {cfg.suwayomi.url}")
    return 0 if ok else 1


def cmd_upscale(args: argparse.Namespace) -> int:
    """Upscale one image and report time and peak memory (a feasibility test)."""
    from PIL import Image

    from sloppyomi import upscale

    try:
        model_path = args.model
        if not model_path.is_file():
            model_path = upscale.find_model(str(args.model), config.load(args.config).models_dir)
    except (config.ConfigError, FileNotFoundError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    device = upscale.pick_device()
    model = upscale.load_model(model_path, device, half=not args.full_precision)
    print(
        f"model  {model_path.name}: {model.architecture.name} x{model.scale}, "
        f"{model.dtype}, {device}"
    )

    image = Image.open(args.image)
    image.load()
    if args.verify:
        diff = upscale.verify_tile(model, image, args.tile)
        print(f"verify one {args.tile} px tile vs CPU fp32: mean abs diff {diff:.2f}")
        if diff > 2:
            print("error: output differs from the CPU; not trusting this device", file=sys.stderr)
            return 1
    out, stats = upscale.upscale_image(model, image, args.tile, args.overlap)
    output = args.output or args.image.with_name(f"{args.image.stem}.{model_path.stem}.png")
    out.save(output)

    megapixels = image.width * image.height / 1e6
    print(f"input  {image.width}x{image.height} {image.mode} ({megapixels:.2f} MP)")
    print(f"output {out.width}x{out.height} -> {output}")
    print(
        f"time   {stats.seconds:.1f} s ({stats.seconds / megapixels:.1f} s/MP), "
        f"{stats.tiles} tiles of {args.tile} px, overlap {args.overlap}"
    )
    print(f"memory peak GPU {stats.peak_gpu_mb:.0f} MB, peak RSS {stats.peak_rss_mb:.0f} MB")
    return 0


def cmd_presets(args: argparse.Namespace) -> int:
    """Print the starter presets as JSON (a template for custom preset files)."""
    from sloppyomi.pipeline import STARTER_PRESETS

    for key, preset in STARTER_PRESETS.items():
        print(f"# {key}  (settings hash {preset.settings_hash()})")
        print(preset.model_dump_json(indent=2))
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    """Run a preset over one chapter folder and write a CBZ."""
    import time

    from sloppyomi import pipeline, upscale
    from sloppyomi.chapters import StoredChapter

    try:
        cfg = config.load(args.config)
        preset = pipeline.load_preset(args.preset)
    except (config.ConfigError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    stored = StoredChapter(args.chapter)
    count = len(stored.page_names())
    if not count:
        print(f"error: no images in {args.chapter}", file=sys.stderr)
        return 1
    output = args.output or cfg.data_dir / "out" / f"{args.chapter.stem}.cbz"
    upscaler = upscale.ModelUpscaler(cfg.models_dir)
    print(f"preset {preset.name} ({preset.settings_hash()}), {count} pages, {upscaler.device}")

    start = time.perf_counter()
    last = start

    def progress(i: int, page) -> None:
        nonlocal last
        now = time.perf_counter()
        kind = "gray " if page.grayscale else "colour"
        w, h = page.image.size
        print(f"  [{i + 1}/{count}] {page.name} {kind} {w}x{h}  {now - last:.1f} s")
        last = now

    comic_info = stored.comic_info()
    pipeline.run_chapter(
        preset,
        stored.pages(),
        output,
        upscaler,
        work_dir=cfg.data_dir / "tmp",
        extra_files={"ComicInfo.xml": comic_info} if comic_info else None,
        settings_hash=preset.settings_hash(),
        on_page=progress,
    )
    total = time.perf_counter() - start
    in_mb = stored.size_bytes() / 2**20
    out_mb = output.stat().st_size / 2**20
    print(f"done   {total:.0f} s, {in_mb:.1f} MB -> {out_mb:.1f} MB: {output}")
    return 0


def cmd_series(args: argparse.Namespace) -> int:
    """List library series that have chapters on disk."""
    from sloppyomi import chapters, suwayomi

    try:
        cfg = config.load(args.config)
        library = suwayomi.Client(cfg.suwayomi.url).library()
    except (config.ConfigError, suwayomi.SuwayomiError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    rows = []
    for manga in library:
        folder = chapters.manga_dir(cfg.suwayomi.downloads_dir, manga)
        if folder.is_dir():
            count = sum(1 for p in folder.iterdir() if p.is_dir() or p.suffix == ".cbz")
            if count:
                rows.append((manga, count))
    for manga, count in sorted(rows, key=lambda r: r[0].title.lower()):
        print(f"{manga.id:6}  {count:4} ch  {manga.title}  ({manga.source_dir})")
    print(f"{len(rows)} series with downloads, of {len(library)} in the library")
    return 0


def cmd_process(args: argparse.Namespace) -> int:
    """Run a preset over a series' downloaded chapters into the local source."""
    import time

    from sloppyomi import chapters, local, pipeline, planner, suwayomi, upscale

    try:
        cfg = config.load(args.config)
        preset = pipeline.load_preset(args.preset)
        low, high = planner.parse_range(args.chapters)
        client = suwayomi.Client(cfg.suwayomi.url)
        manga = client.manga(args.manga_id)
        chapter_list = client.chapters(args.manga_id)
    except (config.ConfigError, ValueError, planner.PlanError, suwayomi.SuwayomiError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    on_disk = chapters.downloaded(cfg.suwayomi.downloads_dir, manga, chapter_list)
    selected = [s for s in on_disk if low <= s.chapter.number <= high]
    flagged = sum(c.is_downloaded for c in chapter_list)
    if flagged != len(on_disk):
        print(f"note: Suwayomi flags {flagged} chapters as downloaded; {len(on_disk)} are on disk")
    if not selected:
        print("error: no downloaded chapters in that range", file=sys.stderr)
        return 1

    try:
        cover = client.thumbnail(manga.id)
    except suwayomi.SuwayomiError as e:
        print(f"warning: no cover: {e}")
        cover = None
    folder = local.write_series(cfg.suwayomi.local_source_dir, manga, preset.name, cover)
    names = local.chapter_file_names(chapter_list)
    upscaler = upscale.ModelUpscaler(cfg.models_dir)
    print(f"{manga.title}: {len(selected)} chapters, preset {preset.name}, {upscaler.device}")
    print(f"output {folder}")

    for n, stored in enumerate(selected, 1):
        output = folder / names[stored.chapter.id]
        if pipeline.output_settings_hash(output) == preset.settings_hash():
            print(f"[{n}/{len(selected)}] {output.name}: up to date, skipping")
            continue
        count = len(stored.page_names())
        start = time.perf_counter()
        comic_info = stored.comic_info()
        pipeline.run_chapter(
            preset,
            stored.pages(),
            output,
            upscaler,
            work_dir=cfg.data_dir / "tmp",
            extra_files={"ComicInfo.xml": comic_info} if comic_info else None,
            settings_hash=preset.settings_hash(),
            on_page=lambda i, page, count=count: print(
                f"  page {i + 1}/{count}", end="\r", flush=True
            ),
        )
        took = time.perf_counter() - start
        print(f"[{n}/{len(selected)}] {output.name}: {count} pages in {took:.0f} s")
    return 0


def _store(cfg):
    from sloppyomi.jobs import Store

    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    return Store(cfg.data_dir / "sloppyomi.db")


def _supervise_worker(args: argparse.Namespace, stop) -> None:
    """Run `sloppyomi worker` as a child process, restarting it if it exits."""
    import subprocess

    command = [sys.executable, "-m", "sloppyomi.cli"]
    if args.config:
        command += ["--config", str(args.config)]
    command += ["worker", "--exit-with-parent"]
    while not stop.is_set():
        proc = subprocess.Popen(command)
        while proc.poll() is None and not stop.is_set():
            stop.wait(1)
        if stop.is_set():
            proc.terminate()
            proc.wait(timeout=30)
            return
        print(f"worker exited with {proc.returncode}; restarting in 5 s", file=sys.stderr)
        stop.wait(5)


def cmd_serve(args: argparse.Namespace) -> int:
    """Run the web server (and, by default, a local worker)."""
    import threading

    import uvicorn

    from sloppyomi import web

    try:
        cfg = config.load(args.config)
    except config.ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    if not web.is_loopback(cfg.server.host):
        print(
            f"error: server.host = {cfg.server.host}: the job API has no login yet, "
            "so only loopback addresses are allowed",
            file=sys.stderr,
        )
        return 1

    app = web.create_app(cfg, _store(cfg), config.worker_token(cfg))
    print(f"web UI at {cfg.server.url}")
    stop = threading.Event()
    supervisor = None
    if cfg.server.local_worker and not args.no_worker:
        supervisor = threading.Thread(target=_supervise_worker, args=(args, stop), daemon=True)
        supervisor.start()
    try:
        # Live pages hold event streams open; don't wait on them at shutdown.
        uvicorn.run(
            app,
            host=cfg.server.host,
            port=cfg.server.port,
            log_level="warning",
            timeout_graceful_shutdown=3,
        )
    finally:
        stop.set()
        if supervisor:
            supervisor.join(timeout=35)
    return 0


def _exit_with_parent() -> None:
    """Exit when the supervising server goes away, even if it was killed outright."""
    import os
    import threading

    parent = os.getppid()

    def watch() -> None:
        while os.getppid() == parent:
            threading.Event().wait(2)
        os._exit(0)

    threading.Thread(target=watch, daemon=True).start()


def cmd_worker(args: argparse.Namespace) -> int:
    """Lease chapters from the server and process them, until interrupted."""
    import logging

    from sloppyomi.worker import ServerClient, Worker

    try:
        cfg = config.load(args.config)
    except config.ConfigError as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    logging.basicConfig(level=logging.INFO, format="%(asctime)s worker: %(message)s")
    # httpx logs every request at INFO, including lease tokens in URLs.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    client = ServerClient(args.server or cfg.server.url, args.token or config.worker_token(cfg))
    worker = Worker(client, cfg.models_dir, cfg.data_dir / "tmp")
    if args.exit_with_parent:
        _exit_with_parent()
    with contextlib.suppress(KeyboardInterrupt):
        worker.run_forever()
    return 0


def _api(args: argparse.Namespace):
    import httpx

    cfg = config.load(args.config)
    return httpx.Client(base_url=cfg.server.url, timeout=600)


def _api_error(r) -> str:
    try:
        return r.json().get("detail", r.text)
    except ValueError:
        return r.text


def _fmt_time(ts: float | None) -> str:
    import datetime as dt

    return dt.datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else "-"


def cmd_job(args: argparse.Namespace) -> int:
    """Add, list, show or cancel jobs, or undo replacing downloads, on the running server."""
    import httpx

    try:
        with _api(args) as api:
            if args.job_command == "add":
                r = api.post(
                    "/api/jobs",
                    json={
                        "manga_id": args.manga_id,
                        "preset": args.preset,
                        "chapters": args.chapters,
                        "start": args.at,
                        "output": args.output,
                    },
                )
                if r.status_code != 201:
                    print(f"error: {_api_error(r)}", file=sys.stderr)
                    return 1
                job = r.json()
                todo = job["chapters"] - job["skipped"]
                when = f", starts {_fmt_time(job['start_at'])}" if job["start_at"] else ""
                print(f"job {job['id']}: {todo} chapters queued, {job['skipped']} up to date{when}")
            elif args.job_command == "list":
                for job in api.get("/api/jobs").json():
                    c = job["chapters"]
                    finished = c.get("done", 0) + c.get("skipped", 0)
                    print(
                        f"{job['id']:4}  {job['status']:9}  {finished}/{sum(c.values())} ch"
                        f"  {job['title']}"
                        + (f"  (starts {_fmt_time(job['start_at'])})" if job["start_at"] else "")
                        + (f"  [{job['error']}]" if job["error"] else "")
                    )
            elif args.job_command == "show":
                r = api.get(f"/api/jobs/{args.job_id}")
                if r.status_code != 200:
                    print(f"error: {_api_error(r)}", file=sys.stderr)
                    return 1
                job = r.json()
                print(
                    f"job {job['id']}: {job['title']} ({job['status']}, "
                    f"output: {job['output_mode']})"
                )
                for ch in job["chapter_list"]:
                    extra = ""
                    if ch["status"] == "leased":
                        extra = f"  page {ch['progress']}/{ch['pages']} on {ch['worker']}"
                    elif ch["status"] == "done" and ch["seconds"]:
                        extra = f"  {ch['seconds']:.0f} s"
                    elif ch["error"]:
                        extra = f"  {ch['error']}"
                    print(f"  {ch['status']:8} {ch['name']}{extra}")
            elif args.job_command == "cancel":
                r = api.post(f"/api/jobs/{args.job_id}/cancel")
                if r.status_code != 204:
                    print(f"error: {_api_error(r)}", file=sys.stderr)
                    return 1
                print(f"job {args.job_id} cancelled")
            elif args.job_command == "restore":
                r = api.post(f"/api/jobs/{args.job_id}/restore")
                if r.status_code != 200:
                    print(f"error: {_api_error(r)}", file=sys.stderr)
                    return 1
                result = r.json()
                print(f"restored the originals of {result['restored']} chapter(s)")
                for error in result["errors"]:
                    print(f"  not restored: {error}", file=sys.stderr)
                return 1 if result["errors"] else 0
            elif args.job_command == "delete-originals":
                r = api.post(f"/api/jobs/{args.job_id}/delete-originals")
                if r.status_code != 200:
                    print(f"error: {_api_error(r)}", file=sys.stderr)
                    return 1
                print(f"deleted the kept originals of {r.json()['deleted']} chapter(s)")
    except (config.ConfigError, httpx.HTTPError) as e:
        print(f"error: {e} (is `sloppyomi serve` running?)", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sloppyomi")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=f"config file (default: ${config.ENV_VAR} or {config.DEFAULT_PATH})",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="validate the config and configured folders")
    check.set_defaults(func=cmd_check)

    up = sub.add_parser("upscale", help="upscale one image and report speed and memory")
    up.add_argument("image", type=Path)
    up.add_argument("--model", type=Path, required=True, help="model file, or a name in models_dir")
    up.add_argument("-o", "--output", type=Path, help="output file (default: next to the input)")
    up.add_argument("--tile", type=int, default=512, help="tile size in input pixels")
    up.add_argument("--overlap", type=int, default=128, help="tile overlap in input pixels")
    up.add_argument(
        "--verify", action="store_true", help="first check one tile against the CPU in fp32"
    )
    up.add_argument("--full-precision", action="store_true", help="run in fp32 instead of fp16")
    up.set_defaults(func=cmd_upscale)

    run = sub.add_parser("run", help="run a preset over one chapter folder, writing a CBZ")
    run.add_argument("chapter", type=Path, help="folder of page images, or a CBZ")
    run.add_argument("--preset", required=True, help="starter preset key or preset JSON file")
    run.add_argument("-o", "--output", type=Path, help="output .cbz (default: data_dir/out/)")
    run.set_defaults(func=cmd_run)

    presets = sub.add_parser("presets", help="print the starter presets as JSON")
    presets.set_defaults(func=cmd_presets)

    series = sub.add_parser("series", help="list library series with downloaded chapters")
    series.set_defaults(func=cmd_series)

    proc = sub.add_parser("process", help="run a preset over a series into the local source")
    proc.add_argument("manga_id", type=int, help="Suwayomi manga id (see `series`)")
    proc.add_argument("--preset", required=True, help="starter preset key or preset JSON file")
    proc.add_argument("--chapters", help="chapter number or range, e.g. 5 or 1-10 (default: all)")
    proc.set_defaults(func=cmd_process)

    serve = sub.add_parser("serve", help="run the server and a local worker")
    serve.add_argument("--no-worker", action="store_true", help="don't start a local worker")
    serve.set_defaults(func=cmd_serve)

    work = sub.add_parser("worker", help="process chapters leased from a server")
    work.add_argument("--server", help="server URL (default: from config)")
    work.add_argument("--token", help="worker token (default: $SLOPPYOMI_TOKEN or local token)")
    work.add_argument("--exit-with-parent", action="store_true", help=argparse.SUPPRESS)
    work.set_defaults(func=cmd_worker)

    job = sub.add_parser("job", help="manage jobs on the running server")
    job_sub = job.add_subparsers(dest="job_command", required=True)
    add = job_sub.add_parser("add", help="queue a preset over a series")
    add.add_argument("manga_id", type=int)
    add.add_argument(
        "--preset", required=True, help="starter preset key, saved preset name, or JSON file"
    )
    add.add_argument("--chapters", help="chapter number or range (default: all downloaded)")
    add.add_argument("--at", help="start time: HH:MM (next occurrence) or ISO date-time")
    add.add_argument(
        "--output",
        choices=["entry", "replace", "both"],
        default="entry",
        help="write to a new local-source entry (default), replace the downloads "
        "in place (originals kept), or both",
    )
    job_sub.add_parser("list", help="list jobs")
    show = job_sub.add_parser("show", help="show a job's chapters")
    show.add_argument("job_id", type=int)
    cancel = job_sub.add_parser("cancel", help="cancel a job")
    cancel.add_argument("job_id", type=int)
    restore = job_sub.add_parser(
        "restore", help="put back the originals of downloads a job replaced"
    )
    restore.add_argument("job_id", type=int)
    forget = job_sub.add_parser(
        "delete-originals", help="delete the kept originals of downloads a job replaced"
    )
    forget.add_argument("job_id", type=int)
    job.set_defaults(func=cmd_job)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
