"""Command-line entry point."""

import argparse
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

    try:
        cfg = config.load(args.config)
        preset = pipeline.load_preset(args.preset)
    except (config.ConfigError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1

    pages = pipeline.folder_pages(args.chapter)
    if not pages:
        print(f"error: no images in {args.chapter}", file=sys.stderr)
        return 1
    output = args.output or cfg.data_dir / "out" / f"{args.chapter.name}.cbz"
    upscaler = upscale.ModelUpscaler(cfg.models_dir)
    print(f"preset {preset.name} ({preset.settings_hash()}), {len(pages)} pages, {upscaler.device}")

    start = time.perf_counter()
    last = start

    def progress(i: int, page) -> None:
        nonlocal last
        now = time.perf_counter()
        kind = "gray " if page.grayscale else "colour"
        w, h = page.image.size
        print(f"  [{i + 1}/{len(pages)}] {page.name} {kind} {w}x{h}  {now - last:.1f} s")
        last = now

    pipeline.run_chapter(
        preset, pages, output, upscaler, work_dir=cfg.data_dir / "tmp", on_page=progress
    )
    total = time.perf_counter() - start
    in_mb = sum(p.stat().st_size for p in pages) / 2**20
    out_mb = output.stat().st_size / 2**20
    print(f"done   {total:.0f} s, {in_mb:.1f} MB -> {out_mb:.1f} MB: {output}")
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
    run.add_argument("chapter", type=Path, help="folder of page images")
    run.add_argument("--preset", required=True, help="starter preset key or preset JSON file")
    run.add_argument("-o", "--output", type=Path, help="output .cbz (default: data_dir/out/)")
    run.set_defaults(func=cmd_run)

    presets = sub.add_parser("presets", help="print the starter presets as JSON")
    presets.set_defaults(func=cmd_presets)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
