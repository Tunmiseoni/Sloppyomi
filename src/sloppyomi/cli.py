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
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
