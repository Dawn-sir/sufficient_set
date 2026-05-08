from __future__ import annotations

import argparse
from collections.abc import Sequence

from sufficient_core_rex.runtime_mmrotate import add_single_image_arguments, run_single_image_command


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Root entry for sufficient-region evaluation.",
    )
    subparsers = parser.add_subparsers(dest="command")

    single_image = subparsers.add_parser(
        "single-image",
        help="Run sufficient-region analysis for one image.",
    )
    add_single_image_arguments(single_image)
    single_image.set_defaults(handler=run_single_image_command)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if not hasattr(args, "handler"):
        parser.print_help()
        return 1
    args.handler(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
