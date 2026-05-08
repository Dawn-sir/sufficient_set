from __future__ import annotations

import argparse
import json
from pathlib import Path

from disturb_reporting import generate_final_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a formal final report from one or more dataset_report protocol dirs.")
    parser.add_argument(
        "--report-dir",
        dest="report_dirs",
        action="append",
        required=True,
        help="Protocol report directory, e.g. outputs\\disturb_eval_gt_matched_smoke\\dataset_report\\gt_matched. Repeat for multiple protocols.",
    )
    parser.add_argument("--output-dir", required=True, help="Final report output directory.")
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip PNG/PDF figure generation and only write tables/markdown.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    report_dirs = [Path(path) for path in args.report_dirs]
    for report_dir in report_dirs:
        if not report_dir.exists():
            raise FileNotFoundError(f"Report directory does not exist: {report_dir}")

    summary = generate_final_report(
        report_dirs,
        output_dir=Path(args.output_dir),
        include_plots=not args.skip_plots,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
