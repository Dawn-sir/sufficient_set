from __future__ import annotations

import argparse
import json
from pathlib import Path

from disturb_reporting import generate_dataset_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a dataset-level disturb report from disturb outputs.")
    parser.add_argument("--input", required=True, help="Disturb output root directory.")
    parser.add_argument("--output", default="", help="Optional report output directory.")
    parser.add_argument(
        "--protocol",
        default="prediction_driven",
        choices=["prediction_driven", "gt_matched"],
        help="Protocol filter used for manifest generation and aggregation.",
    )
    parser.add_argument(
        "--schema-signature",
        default="auto",
        help="Schema signature to aggregate. Use 'auto' to pick the dominant valid schema.",
    )
    parser.add_argument(
        "--skip-plots",
        action="store_true",
        help="Skip PNG figure generation and only write JSON/CSV artifacts.",
    )
    parser.add_argument(
        "--bootstrap",
        type=int,
        default=0,
        help="Bootstrap repeats for confidence intervals. Use 0 to disable bootstrap outputs.",
    )
    parser.add_argument(
        "--bootstrap-seed",
        type=int,
        default=0,
        help="Random seed used by bootstrap resampling.",
    )
    parser.add_argument(
        "--ci-alpha",
        type=float,
        default=0.05,
        help="Two-sided confidence interval alpha. 0.05 means 95%% CI.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_root = Path(args.input)
    if not input_root.exists():
        raise FileNotFoundError(f"Input path does not exist: {input_root}")

    output_root = Path(args.output) if args.output else None
    summary = generate_dataset_report(
        input_root,
        output_dir=output_root,
        protocol=args.protocol,
        schema_signature=args.schema_signature,
        include_plots=not args.skip_plots,
        bootstrap_repeats=int(args.bootstrap),
        bootstrap_seed=int(args.bootstrap_seed),
        ci_alpha=float(args.ci_alpha),
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
