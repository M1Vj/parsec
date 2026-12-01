"""Command-line interface for the PARSEC deterministic reporting plane.

Usage:
    parsec-report --predictions DIR --out DIR [--results-md PATH]
                  [--bootstrap-resamples N] [--quiet]
    parsec-report --predictions DIR --validate-only [--quiet]

Turns a directory of per-example prediction files (``*.npz``) into the
study's tables and figures. Every failure names the offending file and key
on stderr and exits 2; a traceback is never printed for input errors.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from parsec.report import (
    BOOTSTRAP_ALPHA,
    BOOTSTRAP_RESAMPLES,
    BOOTSTRAP_SEED,
    CONFORMAL_ALPHA,
    CONFORMAL_SPLIT_SEED,
    ReportError,
    render,
    validate_predictions,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="parsec-report",
        description="Render PARSEC tables/figures from per-example prediction files.",
    )
    ap.add_argument("--predictions", required=True,
                    help="Directory of *.npz prediction files.")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--out",
                      help="Output directory. Existing report files here are replaced unless --fresh-output is set.")
    mode.add_argument("--validate-only", action="store_true",
                      help="Validate inputs and print a JSON inventory without rendering or writing report files.")
    ap.add_argument("--fresh-output", action="store_true",
                    help="Require a new --out directory with an existing parent; optional Markdown must be a direct child.")
    ap.add_argument("--results-md", default=None,
                    help="Optional Markdown output path. An existing file at this path is replaced.")
    ap.add_argument("--bootstrap-resamples", type=int, default=None,
                    help=f"Bootstrap resamples (default {BOOTSTRAP_RESAMPLES}).")
    ap.add_argument("--quiet", action="store_true",
                    help="Suppress the stdout progress lines (errors still go to stderr).")
    return ap


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.validate_only and args.fresh_output:
        parser.error("--fresh-output requires --out, not --validate-only")
    if args.validate_only and (args.results_md is not None or args.bootstrap_resamples is not None):
        parser.error("--results-md and --bootstrap-resamples require --out, not --validate-only")
    resamples = BOOTSTRAP_RESAMPLES if args.bootstrap_resamples is None else args.bootstrap_resamples
    if resamples < 100:
        print("parsec-report: error: --bootstrap-resamples must be >= 100 "
              f"(got {resamples})", file=sys.stderr)
        return 2
    try:
        if args.validate_only:
            inventory = validate_predictions(args.predictions)
            if not args.quiet:
                print(json.dumps(inventory, indent=2, sort_keys=True, allow_nan=False))
            return 0
        summary = render(
            args.predictions,
            args.out,
            bootstrap_resamples=resamples,
            bootstrap_alpha=BOOTSTRAP_ALPHA,
            bootstrap_seed=BOOTSTRAP_SEED,
            conformal_alpha=CONFORMAL_ALPHA,
            conformal_seed=CONFORMAL_SPLIT_SEED,
            results_md=args.results_md,
            fresh_output=args.fresh_output,
        )
    except (ReportError, OSError, ValueError) as exc:
        # Never a traceback: the message already carries file + key context.
        print(f"parsec-report: error: {exc}", file=sys.stderr)
        return 2
    if not args.quiet:
        print(f"parsec-report: rendered {len(summary['cells'])} cell(s) "
              f"from {args.predictions}")
        if summary["missing_cells"]:
            missing = ", ".join(summary["missing_cells"])
            print(f"parsec-report: not_run cells (no predictions): {missing}")
        out = args.out
        print(f"parsec-report: wrote {out}/table1.md {out}/summary.json "
              f"{out}/figures/calibration_reliability.png "
              f"{out}/figures/selective_risk_curve.png"
              + (f" {args.results_md}" if args.results_md else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
