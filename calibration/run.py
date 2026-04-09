#!/usr/bin/env python3
"""CLI entrypoint for BTC fair-value calibration."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import CalibrationParams
from .data_loader import load_all_epochs
from .optimize import run_calibration
from .report import generate_report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Calibrate BTC fair-value pricing engine parameters",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./cali",
        help="Directory containing epoch subdirectories",
    )
    parser.add_argument(
        "--mode",
        choices=["fast", "full"],
        default="fast",
        help="Calibration mode (only 'fast' currently supported)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="calibration_config.toml",
        help="Output TOML config file path",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=8,
        help="Number of parallel data-loading workers",
    )
    parser.add_argument(
        "--report-dir",
        type=str,
        default="calibration_report",
        help="Directory for diagnostic plots",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        print(f"Error: data directory not found: {data_dir}", file=sys.stderr)
        return 1

    # Load data
    try:
        epochs = load_all_epochs(data_dir, jobs=args.jobs)
    except (FileNotFoundError, ValueError) as exc:
        print(f"Error loading data: {exc}", file=sys.stderr)
        return 1

    if not epochs:
        print("Error: no valid epochs loaded", file=sys.stderr)
        return 1

    # Sanity check
    total_obs = sum(len(e.poly_yes_mid) for e in epochs)
    print(f"\nSanity check:")
    print(f"  Epochs: {len(epochs)}")
    print(f"  Total observations: {total_obs}")
    for ep in epochs[:3]:
        print(f"  Epoch {ep.epoch}: {len(ep.poly_yes_mid)} obs, "
              f"poly_mid range [{ep.poly_yes_mid.min():.3f}, {ep.poly_yes_mid.max():.3f}]")

    if total_obs < 10:
        print("Error: insufficient data for calibration", file=sys.stderr)
        return 1

    # Calibrate
    defaults = CalibrationParams.defaults()
    result = run_calibration(epochs, mode=args.mode)

    # Report
    generate_report(epochs, defaults, result.params, args.report_dir)

    # Save config
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(result.params.to_toml())
    print(f"\nConfig written to {output_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
