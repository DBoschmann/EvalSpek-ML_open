#!/usr/bin/env python

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_GENERATION_SCRIPT = PROJECT_ROOT / "data_generation" / "run_version4_stability_study.py"
REGRESSION_SCRIPT = PROJECT_ROOT / "regression" / "optuna" / "run_version4_stability_study.py"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run both version-4 stability studies.")
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--skip-data-generation", action="store_true")
    parser.add_argument("--skip-regression", action="store_true")
    parser.add_argument("--data-generation-smoke", action="store_true")
    parser.add_argument("--regression-smoke-only", action="store_true")
    return parser.parse_args()


def _run(command: list[str]) -> None:
    print(" ".join(command))
    subprocess.run(command, check=True, cwd=PROJECT_ROOT)


def main() -> None:
    args = parse_args()
    if not args.skip_data_generation:
        command = [sys.executable, str(DATA_GENERATION_SCRIPT)]
        if args.plan_only:
            command.append("--plan-only")
        if args.data_generation_smoke:
            command.append("--smoke")
        _run(command)
    if not args.skip_regression:
        command = [sys.executable, str(REGRESSION_SCRIPT)]
        if args.plan_only:
            command.append("--plan-only")
        if args.regression_smoke_only:
            command.append("--smoke-only")
        _run(command)


if __name__ == "__main__":
    main()
