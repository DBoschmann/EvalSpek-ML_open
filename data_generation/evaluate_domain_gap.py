from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.domain_gap.evaluate import evaluate_checkpoint_domain_gap


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate real-vs-simulated and real-vs-improved-simulated domain gap.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--pair-dill", type=Path, default=None)
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    cli_args = parse_args()
    output_path = cli_args.output_path
    if output_path is None:
        output_path = cli_args.checkpoint.parent / "domain_gap_report.json"
    report = evaluate_checkpoint_domain_gap(
        cli_args.checkpoint,
        pair_dill=cli_args.pair_dill,
        output_path=output_path,
        max_pairs=cli_args.max_pairs,
        seed=cli_args.seed,
    )
    print(f"Domain gap report: {output_path}")
    print(
        "Best classifier accuracy "
        f"real_vs_simulated={report['real_vs_simulated']['best_accuracy']:.4f} "
        f"real_vs_improved={report['real_vs_improved_simulated']['best_accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
