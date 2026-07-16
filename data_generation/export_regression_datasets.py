from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.exporters.regression_exports import REGRESSION_EXPORTS_DIR, export_regression_datasets


def _load_optional_json(path: Path | None) -> dict[str, object] | None:
    if path is None:
        return None
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Write canonical regression export datasets from data_generation artifacts.")
    parser.add_argument("--real-dill", type=Path, required=True)
    parser.add_argument("--simulated-dill", type=Path, required=True)
    parser.add_argument("--improved-simulated-dill", type=Path, default=None)
    parser.add_argument("--pair-dill", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=REGRESSION_EXPORTS_DIR)
    parser.add_argument("--generation-model-used", type=str, default=None)
    parser.add_argument("--correction-model-used", type=str, default=None)
    parser.add_argument("--gating-decision-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    cli_args = parse_args()
    manifest_path = export_regression_datasets(
        real_dill=cli_args.real_dill,
        simulated_dill=cli_args.simulated_dill,
        improved_simulated_dill=cli_args.improved_simulated_dill,
        pair_dill=cli_args.pair_dill,
        output_dir=cli_args.output_dir,
        generation_model_used=cli_args.generation_model_used,
        correction_model_used=cli_args.correction_model_used,
        gating_decision=_load_optional_json(cli_args.gating_decision_json),
    )
    print(f"Regression exports manifest: {manifest_path}")


if __name__ == "__main__":
    main()
