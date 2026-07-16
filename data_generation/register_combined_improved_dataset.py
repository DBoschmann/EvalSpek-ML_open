from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.simulated_raw import merge_spectrum_collections
from regression.data.dataset_registry import DatasetRegistry
from regression.data.exporters import export_improved_simulated_spectra


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Merge improved simulated dill payloads, write a combined dill, and register a downstream export bundle."
    )
    parser.add_argument("--input-dills", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dill", type=Path, required=True)
    parser.add_argument("--dataset-name", type=str, required=True)
    parser.add_argument("--summary-json", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    merged, counts_by_input = merge_spectrum_collections(args.input_dills, output_dill=args.output_dill)
    registry = DatasetRegistry()
    bundle_dir = export_improved_simulated_spectra(
        args.output_dill,
        dataset_name=args.dataset_name,
        registry=registry,
    )
    summary = {
        "dataset_name": args.dataset_name,
        "input_dills": [str(path) for path in args.input_dills],
        "input_counts": counts_by_input,
        "combined_sample_count": len(merged),
        "output_dill": str(args.output_dill),
        "bundle_dir": str(bundle_dir),
        "registry_path": str(registry.registry_path),
    }
    summary_path = args.summary_json or args.output_dill.with_suffix(".summary.json")
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    print(f"Registered {args.dataset_name} with {len(merged)} samples at {bundle_dir}")


if __name__ == "__main__":
    main()
