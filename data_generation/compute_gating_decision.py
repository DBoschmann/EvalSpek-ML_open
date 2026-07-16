from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.gating.decision import decide_pretraining_source


def _load_json(path: Path) -> dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute the data-generation gating decision for downstream pretraining.")
    parser.add_argument("--correction-metrics", type=Path, required=True, help="Path to metrics.json from a data_generation run.")
    parser.add_argument("--domain-gap-report", type=Path, required=True)
    parser.add_argument("--downstream-metrics", type=Path, default=None, help="Optional JSON with real_only/original_simulated/improved_simulated validation MSE.")
    parser.add_argument("--output-path", type=Path, default=None)
    return parser.parse_args()


def main() -> None:
    cli_args = parse_args()
    correction_payload = _load_json(cli_args.correction_metrics)
    domain_gap_payload = _load_json(cli_args.domain_gap_report)
    downstream_payload = _load_json(cli_args.downstream_metrics) if cli_args.downstream_metrics is not None else None
    decision = decide_pretraining_source(
        paired_correction_metrics=correction_payload["validation"]["metrics"],
        domain_gap_report=domain_gap_payload,
        downstream_validation_mse=downstream_payload,
    )
    output_path = cli_args.output_path or cli_args.domain_gap_report.parent / "gating_decision.json"
    with output_path.open("w", encoding="utf-8") as handle:
        json.dump(decision.to_dict(), handle, indent=2, sort_keys=True)
    print(f"Gating decision: {output_path}")
    print(f"Decision: {decision.decision}")


if __name__ == "__main__":
    main()
