from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.visualization.studies import ALGORITHM_LABELS, SCENARIO_LABELS, SCENARIO_ORDER
from regression.utils.paths import SUMMARIES_DIR, TABLES_DIR, ensure_dir


ALGORITHMS_OF_INTEREST = (
    "dual_head_split_latent",
    "dual_head_split_latent_v2_base",
    "dual_head_split_latent_v2_independence",
    "dual_head_split_latent_v2_warmstart",
    "dual_head_split_latent_v2_peak_routing",
    "dual_head_split_latent_v2_adaptive_weight",
)


@dataclass(frozen=True)
class BestTrialRow:
    source_root: Path
    scenario: str
    algorithm: str
    metric_name: str
    objective: float | None
    trial_number: int
    test_metrics: dict[str, float]
    validation_metrics: dict[str, float]
    best_trial_json: Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare dual-head split-latent v2 suite results against the legacy baseline.")
    parser.add_argument("--suite-studies-root", type=Path, required=True)
    parser.add_argument(
        "--baseline-studies-root",
        type=Path,
        default=PROJECT_ROOT / "data" / "full_pipeline_runs" / "1" / "regression_studies",
    )
    parser.add_argument("--split", choices=["validation", "test"], default="test")
    parser.add_argument("--output-stem", type=str, default="dual_head_split_latent_v2_suite")
    return parser.parse_args()


def _load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_metrics(best_trial_path: Path, payload: dict[str, object]) -> dict[str, object]:
    metrics = payload.get("metrics")
    if isinstance(metrics, dict) and "validation" in metrics and "test" in metrics:
        return metrics
    trial_number = payload.get("trial_number")
    if not isinstance(trial_number, int):
        raise ValueError(f"Could not resolve metrics for {best_trial_path}.")
    metrics_path = best_trial_path.parent / "trials" / f"trial_{trial_number:04d}" / "metrics.json"
    return _load_json(metrics_path)


def load_best_trials(studies_root: Path) -> list[BestTrialRow]:
    rows: list[BestTrialRow] = []
    for best_trial_json in studies_root.rglob("best_trial.json"):
        payload = _load_json(best_trial_json)
        algorithm = payload.get("algorithm")
        scenario = payload.get("scenario")
        metric_name = payload.get("metric_name")
        trial_number = payload.get("trial_number")
        if not isinstance(algorithm, str) or not isinstance(scenario, str) or not isinstance(metric_name, str) or not isinstance(trial_number, int):
            continue
        metrics = _resolve_metrics(best_trial_json, payload)
        validation = {str(key): float(value) for key, value in dict(metrics["validation"]).items() if isinstance(value, (int, float))}
        test = {str(key): float(value) for key, value in dict(metrics["test"]).items() if isinstance(value, (int, float))}
        objective = payload.get("objective")
        rows.append(
            BestTrialRow(
                source_root=studies_root,
                scenario=scenario,
                algorithm=algorithm,
                metric_name=metric_name,
                objective=None if objective is None else float(objective),
                trial_number=trial_number,
                test_metrics=test,
                validation_metrics=validation,
                best_trial_json=best_trial_json,
            )
        )
    if rows:
        return rows

    for smoke_result_json in studies_root.rglob("smoke_result.json"):
        relative = smoke_result_json.relative_to(studies_root)
        if len(relative.parts) < 5:
            continue
        scenario = relative.parts[0]
        algorithm = relative.parts[2]
        metric_name = relative.parts[3]
        payload = _load_json(smoke_result_json)
        metrics = _load_json(smoke_result_json.parent / "smoke_trial" / "metrics.json")
        validation = {str(key): float(value) for key, value in dict(metrics["validation"]).items() if isinstance(value, (int, float))}
        test = {str(key): float(value) for key, value in dict(metrics["test"]).items() if isinstance(value, (int, float))}
        rows.append(
            BestTrialRow(
                source_root=studies_root,
                scenario=scenario,
                algorithm=algorithm,
                metric_name=metric_name,
                objective=float(payload["objective"]) if isinstance(payload.get("objective"), (int, float)) else None,
                trial_number=0,
                test_metrics=test,
                validation_metrics=validation,
                best_trial_json=smoke_result_json,
            )
        )
    if not rows:
        raise FileNotFoundError(f"No best_trial.json or smoke_result.json files found under {studies_root}.")
    return rows


def select_best_by_composition(rows: list[BestTrialRow], *, split: str) -> dict[tuple[str, str], BestTrialRow]:
    selected: dict[tuple[str, str], BestTrialRow] = {}
    for row in rows:
        key = (row.scenario, row.algorithm)
        metrics = row.test_metrics if split == "test" else row.validation_metrics
        score = metrics.get("composition_mse")
        if score is None:
            continue
        current = selected.get(key)
        if current is None:
            selected[key] = row
            continue
        current_metrics = current.test_metrics if split == "test" else current.validation_metrics
        current_score = current_metrics.get("composition_mse")
        if current_score is None or score < current_score:
            selected[key] = row
    return selected


def write_rows_csv(path: Path, rows: list[dict[str, object]]) -> None:
    ensure_dir(path.parent)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _metric(row: BestTrialRow, name: str, *, split: str) -> float | None:
    metrics = row.test_metrics if split == "test" else row.validation_metrics
    return metrics.get(name)


def main() -> None:
    args = parse_args()
    baseline_rows = load_best_trials(args.baseline_studies_root)
    suite_rows = load_best_trials(args.suite_studies_root)
    selected = select_best_by_composition([*baseline_rows, *suite_rows], split=args.split)

    summary_rows: list[dict[str, object]] = []
    improvement_rows: list[dict[str, object]] = []
    markdown_lines = ["**Dual-Head Split-Latent v2 Comparison**", ""]

    for scenario in SCENARIO_ORDER:
        markdown_lines.append(f"- {SCENARIO_LABELS[scenario]}")
        baseline = selected.get((scenario, "dual_head_split_latent"))
        if baseline is None:
            markdown_lines.append("  missing legacy baseline")
            continue
        baseline_comp = _metric(baseline, "composition_mse", split=args.split)
        assert baseline_comp is not None

        scenario_candidates: list[tuple[float, str, BestTrialRow]] = []
        for algorithm in ALGORITHMS_OF_INTEREST:
            row = selected.get((scenario, algorithm))
            if row is None:
                continue
            comp = _metric(row, "composition_mse", split=args.split)
            if comp is None:
                continue
            summary_rows.append(
                {
                    "scenario": scenario,
                    "scenario_label": SCENARIO_LABELS[scenario],
                    "algorithm": algorithm,
                    "algorithm_label": ALGORITHM_LABELS.get(algorithm, algorithm),
                    "selected_metric_name": row.metric_name,
                    "source_root": str(row.source_root),
                    "best_trial_json": str(row.best_trial_json),
                    "composition_mse": comp,
                    "recon_global_mse": _metric(row, "recon_global_mse", split=args.split),
                    "recon_peak_weighted_mse": _metric(row, "recon_peak_weighted_mse", split=args.split),
                    "recon_background_mse": _metric(row, "recon_background_mse", split=args.split),
                    "recon_huber": _metric(row, "recon_huber", split=args.split),
                }
            )
            if algorithm != "dual_head_split_latent":
                improvement_rows.append(
                    {
                        "scenario": scenario,
                        "scenario_label": SCENARIO_LABELS[scenario],
                        "algorithm": algorithm,
                        "algorithm_label": ALGORITHM_LABELS.get(algorithm, algorithm),
                        "baseline_composition_mse": baseline_comp,
                        "variant_composition_mse": comp,
                        "absolute_improvement": baseline_comp - comp,
                        "relative_improvement_fraction": (baseline_comp - comp) / baseline_comp if baseline_comp else None,
                    }
                )
            scenario_candidates.append((comp, algorithm, row))

        scenario_candidates.sort(key=lambda item: item[0])
        if scenario_candidates:
            best_comp, best_algorithm, best_row = scenario_candidates[0]
            delta = baseline_comp - best_comp
            markdown_lines.append(
                f"  best: {ALGORITHM_LABELS.get(best_algorithm, best_algorithm)} via `{best_row.metric_name}` "
                f"with {args.split} composition MSE {best_comp:.6f} "
                f"(legacy delta {delta:+.6f})"
            )

    averages: list[dict[str, object]] = []
    by_algorithm: dict[str, list[float]] = {}
    for row in improvement_rows:
        improvement = row["absolute_improvement"]
        if isinstance(improvement, (int, float)):
            by_algorithm.setdefault(str(row["algorithm"]), []).append(float(improvement))
    if by_algorithm:
        markdown_lines.extend(["", "Average absolute improvement vs legacy baseline:"])
    for algorithm, values in sorted(by_algorithm.items(), key=lambda item: -sum(item[1]) / len(item[1])):
        mean_value = sum(values) / len(values)
        averages.append(
            {
                "algorithm": algorithm,
                "algorithm_label": ALGORITHM_LABELS.get(algorithm, algorithm),
                "mean_absolute_improvement": mean_value,
                "scenario_count": len(values),
            }
        )
        markdown_lines.append(f"- {ALGORITHM_LABELS.get(algorithm, algorithm)}: {mean_value:+.6f} over {len(values)} scenarios")

    summary_csv = TABLES_DIR / f"{args.output_stem}_{args.split}_summary.csv"
    improvements_csv = TABLES_DIR / f"{args.output_stem}_{args.split}_improvements.csv"
    averages_csv = TABLES_DIR / f"{args.output_stem}_{args.split}_average_improvements.csv"
    markdown_path = SUMMARIES_DIR / f"{args.output_stem}_{args.split}.md"

    write_rows_csv(summary_csv, summary_rows)
    write_rows_csv(improvements_csv, improvement_rows)
    write_rows_csv(averages_csv, averages)
    ensure_dir(markdown_path.parent)
    markdown_path.write_text("\n".join(markdown_lines) + "\n", encoding="utf-8")

    print(f"Wrote summary CSV: {summary_csv}")
    print(f"Wrote improvement CSV: {improvements_csv}")
    print(f"Wrote average improvement CSV: {averages_csv}")
    print(f"Wrote markdown summary: {markdown_path}")


if __name__ == "__main__":
    main()
