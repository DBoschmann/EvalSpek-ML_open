from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.domain_gap.evaluate import DEFAULT_CLASSIFIERS, evaluate_checkpoint_domain_gap
from data_generation.retrain_trial_and_classify import (
    _latest_existing_checkpoint_run,
    load_trial_training_config,
)
from data_generation.training import DEFAULT_RUNS_DIR, TrainingArtifacts, save_json, train_delta_model
from data_generation.visualization import write_run_visualizations


DEFAULT_STUDY_DIR = Path("data_generation/studies/paired_delta_improved_variants_20260407T084153Z")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate the best trial from each data_generation model family via domain-gap classification. "
            "Missing neural checkpoints are retrained once before evaluation."
        )
    )
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY_DIR)
    parser.add_argument("--correction-runs-root", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--pair-dill", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-pairs", type=int, default=None)
    parser.add_argument("--force-retrain", action="store_true")
    parser.add_argument(
        "--model-type",
        action="append",
        default=[],
        help="Optional model family filter. Repeat to evaluate only selected families.",
    )
    parser.add_argument(
        "--classifiers",
        nargs="+",
        default=list(DEFAULT_CLASSIFIERS),
        choices=list(DEFAULT_CLASSIFIERS),
        help="Subset of domain-gap classifiers to train for each correction family.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="domain_gap_family_summary.json",
        help="Summary file written under the study directory.",
    )
    return parser.parse_args()


def _load_family_summary(study_dir: Path) -> list[dict[str, Any]]:
    path = study_dir / "model_family_summary.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing family summary: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    families = payload.get("families")
    if not isinstance(families, list):
        raise ValueError(f"Invalid family summary format in {path}.")
    return [entry for entry in families if isinstance(entry, dict)]


def _retrain_prefix(study_dir: Path, trial_number: int) -> str:
    return f"{study_dir.name}_trial_{trial_number:04d}_retrain"


def _checkpoint_for_family(
    *,
    study_dir: Path,
    family_entry: dict[str, Any],
    correction_runs_root: Path,
    force_retrain: bool,
) -> tuple[Path, str]:
    trial_number = int(family_entry["best_trial_number"])
    trial_dir = study_dir / "trials" / f"trial_{trial_number:04d}"
    trial_checkpoint = trial_dir / "best_model.pt"
    if trial_checkpoint.exists() and not force_retrain:
        return trial_checkpoint, "study_trial_checkpoint"

    retrain_prefix = _retrain_prefix(study_dir, trial_number)
    reusable_run_dir = None if force_retrain else _latest_existing_checkpoint_run(correction_runs_root, retrain_prefix)
    if reusable_run_dir is not None:
        return reusable_run_dir / "best_model.pt", "existing_retrain_checkpoint"

    correction_config = load_trial_training_config(
        study_dir,
        trial_number,
        correction_runs_root=correction_runs_root,
    )
    artifacts: TrainingArtifacts = train_delta_model(correction_config)
    write_run_visualizations(artifacts)
    if artifacts.checkpoint_path is None:
        raise RuntimeError(
            f"Retraining trial {trial_number} ({family_entry['model_type']}) did not produce a checkpoint."
        )
    return artifacts.checkpoint_path, "retrained_checkpoint"


def _classifier_rows(report: dict[str, Any], key: str) -> list[dict[str, Any]]:
    block = report.get(key, {})
    rows = block.get("classifiers", [])
    return rows if isinstance(rows, list) else []


def _metric_for_classifier(report: dict[str, Any], key: str, classifier_name: str, metric_name: str) -> float | None:
    for row in _classifier_rows(report, key):
        if row.get("model_name") != classifier_name or row.get("status") != "ok":
            continue
        metrics = row.get("metrics", {})
        value = metrics.get(metric_name)
        if isinstance(value, (int, float)):
            return float(value)
    return None


def _result_row(
    *,
    family_entry: dict[str, Any],
    checkpoint_path: Path,
    checkpoint_source: str,
    report: dict[str, Any],
    classifier_names: tuple[str, ...],
) -> dict[str, Any]:
    real_vs_sim = report["real_vs_simulated"]
    real_vs_improved = report["real_vs_improved_simulated"]
    row = {
        "model_type": family_entry["model_type"],
        "best_trial_number": int(family_entry["best_trial_number"]),
        "correction_validation_corrected_mse": float(family_entry["best_value"]),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_source": checkpoint_source,
        "real_vs_simulated_best_accuracy": float(real_vs_sim.get("best_accuracy", 0.0)),
        "real_vs_improved_best_accuracy": float(real_vs_improved.get("best_accuracy", 0.0)),
        "real_vs_simulated_best_roc_auc": float(real_vs_sim.get("best_roc_auc", 0.0)),
        "real_vs_improved_best_roc_auc": float(real_vs_improved.get("best_roc_auc", 0.0)),
    }
    row["best_accuracy_drop"] = row["real_vs_simulated_best_accuracy"] - row["real_vs_improved_best_accuracy"]
    row["best_roc_auc_drop"] = row["real_vs_simulated_best_roc_auc"] - row["real_vs_improved_best_roc_auc"]

    for classifier_name in classifier_names:
        simulated_accuracy = _metric_for_classifier(report, "real_vs_simulated", classifier_name, "accuracy")
        improved_accuracy = _metric_for_classifier(report, "real_vs_improved_simulated", classifier_name, "accuracy")
        if simulated_accuracy is not None:
            row[f"{classifier_name}_real_vs_simulated_accuracy"] = simulated_accuracy
        if improved_accuracy is not None:
            row[f"{classifier_name}_real_vs_improved_accuracy"] = improved_accuracy
        if simulated_accuracy is not None and improved_accuracy is not None:
            row[f"{classifier_name}_accuracy_drop"] = simulated_accuracy - improved_accuracy
    return row


def main() -> None:
    cli_args = parse_args()
    families = _load_family_summary(cli_args.study_dir)
    selected_model_types = {str(model_type) for model_type in cli_args.model_type}
    if selected_model_types:
        families = [entry for entry in families if str(entry.get("model_type")) in selected_model_types]
    if not families:
        raise ValueError("No model families matched the requested filters.")
    results: list[dict[str, Any]] = []

    for family_entry in families:
        model_type = str(family_entry["model_type"])
        trial_number = int(family_entry["best_trial_number"])
        print(f"[family] {model_type} (best trial {trial_number})")
        checkpoint_path, checkpoint_source = _checkpoint_for_family(
            study_dir=cli_args.study_dir,
            family_entry=family_entry,
            correction_runs_root=cli_args.correction_runs_root,
            force_retrain=cli_args.force_retrain,
        )
        output_path = checkpoint_path.parent / "domain_gap_report.json"
        report = evaluate_checkpoint_domain_gap(
            checkpoint_path,
            pair_dill=cli_args.pair_dill,
            output_path=output_path,
            max_pairs=cli_args.max_pairs,
            model_names=tuple(cli_args.classifiers),
            seed=cli_args.seed,
        )
        result = _result_row(
            family_entry=family_entry,
            checkpoint_path=checkpoint_path,
            checkpoint_source=checkpoint_source,
            report=report,
            classifier_names=tuple(cli_args.classifiers),
        )
        results.append(result)
        print(
            "  "
            f"real_vs_improved_best_accuracy={result['real_vs_improved_best_accuracy']:.4f} "
            f"(drop={result['best_accuracy_drop']:.4f})"
        )

    ranking = sorted(results, key=lambda row: (row["real_vs_improved_best_accuracy"], row["real_vs_improved_best_roc_auc"]))
    summary = {
        "study_dir": str(cli_args.study_dir),
        "pair_dill": str(cli_args.pair_dill) if cli_args.pair_dill is not None else None,
        "seed": cli_args.seed,
        "max_pairs": cli_args.max_pairs,
        "ranking_criterion": "lower real_vs_improved_best_accuracy is better",
        "model_family_results": results,
        "ranked_by_real_vs_improved_best_accuracy": ranking,
    }
    output_path = cli_args.study_dir / cli_args.output_name
    save_json(output_path, summary)
    print(f"Summary written to: {output_path}")


if __name__ == "__main__":
    main()
