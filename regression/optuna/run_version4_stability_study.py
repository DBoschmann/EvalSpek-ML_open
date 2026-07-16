#!/usr/bin/env python

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time

import optuna

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.data.dataset_registry import DatasetRegistry
from regression.data.scenarios import REGRESSION_ONLY_ALGORITHMS, resolve_scenario
from regression.data.splits import write_fixed_test_train_val_manifest
from regression.data_pipeline.exports.writer import load_export_bundle
from regression.optuna.round_robin_studies import (
    StudySpec,
    _train_classical_trial,
    _train_direct_torch_trial,
    _train_reconstructive_torch_trial,
    prepare_scenario_data,
    resolve_studies_root,
    resolve_version_metadata,
)
from regression.utils.io import write_json
from regression.utils.paths import ensure_dir
from regression.utils.seed import seed_everything
from regression.visualization.studies import BestTrialRecord, load_best_trials


DEFAULT_STUDY_NAME = "top3_stability_v4"
DEFAULT_TRAINING_SEEDS = (42, 43, 44)
DEFAULT_VALIDATION_SEEDS = (101, 102, 103)


def _latest_source_study_root() -> Path:
    candidates = sorted(
        [
            path
            for path in (PROJECT_ROOT / "data" / "checkpoints" / "regression").glob("studies_version_*")
            if path.is_dir() and not path.name.endswith(".log")
        ],
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        if next(candidate.rglob("best_trial.json"), None) is not None:
            return candidate
    raise FileNotFoundError("No completed versioned regression study root with best_trial.json files was found.")


def _read_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def _infer_regression_type(record: BestTrialRecord) -> str:
    relative = record.path.relative_to(record.source_root)
    if len(relative.parts) < 2:
        raise ValueError(f"Cannot infer regression type from {record.path}.")
    return str(relative.parts[1])


def _selected_trial_config(record: BestTrialRecord) -> dict[str, object]:
    payload = _read_json(record.path)
    trial_number = int(payload["trial_number"])
    config_path = record.path.parent / "trials" / f"trial_{trial_number:04d}" / "config.json"
    return _read_json(config_path)


def _top_records_by_scenario(records: list[BestTrialRecord], *, top_k: int) -> list[BestTrialRecord]:
    grouped: dict[str, list[BestTrialRecord]] = {}
    for record in records:
        grouped.setdefault(record.scenario, []).append(record)
    selected: list[BestTrialRecord] = []
    for scenario in sorted(grouped):
        ranked = sorted(grouped[scenario], key=lambda row: row.val_composition_mse)
        selected.extend(ranked[:top_k])
    return selected


def _best_per_algorithm(records: list[BestTrialRecord]) -> list[BestTrialRecord]:
    selected: dict[tuple[str, str], BestTrialRecord] = {}
    for record in records:
        key = (record.scenario, record.algorithm)
        current = selected.get(key)
        if current is None or record.val_composition_mse < current.val_composition_mse:
            selected[key] = record
    return list(selected.values())


def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _aggregate_rows(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault((str(row["scenario"]), str(row["algorithm"])), []).append(row)
    aggregates: list[dict[str, object]] = []
    for (scenario, algorithm), scenario_rows in sorted(grouped.items()):
        val_mse = [float(row["validation_composition_mse"]) for row in scenario_rows]
        test_mse = [float(row["test_composition_mse"]) for row in scenario_rows]
        durations = [float(row["duration_seconds"]) for row in scenario_rows]
        aggregates.append(
            {
                "scenario": scenario,
                "algorithm": algorithm,
                "n_runs": len(scenario_rows),
                "mean_validation_composition_mse": sum(val_mse) / len(val_mse),
                "mean_test_composition_mse": sum(test_mse) / len(test_mse),
                "mean_duration_seconds": sum(durations) / len(durations),
            }
        )
    return aggregates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the version-4 regression stability study.")
    parser.add_argument("--version", type=str, default="4")
    parser.add_argument("--studies-root", type=Path, default=None)
    parser.add_argument("--study-name", type=str, default=DEFAULT_STUDY_NAME)
    parser.add_argument("--source-study-root", type=Path, default=None)
    parser.add_argument("--scenarios", nargs="*", default=None)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--feature-mode", choices=["counts_only", "peak_only", "counts_peak_fused"], default="counts_only")
    parser.add_argument("--training-seeds", nargs="+", type=int, default=list(DEFAULT_TRAINING_SEEDS))
    parser.add_argument("--validation-seeds", nargs="+", type=int, default=list(DEFAULT_VALIDATION_SEEDS))
    parser.add_argument("--test-split-seed", type=int, default=42)
    parser.add_argument(
        "--exclude-test-sample-ids",
        nargs="*",
        default=[],
        help="Sample IDs to drop from the generated fixed test split while leaving train/validation unchanged.",
    )
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--smoke-only", action="store_true", default=False)
    parser.add_argument("--smoke-max-real", type=int, default=64)
    parser.add_argument("--smoke-max-pretrain", type=int, default=128)
    parser.add_argument("--pretrain-epochs", type=int, default=50)
    parser.add_argument("--finetune-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--max-trial-minutes", type=float, default=30.0)
    parser.add_argument("--min-finetune-epochs-before-prune", type=int, default=0)
    parser.add_argument("--min-finetune-epochs-before-early-stop", type=int, default=0)
    parser.add_argument("--peak-weight-scale", type=float, default=2.0)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    version_label, version_slug = resolve_version_metadata(args.version)
    args.version = version_label
    args.version_slug = version_slug
    args.studies_root = resolve_studies_root(args.studies_root, version_slug=version_slug)
    return args


def main() -> None:
    args = parse_args()
    source_study_root = args.source_study_root or _latest_source_study_root()
    registry = DatasetRegistry()
    study_dir = ensure_dir(Path(args.studies_root) / args.study_name)
    source_records = load_best_trials([source_study_root])
    best_per_algorithm = _best_per_algorithm(source_records)
    filtered = [record for record in best_per_algorithm if args.scenarios is None or record.scenario in set(args.scenarios)]
    selected_records = _top_records_by_scenario(filtered, top_k=args.top_k)

    base_args = argparse.Namespace(
        device=args.device,
        pretrain_epochs=args.pretrain_epochs,
        smoke_only=bool(args.smoke_only),
        finetune_epochs=args.finetune_epochs,
        patience=args.patience,
        max_trial_minutes=args.max_trial_minutes,
        min_finetune_epochs_before_prune=args.min_finetune_epochs_before_prune,
        min_finetune_epochs_before_early_stop=args.min_finetune_epochs_before_early_stop,
        peak_weight_scale=args.peak_weight_scale,
    )

    plan_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []
    for record in selected_records:
        trial_config = _selected_trial_config(record)
        regression_type = _infer_regression_type(record)
        resolved_scenario = resolve_scenario(record.scenario, registry=registry)
        real_bundle = load_export_bundle(resolved_scenario.finetuning_dataset.bundle_dir)
        dataset_like = type("DatasetLike", (), {"metadata_rows": real_bundle.metadata_rows})()
        spec = StudySpec(
            scenario_name=record.scenario,
            algorithm=record.algorithm,
            regression_type=regression_type,
            metric_name=record.metric_name,
            feature_mode=args.feature_mode,
            study_dir=study_dir / record.scenario / regression_type / record.algorithm / record.metric_name,
        )
        validation_manifests: list[tuple[int, int, Path]] = []
        resolved_channel_start = int(trial_config.get("channel_start", 100))
        resolved_channel_stop = int(trial_config.get("channel_stop", 12800))
        manifest_prefix = f"{args.study_name}__" if args.exclude_test_sample_ids else ""
        for validation_split_index, validation_seed in enumerate(args.validation_seeds, start=1):
            manifest_path = write_fixed_test_train_val_manifest(
                dataset_like,
                manifest_name=f"{manifest_prefix}{record.scenario}__valsplit_{validation_split_index:02d}",
                test_fraction=args.test_fraction,
                validation_fraction=args.validation_fraction,
                test_seed=args.test_split_seed,
                validation_seed=validation_seed,
                excluded_test_sample_ids=args.exclude_test_sample_ids,
            )
            validation_manifests.append((validation_split_index, validation_seed, manifest_path))
        plan_rows.append(
            {
                "scenario": record.scenario,
                "algorithm": record.algorithm,
                "metric_name": record.metric_name,
                "source_study_root": str(source_study_root),
                "source_best_trial_json": str(record.path),
                "excluded_test_sample_ids": ",".join(args.exclude_test_sample_ids),
                "n_runs": len(args.training_seeds) * len(validation_manifests),
            }
        )
        if args.plan_only:
            continue

        for training_seed in args.training_seeds:
            for validation_split_index, validation_seed, manifest_path in validation_manifests:
                seed_everything(training_seed)
                run_args = argparse.Namespace(**vars(base_args), seed=training_seed)
                data = prepare_scenario_data(
                    spec,
                    registry,
                    test_fraction=args.test_fraction,
                    validation_fraction=args.validation_fraction,
                    seed=training_seed,
                    smoke=bool(args.smoke_only),
                    smoke_max_real=args.smoke_max_real,
                    smoke_max_pretrain=args.smoke_max_pretrain,
                    channel_start=resolved_channel_start,
                    channel_stop=resolved_channel_stop,
                    split_manifest_path=manifest_path,
                )
                params = dict(_read_json(record.path)["params"])
                fixed_trial = optuna.trial.FixedTrial(params)
                trial_dir = ensure_dir(
                    spec.study_dir / "stability_runs" / f"seed_{training_seed:03d}__valsplit_{validation_split_index:02d}"
                )
                start = time.monotonic()
                if spec.algorithm in REGRESSION_ONLY_ALGORITHMS:
                    if spec.algorithm in {"ridge", "random_forest", "svm", "xgboost"}:
                        objective = _train_classical_trial(
                            spec,
                            data,
                            fixed_trial,
                            seed=training_seed,
                            trial_dir=trial_dir,
                            args=run_args,
                        )
                    else:
                        objective = _train_direct_torch_trial(
                            spec,
                            data,
                            fixed_trial,
                            args=run_args,
                            trial_dir=trial_dir,
                        )
                else:
                    objective = _train_reconstructive_torch_trial(
                        spec,
                        data,
                        fixed_trial,
                        args=run_args,
                        trial_dir=trial_dir,
                    )
                duration_seconds = time.monotonic() - start
                metrics_payload = _read_json(trial_dir / "metrics.json")
                summary_rows.append(
                    {
                        "scenario": record.scenario,
                        "algorithm": record.algorithm,
                        "metric_name": record.metric_name,
                        "training_seed": int(training_seed),
                        "validation_split_index": int(validation_split_index),
                        "validation_seed": int(validation_seed),
                        "test_split_seed": int(args.test_split_seed),
                        "objective": float(objective),
                        "run_dir": str(trial_dir),
                        "duration_seconds": float(duration_seconds),
                        "validation_composition_mse": float(metrics_payload["validation"]["composition_mse"]),
                        "test_composition_mse": float(metrics_payload["test"]["composition_mse"]),
                    }
                )

    write_json(
        study_dir / "study_plan.json",
        {
            "study_name": args.study_name,
            "version": int(args.version),
            "source_study_root": str(source_study_root),
            "top_k": int(args.top_k),
            "training_seeds": [int(seed) for seed in args.training_seeds],
            "validation_seeds": [int(seed) for seed in args.validation_seeds],
            "test_split_seed": int(args.test_split_seed),
            "excluded_test_sample_ids": [str(sample_id) for sample_id in args.exclude_test_sample_ids],
            "plan_rows": plan_rows,
            "completed_rows": summary_rows,
        },
    )
    _write_csv(study_dir / "study_plan.csv", plan_rows)
    if summary_rows:
        _write_csv(study_dir / "summary.csv", summary_rows)
        _write_csv(study_dir / "aggregate_summary.csv", _aggregate_rows(summary_rows))
    total_runs = sum(int(row["n_runs"]) for row in plan_rows)
    print(f"Prepared version-4 regression stability study at {study_dir}")
    print(f"Source study root: {source_study_root}")
    print(f"Selected entries: {[(row['scenario'], row['algorithm']) for row in plan_rows]}")
    print(f"Planned runs: {total_runs}")


if __name__ == "__main__":
    main()
