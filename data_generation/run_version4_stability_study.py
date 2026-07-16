#!/usr/bin/env python

from __future__ import annotations

import argparse
import csv
from dataclasses import replace
import json
from pathlib import Path
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.data import load_pair_bundle
from data_generation.retrain_trial_and_classify import load_trial_training_config
from data_generation.training import DEFAULT_STUDIES_DIR, TrainingConfig, save_json, train_delta_model
from stability_splits import build_fixed_test_split_ids


DEFAULT_STUDY_NAME = "version_4_top3_stability"
DEFAULT_TRAINING_SEEDS = (42, 43, 44)
DEFAULT_VALIDATION_SEEDS = (101, 102, 103)


def _latest_source_study_dir(studies_root: Path) -> Path:
    candidates = sorted(
        studies_root.glob("**/model_family_summary.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"No model_family_summary.json files found under {studies_root}.")
    return candidates[0].parent


def _load_top_families(study_dir: Path, *, top_k: int) -> list[dict[str, object]]:
    summary_path = study_dir / "model_family_summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    families = payload.get("families")
    if not isinstance(families, list):
        raise ValueError(f"Expected 'families' list in {summary_path}.")
    ranked = sorted(families, key=lambda row: float(row["best_value"]))
    return ranked[:top_k]


def _unique_name(root: Path, base_name: str) -> str:
    if not (root / base_name).exists():
        return base_name
    suffix = 2
    while (root / f"{base_name}_rerun{suffix}").exists():
        suffix += 1
    return f"{base_name}_rerun{suffix}"


def _write_split_manifest(
    *,
    study_dir: Path,
    manifest_name: str,
    pair_ids: list[str],
    test_fraction: float,
    validation_fraction: float,
    test_seed: int,
    validation_seed: int,
) -> Path:
    manifest_dir = study_dir / "split_manifests"
    manifest_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = manifest_dir / f"{manifest_name}.json"
    payload = {
        "type": "train_val_test_fixed_test",
        "test_seed": int(test_seed),
        "validation_seed": int(validation_seed),
        "test_fraction": float(test_fraction),
        "validation_fraction": float(validation_fraction),
        "splits": build_fixed_test_split_ids(
            pair_ids,
            test_fraction=test_fraction,
            validation_fraction=validation_fraction,
            test_seed=test_seed,
            validation_seed=validation_seed,
        ),
    }
    save_json(manifest_path, payload)
    return manifest_path


def _summary_row(
    *,
    family_rank: int,
    family_row: dict[str, object],
    source_study_dir: Path,
    training_seed: int,
    validation_seed: int,
    validation_split_index: int,
    test_split_seed: int,
    run_dir: Path,
    duration_seconds: float,
    metrics_payload: dict[str, object],
) -> dict[str, object]:
    validation_metrics = metrics_payload["validation"]["metrics"]
    test_metrics = metrics_payload["test"]["metrics"]
    return {
        "family_rank": family_rank,
        "model_type": str(family_row["model_type"]),
        "source_study_dir": str(source_study_dir),
        "source_trial_number": int(family_row["best_trial_number"]),
        "source_best_value": float(family_row["best_value"]),
        "training_seed": int(training_seed),
        "validation_split_index": int(validation_split_index),
        "validation_seed": int(validation_seed),
        "test_split_seed": int(test_split_seed),
        "run_dir": str(run_dir),
        "duration_seconds": float(duration_seconds),
        "best_epoch": int(metrics_payload["best_epoch"]),
        "validation_corrected_mse": float(validation_metrics["corrected_mse"]),
        "test_corrected_mse": float(test_metrics["corrected_mse"]),
        "validation_corrected_linf": float(validation_metrics["corrected_linf"]),
        "test_corrected_linf": float(test_metrics["corrected_linf"]),
    }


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
    grouped: dict[str, list[dict[str, object]]] = {}
    for row in rows:
        grouped.setdefault(str(row["model_type"]), []).append(row)
    aggregates: list[dict[str, object]] = []
    for model_type, model_rows in sorted(grouped.items(), key=lambda item: item[1][0]["family_rank"]):
        val_mse = [float(row["validation_corrected_mse"]) for row in model_rows]
        test_mse = [float(row["test_corrected_mse"]) for row in model_rows]
        durations = [float(row["duration_seconds"]) for row in model_rows]
        aggregates.append(
            {
                "model_type": model_type,
                "n_runs": len(model_rows),
                "mean_validation_corrected_mse": sum(val_mse) / len(val_mse),
                "mean_test_corrected_mse": sum(test_mse) / len(test_mse),
                "mean_duration_seconds": sum(durations) / len(durations),
            }
        )
    return aggregates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the version-4 data-generation stability study.")
    parser.add_argument("--studies-root", type=Path, default=DEFAULT_STUDIES_DIR)
    parser.add_argument("--source-study-dir", type=Path, default=None)
    parser.add_argument("--study-name", type=str, default=DEFAULT_STUDY_NAME)
    parser.add_argument("--top-k", type=int, default=3)
    parser.add_argument("--training-seeds", nargs="+", type=int, default=list(DEFAULT_TRAINING_SEEDS))
    parser.add_argument("--validation-seeds", nargs="+", type=int, default=list(DEFAULT_VALIDATION_SEEDS))
    parser.add_argument("--test-split-seed", type=int, default=42)
    parser.add_argument("--val-fraction", type=float, default=None)
    parser.add_argument("--test-fraction", type=float, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--plan-only", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.studies_root = args.studies_root if args.studies_root.is_absolute() else PROJECT_ROOT / args.studies_root
    if args.source_study_dir is not None and not args.source_study_dir.is_absolute():
        args.source_study_dir = PROJECT_ROOT / args.source_study_dir
    source_study_dir = args.source_study_dir or _latest_source_study_dir(args.studies_root)
    study_dir = Path(args.studies_root) / args.study_name
    runs_root = study_dir / "runs"
    runs_root.mkdir(parents=True, exist_ok=True)

    top_families = _load_top_families(source_study_dir, top_k=args.top_k)
    plan_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    for family_rank, family_row in enumerate(top_families, start=1):
        base_config = load_trial_training_config(
            source_study_dir,
            int(family_row["best_trial_number"]),
            correction_runs_root=runs_root,
        )
        if not base_config.pair_dill.is_absolute():
            base_config = replace(base_config, pair_dill=PROJECT_ROOT / base_config.pair_dill)
        if args.val_fraction is not None:
            base_config = replace(base_config, val_fraction=float(args.val_fraction))
        if args.test_fraction is not None:
            base_config = replace(base_config, test_fraction=float(args.test_fraction))
        base_config = base_config.normalized()
        pair_bundle = load_pair_bundle(
            base_config.pair_dill,
            counts_length=base_config.counts_length,
            channel_start=base_config.channel_start,
            channel_stop=base_config.channel_stop,
            max_pairs=base_config.max_pairs,
            seed=base_config.seed,
            excluded_pair_ids=set(base_config.excluded_pair_ids),
        )
        validation_manifests: list[tuple[int, int, Path]] = []
        for validation_split_index, validation_seed in enumerate(args.validation_seeds, start=1):
            manifest_name = f"{family_row['model_type']}__valsplit_{validation_split_index:02d}"
            manifest_path = _write_split_manifest(
                study_dir=study_dir,
                manifest_name=manifest_name,
                pair_ids=list(pair_bundle.pair_ids),
                test_fraction=base_config.test_fraction,
                validation_fraction=base_config.val_fraction,
                test_seed=args.test_split_seed,
                validation_seed=validation_seed,
            )
            validation_manifests.append((validation_split_index, validation_seed, manifest_path))
        plan_rows.append(
            {
                "family_rank": family_rank,
                "model_type": str(family_row["model_type"]),
                "source_trial_number": int(family_row["best_trial_number"]),
                "n_runs": len(args.training_seeds) * len(validation_manifests),
            }
        )

        if args.plan_only:
            continue

        for training_seed in args.training_seeds:
            for validation_split_index, validation_seed, manifest_path in validation_manifests:
                base_name = (
                    f"{args.study_name}__{family_row['model_type']}__seed_{training_seed}"
                    f"__valsplit_{validation_split_index:02d}"
                )
                run_name = _unique_name(runs_root, base_name)
                run_config: TrainingConfig = replace(
                    base_config,
                    seed=int(training_seed),
                    split_manifest_path=manifest_path,
                    run_name=run_name,
                    output_root=runs_root,
                    smoke=bool(args.smoke),
                )
                start = time.monotonic()
                artifacts = train_delta_model(run_config)
                duration_seconds = time.monotonic() - start
                metrics_payload = artifacts.to_metrics_payload()
                summary_rows.append(
                    _summary_row(
                        family_rank=family_rank,
                        family_row=family_row,
                        source_study_dir=source_study_dir,
                        training_seed=training_seed,
                        validation_seed=validation_seed,
                        validation_split_index=validation_split_index,
                        test_split_seed=args.test_split_seed,
                        run_dir=artifacts.run_dir,
                        duration_seconds=duration_seconds,
                        metrics_payload=metrics_payload,
                    )
                )

    summary_payload = {
        "study_name": args.study_name,
        "version": 4,
        "source_study_dir": str(source_study_dir),
        "top_k": int(args.top_k),
        "training_seeds": [int(seed) for seed in args.training_seeds],
        "validation_seeds": [int(seed) for seed in args.validation_seeds],
        "test_split_seed": int(args.test_split_seed),
        "plan_rows": plan_rows,
        "completed_rows": summary_rows,
    }
    save_json(study_dir / "study_plan.json", summary_payload)
    _write_csv(study_dir / "study_plan.csv", plan_rows)
    if summary_rows:
        _write_csv(study_dir / "summary.csv", summary_rows)
        _write_csv(study_dir / "aggregate_summary.csv", _aggregate_rows(summary_rows))
    total_runs = sum(int(row["n_runs"]) for row in plan_rows)
    print(f"Prepared version-4 data-generation stability study at {study_dir}")
    print(f"Source study: {source_study_dir}")
    print(f"Selected families: {[row['model_type'] for row in plan_rows]}")
    print(f"Planned runs: {total_runs}")


if __name__ == "__main__":
    main()
