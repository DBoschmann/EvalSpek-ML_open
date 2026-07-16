from __future__ import annotations

import argparse
import csv
import json
import pickle
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.data.dataset_registry import DatasetRegistry
from regression.data.manifests import read_manifest
from regression.data.scenarios import (
    REGRESSION_AND_RECONSTRUCTION_ALGORITHMS,
    REGRESSION_ONLY_ALGORITHMS,
    resolve_scenario,
)
from regression.data_pipeline.exports.writer import ExportBundle, load_export_bundle
from regression.evaluation.metrics import summarize_composition_metrics
from regression.models.classical import build_classical_estimator
from regression.models.neural import build_neural_regressor
from regression.models.reconstructive import build_reconstructive_model
from regression.utils.paths import TABLES_DIR, ensure_dir
from regression.visualization.studies import ALGORITHM_ORDER, BestTrialRecord, load_best_trials, select_best_per_algorithm


CLASSICAL_ALGORITHMS = ("ridge", "random_forest", "svm", "xgboost")
CATEGORY_ALGORITHMS = {
    "overall": tuple(ALGORITHM_ORDER),
    "regression_only": tuple(REGRESSION_ONLY_ALGORITHMS),
    "regression_plus_reconstruction": tuple(REGRESSION_AND_RECONSTRUCTION_ALGORITHMS),
}
DEFAULT_COMPONENT_NAMES = ("Cl", "Fe")


@dataclass(frozen=True)
class EvaluationTarget:
    label: str
    selection_group: str
    record: BestTrialRecord


@dataclass(frozen=True)
class TestSplitData:
    sample_ids: list[str]
    bundle: ExportBundle
    indices: np.ndarray
    counts_log1p: np.ndarray
    composition: np.ndarray
    composition_sigma: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate how often the best saved models stay inside the test-set composition uncertainty bands."
    )
    parser.add_argument(
        "--studies-roots",
        nargs="+",
        type=Path,
        required=True,
        help="One or more study roots that contain best_trial.json artifacts.",
    )
    parser.add_argument(
        "--categories",
        nargs="+",
        choices=sorted(CATEGORY_ALGORITHMS),
        default=list(CATEGORY_ALGORITHMS),
        help="Winner categories to evaluate.",
    )
    parser.add_argument(
        "--selection-mode",
        choices=["categories", "all_algorithms"],
        default="categories",
        help="Whether to evaluate category winners or the best saved record for every algorithm.",
    )
    parser.add_argument(
        "--sigma-multiplier",
        type=float,
        default=1.0,
        help="Single sigma multiplier kept for backward compatibility when --sigma-multipliers is not provided.",
    )
    parser.add_argument(
        "--sigma-multipliers",
        nargs="+",
        type=float,
        default=None,
        help="One or more sigma multipliers. Prediction counts as covered when it lies within target +/- k * composition_sigma.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=TABLES_DIR / "uncertainty_coverage",
        help="Directory for CSV and JSON outputs.",
    )
    parser.add_argument(
        "--output-stem",
        type=str,
        default="best_category_uncertainty_coverage",
        help="Base filename for generated reports.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Torch seed used for reconstructive stochastic forward passes during replay.",
    )
    return parser.parse_args()


def _component_names(target_dim: int) -> list[str]:
    if target_dim == len(DEFAULT_COMPONENT_NAMES):
        return list(DEFAULT_COMPONENT_NAMES)
    return [f"component_{index}" for index in range(target_dim)]


def select_category_winners(records: list[BestTrialRecord], *, categories: list[str]) -> list[EvaluationTarget]:
    winners: list[EvaluationTarget] = []
    selected_records = select_best_per_algorithm(records, split="test")
    for category in categories:
        allowed_algorithms = set(CATEGORY_ALGORITHMS[category])
        candidates = [record for record in selected_records if record.algorithm in allowed_algorithms]
        if not candidates:
            raise FileNotFoundError(f"No candidate records found for category '{category}'.")
        winners.append(
            EvaluationTarget(
                label=category,
                selection_group="category",
                record=min(candidates, key=lambda record: record.test_composition_mse),
            )
        )
    return winners


def select_all_algorithm_targets(records: list[BestTrialRecord]) -> list[EvaluationTarget]:
    selected_records = select_best_per_algorithm(records, split="test")
    return [
        EvaluationTarget(label=record.algorithm, selection_group="algorithm", record=record)
        for record in selected_records
    ]


def _resolve_checkpoint_path(record: BestTrialRecord) -> Path:
    fallback_names = ("best_model.pt", "best_model.pkl")
    for fallback_name in fallback_names:
        candidate = record.path.parent / fallback_name
        if candidate.exists():
            return candidate
    payload = json.loads(record.path.read_text())
    checkpoint_value = payload.get("metrics", {}).get("checkpoint_path")
    if checkpoint_value:
        checkpoint_path = Path(checkpoint_value)
        candidates = []
        if checkpoint_path.is_absolute():
            candidates.append(checkpoint_path)
        candidates.extend([PROJECT_ROOT / checkpoint_path, record.path.parent / checkpoint_path])
        for candidate in candidates:
            if candidate.exists():
                return candidate
    raise FileNotFoundError(f"No checkpoint found for best-trial record '{record.path}'.")


def _load_study_config(record: BestTrialRecord) -> dict[str, Any]:
    config_path = record.path.parent / "study_config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing study_config.json next to '{record.path}'.")
    return json.loads(config_path.read_text())


def _bundle_index_by_id(bundle: ExportBundle) -> dict[str, int]:
    return {row["sample_id"]: index for index, row in enumerate(bundle.metadata_rows)}


def load_test_split(record: BestTrialRecord) -> TestSplitData:
    config = _load_study_config(record)
    manifest_path_value = config.get("split_manifest_path")
    if not manifest_path_value:
        raise KeyError(f"study_config.json for '{record.path}' is missing split_manifest_path.")
    manifest_path = Path(manifest_path_value)
    if not manifest_path.exists():
        raise FileNotFoundError(f"Split manifest '{manifest_path}' does not exist.")
    manifest = read_manifest(manifest_path)
    registry = DatasetRegistry()
    resolved = resolve_scenario(record.scenario, registry=registry)
    bundle = load_export_bundle(resolved.test_dataset.bundle_dir)
    sigma = np.asarray(bundle.arrays["composition_sigma"], dtype=np.float32)
    if sigma.ndim != 2 or sigma.shape[1] == 0:
        raise ValueError(
            f"Dataset '{resolved.test_dataset.name}' does not contain composition_sigma values required for uncertainty coverage."
        )
    index_by_id = _bundle_index_by_id(bundle)
    sample_ids = list(manifest["splits"]["test"])
    indices = np.asarray([index_by_id[sample_id] for sample_id in sample_ids], dtype=np.int64)
    composition = np.asarray(bundle.arrays["composition"][indices], dtype=np.float32)
    composition_sigma = np.asarray(bundle.arrays["composition_sigma"][indices], dtype=np.float32)
    if composition.shape != composition_sigma.shape:
        raise ValueError(
            f"composition shape {composition.shape} does not match composition_sigma shape {composition_sigma.shape}."
        )
    return TestSplitData(
        sample_ids=sample_ids,
        bundle=bundle,
        indices=indices,
        counts_log1p=np.asarray(bundle.arrays["counts_log1p"][indices], dtype=np.float32),
        composition=composition,
        composition_sigma=composition_sigma,
    )


def _slice_counts(bundle: ExportBundle, indices: np.ndarray, *, channel_start: int, channel_stop: int) -> np.ndarray:
    return np.asarray(bundle.arrays["counts_log1p"][indices, channel_start : channel_stop + 1], dtype=np.float32)


def _build_feature_matrix(
    bundle: ExportBundle,
    indices: np.ndarray,
    *,
    feature_mode: str,
    channel_start: int,
    channel_stop: int,
) -> np.ndarray:
    counts = _slice_counts(bundle, indices, channel_start=channel_start, channel_stop=channel_stop)
    peak_features = np.asarray(bundle.arrays["peak_features"][indices], dtype=np.float32)
    if feature_mode == "counts_only":
        return counts
    if feature_mode == "peak_only":
        return peak_features
    if feature_mode == "counts_peak_fused":
        return np.concatenate([counts, peak_features], axis=1).astype(np.float32)
    raise ValueError(f"Unsupported feature_mode '{feature_mode}'.")


def _predict_classical(record: BestTrialRecord, test_data: TestSplitData) -> np.ndarray:
    checkpoint_path = _resolve_checkpoint_path(record)
    with checkpoint_path.open("rb") as handle:
        checkpoint = pickle.load(handle)
    feature_matrix = _build_feature_matrix(
        test_data.bundle,
        test_data.indices,
        feature_mode=str(checkpoint["feature_mode"]),
        channel_start=int(checkpoint["channel_start"]),
        channel_stop=int(checkpoint["channel_stop"]),
    )
    scaler = checkpoint.get("scaler")
    if scaler is not None:
        feature_matrix = np.asarray(
            (feature_matrix - np.asarray(scaler["mean"], dtype=np.float32))
            / np.asarray(scaler["std"], dtype=np.float32),
            dtype=np.float32,
        )
    estimator = checkpoint.get("estimator")
    if estimator is None:
        estimator = build_classical_estimator(record.algorithm, checkpoint["params"], seed=42)
        raise ValueError(f"Checkpoint '{checkpoint_path}' is missing the fitted estimator payload.")
    return np.asarray(estimator.predict(feature_matrix), dtype=np.float32)


def _predict_direct_torch(record: BestTrialRecord, test_data: TestSplitData) -> np.ndarray:
    checkpoint = torch.load(_resolve_checkpoint_path(record), map_location="cpu")
    feature_matrix = _build_feature_matrix(
        test_data.bundle,
        test_data.indices,
        feature_mode=str(checkpoint["feature_mode"]),
        channel_start=int(checkpoint["channel_start"]),
        channel_stop=int(checkpoint["channel_stop"]),
    )
    scaler = checkpoint["input_scaler"]
    feature_matrix = np.asarray(
        (feature_matrix - np.asarray(scaler["mean"], dtype=np.float32))
        / np.asarray(scaler["std"], dtype=np.float32),
        dtype=np.float32,
    )
    model = build_neural_regressor(
        record.algorithm,
        input_dim=int(feature_matrix.shape[1]),
        target_dim=int(test_data.composition.shape[1]),
        params=checkpoint["params"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        normalized = model(torch.as_tensor(feature_matrix, dtype=torch.float32)).cpu().numpy().astype(np.float32)
    return normalized * np.asarray(checkpoint["target_std"], dtype=np.float32) + np.asarray(
        checkpoint["target_mean"], dtype=np.float32
    )


def _predict_reconstructive_torch(record: BestTrialRecord, test_data: TestSplitData, *, seed: int) -> np.ndarray:
    checkpoint = torch.load(_resolve_checkpoint_path(record), map_location="cpu")
    channel_start = int(checkpoint["channel_start"])
    channel_stop = int(checkpoint["channel_stop"])
    counts_window = _slice_counts(test_data.bundle, test_data.indices, channel_start=channel_start, channel_stop=channel_stop)
    model = build_reconstructive_model(
        record.algorithm,
        input_dim=int(counts_window.shape[1]),
        target_dim=int(test_data.composition.shape[1]),
        params=checkpoint["params"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        torch.manual_seed(seed)
        output = model(torch.as_tensor(counts_window, dtype=torch.float32))
    normalized = output["composition"].cpu().numpy().astype(np.float32)
    return normalized * np.asarray(checkpoint["target_std"], dtype=np.float32) + np.asarray(
        checkpoint["target_mean"], dtype=np.float32
    )


def predict_test_composition(record: BestTrialRecord, test_data: TestSplitData, *, seed: int) -> np.ndarray:
    if record.algorithm in CLASSICAL_ALGORITHMS:
        return _predict_classical(record, test_data)
    if record.algorithm in REGRESSION_ONLY_ALGORITHMS:
        return _predict_direct_torch(record, test_data)
    if record.algorithm in REGRESSION_AND_RECONSTRUCTION_ALGORITHMS:
        return _predict_reconstructive_torch(record, test_data, seed=seed)
    raise ValueError(f"Unsupported algorithm '{record.algorithm}'.")


def compute_uncertainty_coverage(
    targets: np.ndarray,
    predictions: np.ndarray,
    sigma: np.ndarray,
    *,
    sigma_multiplier: float,
) -> dict[str, Any]:
    if targets.shape != predictions.shape or targets.shape != sigma.shape:
        raise ValueError(
            f"targets, predictions, and sigma must all have the same shape; got {targets.shape}, {predictions.shape}, and {sigma.shape}."
        )
    if sigma_multiplier < 0.0:
        raise ValueError(f"sigma_multiplier must be non-negative, got {sigma_multiplier}.")
    lower = targets - sigma_multiplier * sigma
    upper = targets + sigma_multiplier * sigma
    within = np.logical_and(predictions >= lower, predictions <= upper)
    abs_error = np.abs(predictions - targets)
    all_within = np.all(within, axis=1)
    return {
        "within_mask": within,
        "all_within_mask": all_within,
        "per_component_count": within.sum(axis=0).astype(np.int64),
        "per_component_fraction": within.mean(axis=0),
        "all_components_count": int(all_within.sum()),
        "all_components_fraction": float(all_within.mean()),
        "mean_abs_error_per_component": abs_error.mean(axis=0),
        "mean_sigma_per_component": sigma.mean(axis=0),
    }


def _summary_row(
    winner: EvaluationTarget,
    test_data: TestSplitData,
    predictions: np.ndarray,
    coverage: dict[str, Any],
    *,
    sigma_multiplier: float,
) -> dict[str, Any]:
    component_names = _component_names(int(test_data.composition.shape[1]))
    metrics = summarize_composition_metrics(test_data.composition, predictions)
    row: dict[str, Any] = {
        "selection_group": winner.selection_group,
        "category": winner.label,
        "algorithm": winner.record.algorithm,
        "scenario": winner.record.scenario,
        "selected_metric_name": winner.record.metric_name,
        "sigma_multiplier": sigma_multiplier,
        "test_sample_count": int(test_data.composition.shape[0]),
        "saved_test_composition_mse": float(winner.record.test_composition_mse),
        "rerun_test_composition_mse": float(metrics["composition_mse"]),
        "all_components_within_count": int(coverage["all_components_count"]),
        "all_components_within_fraction": float(coverage["all_components_fraction"]),
        "best_trial_json": str(winner.record.path),
        "checkpoint_path": str(_resolve_checkpoint_path(winner.record)),
    }
    if "recon_global_mse" in winner.record.test_metrics:
        row["saved_test_recon_global_mse"] = float(winner.record.test_metrics["recon_global_mse"])
        row["saved_test_recon_peak_weighted_mse"] = float(winner.record.test_metrics["recon_peak_weighted_mse"])
        row["saved_test_recon_background_mse"] = float(winner.record.test_metrics["recon_background_mse"])
        row["saved_test_recon_huber"] = float(winner.record.test_metrics["recon_huber"])
    for index, component_name in enumerate(component_names):
        slug = component_name.lower()
        row[f"{slug}_within_count"] = int(coverage["per_component_count"][index])
        row[f"{slug}_within_fraction"] = float(coverage["per_component_fraction"][index])
        row[f"{slug}_mean_abs_error"] = float(coverage["mean_abs_error_per_component"][index])
        row[f"{slug}_mean_sigma"] = float(coverage["mean_sigma_per_component"][index])
    return row


def _prediction_rows(
    winner: EvaluationTarget,
    test_data: TestSplitData,
    predictions: np.ndarray,
    coverage: dict[str, Any],
    *,
    sigma_multiplier: float,
) -> list[dict[str, Any]]:
    component_names = _component_names(int(test_data.composition.shape[1]))
    rows: list[dict[str, Any]] = []
    within = np.asarray(coverage["within_mask"], dtype=bool)
    all_within = np.asarray(coverage["all_within_mask"], dtype=bool)
    for row_index, sample_id in enumerate(test_data.sample_ids):
        row: dict[str, Any] = {
            "selection_group": winner.selection_group,
            "category": winner.label,
            "algorithm": winner.record.algorithm,
            "scenario": winner.record.scenario,
            "sample_id": sample_id,
            "sigma_multiplier": sigma_multiplier,
            "all_components_within": bool(all_within[row_index]),
        }
        for component_index, component_name in enumerate(component_names):
            slug = component_name.lower()
            row[f"{slug}_target"] = float(test_data.composition[row_index, component_index])
            row[f"{slug}_prediction"] = float(predictions[row_index, component_index])
            row[f"{slug}_sigma"] = float(test_data.composition_sigma[row_index, component_index])
            row[f"{slug}_within"] = bool(within[row_index, component_index])
        rows.append(row)
    return rows


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> Path:
    ensure_dir(path.parent)
    fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def _write_json(path: Path, payload: dict[str, Any]) -> Path:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _print_markdown_table(rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    headers = [
        "category",
        "algorithm",
        "scenario",
        "saved_test_composition_mse",
        "rerun_test_composition_mse",
        "all_components_within_count",
        "all_components_within_fraction",
    ]
    component_slugs = sorted(
        key[:-13]
        for key in rows[0]
        if key.endswith("_within_count") and key != "all_components_within_count"
    )
    for slug in component_slugs:
        headers.extend([f"{slug}_within_count", f"{slug}_within_fraction"])
    print("| " + " | ".join(headers) + " |")
    print("| " + " | ".join(["---"] * len(headers)) + " |")
    for row in rows:
        values: list[str] = []
        for header in headers:
            value = row.get(header, "")
            if isinstance(value, float):
                values.append(f"{value:.6f}")
            else:
                values.append(str(value))
        print("| " + " | ".join(values) + " |")


def main() -> None:
    args = parse_args()
    records = load_best_trials(args.studies_roots)
    if args.selection_mode == "all_algorithms":
        winners = select_all_algorithm_targets(records)
    else:
        winners = select_category_winners(records, categories=list(args.categories))
    sigma_multipliers = (
        [float(value) for value in args.sigma_multipliers]
        if args.sigma_multipliers is not None
        else [float(args.sigma_multiplier)]
    )
    summary_rows: list[dict[str, Any]] = []
    prediction_rows: list[dict[str, Any]] = []
    for winner in winners:
        test_data = load_test_split(winner.record)
        predictions = predict_test_composition(winner.record, test_data, seed=int(args.seed))
        for sigma_multiplier in sigma_multipliers:
            coverage = compute_uncertainty_coverage(
                test_data.composition,
                predictions,
                test_data.composition_sigma,
                sigma_multiplier=sigma_multiplier,
            )
            summary_rows.append(
                _summary_row(
                    winner,
                    test_data,
                    predictions,
                    coverage,
                    sigma_multiplier=sigma_multiplier,
                )
            )
            prediction_rows.extend(
                _prediction_rows(
                    winner,
                    test_data,
                    predictions,
                    coverage,
                    sigma_multiplier=sigma_multiplier,
                )
            )

    ensure_dir(args.output_dir)
    summary_csv = _write_csv(args.output_dir / f"{args.output_stem}_summary.csv", summary_rows)
    predictions_csv = _write_csv(args.output_dir / f"{args.output_stem}_predictions.csv", prediction_rows)
    summary_json = _write_json(
        args.output_dir / f"{args.output_stem}_summary.json",
        {
            "sigma_multipliers": sigma_multipliers,
            "seed": int(args.seed),
            "studies_roots": [str(path) for path in args.studies_roots],
            "selection_mode": args.selection_mode,
            "categories": list(args.categories),
            "summary_rows": summary_rows,
        },
    )
    _print_markdown_table(summary_rows)
    print(summary_csv)
    print(predictions_csv)
    print(summary_json)


if __name__ == "__main__":
    main()
