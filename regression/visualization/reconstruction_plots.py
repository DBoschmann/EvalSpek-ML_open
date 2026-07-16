from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import torch

from regression.data.dataset_registry import DatasetRegistry
from regression.data.manifests import read_manifest
from regression.data.scenarios import resolve_scenario
from regression.data_pipeline.exports.writer import load_export_bundle
from regression.models.reconstructive import build_reconstructive_model
from regression.utils.paths import FIGURES_DIR, TABLES_DIR, ensure_dir
from regression.visualization.studies import (
    ALGORITHM_COLORS,
    ALGORITHM_LABELS,
    ALGORITHM_ORDER,
    BestTrialRecord,
    METRIC_SELECTION_NAMES,
    RECONSTRUCTION_METRICS,
    SCENARIO_LABELS,
    SCENARIO_ORDER,
    load_best_trials,
)


matplotlib.use("Agg")
import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate reconstruction-focused plots for regression studies.")
    parser.add_argument(
        "--studies-roots",
        nargs="*",
        type=Path,
        default=[
            Path("data/checkpoints/regression_v2/studies_full"),
            Path("data/checkpoints/regression_v2/studies_architecture_dual_head_constrained_additive"),
            Path("data/checkpoints/regression_v2/studies_mlp_free_dual_head"),
        ],
        help="Study roots to combine.",
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=FIGURES_DIR / "reconstruction_plots",
        help="Directory for generated figures.",
    )
    parser.add_argument(
        "--table-dir",
        type=Path,
        default=TABLES_DIR,
        help="Directory for generated CSV summaries.",
    )
    parser.add_argument(
        "--samples-per-scenario",
        type=int,
        default=6,
        help="Number of random held-out spectra to visualize per scenario.",
    )
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def _is_reconstructive_record(record: BestTrialRecord) -> bool:
    return all(metric in record.test_metrics for metric in RECONSTRUCTION_METRICS)


def _ordered_reconstructive_algorithms(records: list[BestTrialRecord]) -> list[str]:
    present = {record.algorithm for record in records if _is_reconstructive_record(record)}
    return [algorithm for algorithm in ALGORITHM_ORDER if algorithm in present]


def _has_accessible_checkpoint(record: BestTrialRecord) -> bool:
    try:
        return _checkpoint_path_for_record(record).exists()
    except Exception:
        return False


def select_reconstruction_representatives(records: list[BestTrialRecord]) -> list[BestTrialRecord]:
    selected: dict[tuple[str, str], BestTrialRecord] = {}
    reconstructive_records = [
        record
        for record in records
        if _is_reconstructive_record(record) and _has_accessible_checkpoint(record)
    ]
    for scenario in SCENARIO_ORDER:
        for algorithm in _ordered_reconstructive_algorithms(reconstructive_records):
            candidates = [
                record
                for record in reconstructive_records
                if record.scenario == scenario and record.algorithm == algorithm
            ]
            if not candidates:
                continue

            minima = {
                metric_name: min(record.test_metrics[metric_name] for record in candidates)
                for metric_name in RECONSTRUCTION_METRICS
            }

            def score(record: BestTrialRecord) -> tuple[float, float, float]:
                relative_logs = [
                    math.log((record.test_metrics[metric_name] + 1e-12) / (minima[metric_name] + 1e-12))
                    for metric_name in RECONSTRUCTION_METRICS
                ]
                return (
                    float(np.mean(relative_logs)),
                    float(record.test_metrics["recon_global_mse"]),
                    float(record.test_composition_mse),
                )

            selected[(scenario, algorithm)] = min(candidates, key=score)

    ordered: list[BestTrialRecord] = []
    for scenario in SCENARIO_ORDER:
        for algorithm in _ordered_reconstructive_algorithms(reconstructive_records):
            record = selected.get((scenario, algorithm))
            if record is not None:
                ordered.append(record)
    return ordered


def _resolve_split_manifest_path(records: list[BestTrialRecord], scenario: str) -> Path:
    manifest_counter: Counter[Path] = Counter()
    for record in records:
        if record.scenario != scenario:
            continue
        config_path = record.path.parent / "study_config.json"
        if not config_path.exists():
            continue
        payload = json.loads(config_path.read_text())
        manifest_path = payload.get("split_manifest_path")
        if manifest_path:
            manifest_counter[Path(manifest_path)] += 1
    if not manifest_counter:
        raise FileNotFoundError(f"No split_manifest_path found for scenario '{scenario}'.")
    return manifest_counter.most_common(1)[0][0]


def resolve_manifest_indices(
    metadata_rows: list[dict[str, object]],
    sample_ids: list[str],
    *,
    scenario: str,
    manifest_path: Path,
    bundle_dir: Path,
) -> np.ndarray:
    index_by_id = {str(row["sample_id"]): index for index, row in enumerate(metadata_rows)}
    missing = [sample_id for sample_id in sample_ids if sample_id not in index_by_id]
    if missing:
        preview = ", ".join(missing[:5])
        raise ValueError(
            f"Split manifest '{manifest_path}' for scenario '{scenario}' references sample ids "
            f"that are absent from export bundle '{bundle_dir}'. First missing ids: {preview}."
        )
    return np.asarray([index_by_id[sample_id] for sample_id in sample_ids], dtype=np.int64)


def load_scenario_test_data(
    scenario: str,
    *,
    records: list[BestTrialRecord],
) -> dict[str, np.ndarray | list[str]]:
    registry = DatasetRegistry()
    resolved = resolve_scenario(scenario, registry=registry)
    real_bundle = load_export_bundle(resolved.test_dataset.bundle_dir)
    manifest_path = _resolve_split_manifest_path(records, scenario)
    manifest = read_manifest(manifest_path)
    test_ids = list(manifest["splits"]["test"])
    test_idx = resolve_manifest_indices(
        real_bundle.metadata_rows,
        test_ids,
        scenario=scenario,
        manifest_path=manifest_path,
        bundle_dir=real_bundle.bundle_dir,
    )
    return {
        "sample_ids": test_ids,
        "counts_log1p": np.asarray(real_bundle.arrays["counts_log1p"][test_idx], dtype=np.float32),
        "composition": np.asarray(real_bundle.arrays["composition"][test_idx], dtype=np.float32),
    }


def _checkpoint_path_for_record(record: BestTrialRecord) -> Path:
    candidate = record.path.parent / "best_model.pt"
    if candidate.exists():
        return candidate
    payload = json.loads(record.path.read_text())
    checkpoint_path = Path(payload["metrics"]["checkpoint_path"])
    if checkpoint_path.is_absolute():
        return checkpoint_path
    repo_root = Path(__file__).resolve().parents[2]
    candidate = repo_root / checkpoint_path
    if candidate.exists():
        return candidate
    return checkpoint_path


def _record_channel_window(record: BestTrialRecord, *, full_width: int) -> tuple[int, int]:
    config_path = record.path.parent / "study_config.json"
    if config_path.exists():
        payload = json.loads(config_path.read_text())
        channel_start = int(payload.get("channel_start", 0))
        channel_stop = int(payload.get("channel_stop", full_width - 1))
    else:
        channel_start = 0
        channel_stop = full_width - 1
    if channel_start < 0 or channel_stop < channel_start or channel_stop >= full_width:
        raise ValueError(
            f"Invalid channel window {channel_start}..{channel_stop} for '{record.study_name}' with width {full_width}."
        )
    return channel_start, channel_stop


def load_model_predictions(
    record: BestTrialRecord,
    counts_log1p: np.ndarray,
    composition: np.ndarray,
    *,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    channel_start, channel_stop = _record_channel_window(record, full_width=int(counts_log1p.shape[1]))
    channel_indices = np.arange(channel_start, channel_stop + 1, dtype=np.int64)
    counts_window = np.asarray(counts_log1p[:, channel_start : channel_stop + 1], dtype=np.float32)
    checkpoint = torch.load(_checkpoint_path_for_record(record), map_location="cpu")
    params = checkpoint["params"]
    model = build_reconstructive_model(
        checkpoint["algorithm"],
        input_dim=int(counts_window.shape[1]),
        target_dim=int(composition.shape[1]),
        params=params,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        torch.manual_seed(seed)
        outputs = model(torch.as_tensor(counts_window, dtype=torch.float32))
    return channel_indices, counts_window, outputs["reconstruction"].cpu().numpy().astype(np.float32)


def write_representative_csv(records: list[BestTrialRecord], path: Path) -> Path:
    ensure_dir(path.parent)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scenario",
                "algorithm",
                "algorithm_label",
                "channel_start",
                "channel_stop",
                "selected_study_metric",
                "test_composition_mse",
                "recon_global_mse",
                "recon_peak_weighted_mse",
                "recon_background_mse",
                "recon_huber",
                "source_root_name",
                "best_trial_json",
            ],
        )
        writer.writeheader()
        for record in records:
            channel_start, channel_stop = _record_channel_window(record, full_width=16384)
            writer.writerow(
                {
                    "scenario": record.scenario,
                    "algorithm": record.algorithm,
                    "algorithm_label": ALGORITHM_LABELS[record.algorithm],
                    "channel_start": channel_start,
                    "channel_stop": channel_stop,
                    "selected_study_metric": record.metric_name,
                    "test_composition_mse": record.test_composition_mse,
                    "recon_global_mse": record.test_metrics["recon_global_mse"],
                    "recon_peak_weighted_mse": record.test_metrics["recon_peak_weighted_mse"],
                    "recon_background_mse": record.test_metrics["recon_background_mse"],
                    "recon_huber": record.test_metrics["recon_huber"],
                    "source_root_name": record.source_root_name,
                    "best_trial_json": str(record.path),
                }
            )
    return path


def _display_sample_id(sample_id: str) -> str:
    return sample_id.split("::", 1)[1] if "::" in sample_id else sample_id


def plot_average_absolute_error_curves(
    representatives: list[BestTrialRecord],
    *,
    output_dir: Path,
    samples_by_scenario: dict[str, dict[str, np.ndarray | list[str]]],
    seed: int,
) -> list[Path]:
    ensure_dir(output_dir)
    output_paths: list[Path] = []
    algorithms = _ordered_reconstructive_algorithms(representatives)
    for scenario in SCENARIO_ORDER:
        scenario_records = [record for record in representatives if record.scenario == scenario]
        if not scenario_records:
            continue
        counts = np.asarray(samples_by_scenario[scenario]["counts_log1p"], dtype=np.float32)
        composition = np.asarray(samples_by_scenario[scenario]["composition"], dtype=np.float32)
        fig, axis = plt.subplots(figsize=(18, 8))
        for index, algorithm in enumerate(algorithms):
            record = next((item for item in scenario_records if item.algorithm == algorithm), None)
            if record is None:
                continue
            channel_indices, counts_window, reconstructions = load_model_predictions(
                record,
                counts,
                composition,
                seed=seed + index,
            )
            mean_abs_error = np.mean(np.abs(reconstructions - counts_window), axis=0)
            axis.plot(
                channel_indices,
                mean_abs_error,
                color=ALGORITHM_COLORS[algorithm],
                linewidth=1.4,
                alpha=0.95,
                label=f"{ALGORITHM_LABELS[algorithm]} | mean={float(np.mean(mean_abs_error)):.3f}",
            )

        axis.set_title(
            f"{SCENARIO_LABELS[scenario]}: mean absolute reconstruction error by channel\nRepresentative run per algorithm chosen by best balanced reconstruction across the four test metrics",
            fontsize=13,
            pad=12,
        )
        axis.set_xlabel("Spectrum channel")
        axis.set_ylabel("Mean absolute error on log1p(counts)")
        axis.grid(axis="both", linestyle=":", linewidth=0.8, color="#ced4da")
        axis.set_axisbelow(True)
        axis.legend(loc="upper right", fontsize=9, frameon=False, ncol=2)
        fig.tight_layout()
        output_path = output_dir / f"average_absolute_error_{scenario}.png"
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        output_paths.append(output_path)
    return output_paths


def plot_ranked_reconstruction_triptychs(
    representatives: list[BestTrialRecord],
    *,
    output_dir: Path,
    samples_by_scenario: dict[str, dict[str, np.ndarray | list[str]]],
    seed: int,
) -> list[Path]:
    ensure_dir(output_dir)
    output_paths: list[Path] = []
    rank_labels = ("Best", "Median", "Worst")

    for record_index, record in enumerate(representatives):
        scenario_payload = samples_by_scenario.get(record.scenario)
        if scenario_payload is None:
            continue
        counts = np.asarray(scenario_payload["counts_log1p"], dtype=np.float32)
        composition = np.asarray(scenario_payload["composition"], dtype=np.float32)
        sample_ids = list(scenario_payload["sample_ids"])
        channel_indices, counts_window, reconstructions = load_model_predictions(
            record,
            counts,
            composition,
            seed=seed + record_index,
        )
        sample_mse = np.mean((reconstructions - counts_window) ** 2, axis=1)
        order = np.argsort(sample_mse)
        chosen = [int(order[0]), int(order[len(order) // 2]), int(order[-1])]

        fig, axes = plt.subplots(1, 3, figsize=(15.5, 3.9), sharex=True, sharey=True)
        for axis, rank_label, sample_index in zip(axes, rank_labels, chosen):
            axis.plot(
                channel_indices,
                counts_window[sample_index],
                color="#111111",
                linewidth=1.8,
                alpha=0.95,
                label="True spectrum",
            )
            axis.plot(
                channel_indices,
                reconstructions[sample_index],
                color=ALGORITHM_COLORS[record.algorithm],
                linewidth=1.2,
                alpha=0.92,
                label="Reconstruction",
            )
            axis.set_title(
                f"{rank_label} | {_display_sample_id(sample_ids[sample_index])}\n"
                f"global MSE={float(sample_mse[sample_index]):.4f}",
                fontsize=10,
            )
            axis.set_xlabel("Spectrum channel")
            axis.grid(axis="both", linestyle=":", linewidth=0.6, color="#e9ecef")
        axes[0].set_ylabel("log1p(counts)")
        handles, labels = axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.02))
        fig.suptitle(
            (
                f"{SCENARIO_LABELS[record.scenario]} | {ALGORITHM_LABELS[record.algorithm]} | "
                f"{METRIC_SELECTION_NAMES.get(record.metric_name, record.metric_name)}\n"
                f"Held-out best/median/worst spectra ranked by per-sample reconstruction MSE"
            ),
            fontsize=12,
            y=1.08,
        )
        fig.tight_layout(rect=(0, 0, 1, 0.95))
        output_path = output_dir / f"ranked_reconstructions_{record.scenario}_{record.algorithm}.png"
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        output_paths.append(output_path)

    return output_paths


def plot_random_reconstruction_overlays(
    representatives: list[BestTrialRecord],
    *,
    output_dir: Path,
    samples_by_scenario: dict[str, dict[str, np.ndarray | list[str]]],
    samples_per_scenario: int,
    seed: int,
) -> list[Path]:
    ensure_dir(output_dir)
    output_paths: list[Path] = []
    algorithms = _ordered_reconstructive_algorithms(representatives)
    for scenario_index, scenario in enumerate(SCENARIO_ORDER):
        scenario_records = [record for record in representatives if record.scenario == scenario]
        if not scenario_records:
            continue
        counts = np.asarray(samples_by_scenario[scenario]["counts_log1p"], dtype=np.float32)
        composition = np.asarray(samples_by_scenario[scenario]["composition"], dtype=np.float32)
        sample_ids = list(samples_by_scenario[scenario]["sample_ids"])
        rng = np.random.default_rng(seed + scenario_index)
        n_samples = min(samples_per_scenario, counts.shape[0])
        chosen = np.sort(rng.choice(counts.shape[0], size=n_samples, replace=False))

        predictions_by_algorithm: dict[str, np.ndarray] = {}
        channels_by_algorithm: dict[str, np.ndarray] = {}
        for index, algorithm in enumerate(algorithms):
            record = next((item for item in scenario_records if item.algorithm == algorithm), None)
            if record is None:
                continue
            channel_indices, _, reconstructions = load_model_predictions(
                record,
                counts[chosen],
                composition[chosen],
                seed=seed + 100 + index,
            )
            channels_by_algorithm[algorithm] = channel_indices
            predictions_by_algorithm[algorithm] = reconstructions

        scenario_windows = [
            _record_channel_window(record, full_width=int(counts.shape[1]))
            for record in scenario_records
        ]
        common_start = max(window[0] for window in scenario_windows)
        common_stop = min(window[1] for window in scenario_windows)
        if common_stop < common_start:
            raise ValueError(f"No overlapping reconstruction channel window for scenario '{scenario}'.")
        common_channels = np.arange(common_start, common_stop + 1, dtype=np.int64)

        ncols = 2
        nrows = int(math.ceil(n_samples / ncols))
        fig, axes = plt.subplots(nrows, ncols, figsize=(20, 3.8 * nrows), sharex=True, sharey=True)
        axes = np.atleast_1d(axes).reshape(nrows, ncols)
        flat_axes = axes.flatten()

        for panel_index, sample_index in enumerate(chosen):
            axis = flat_axes[panel_index]
            axis.plot(
                common_channels,
                counts[sample_index, common_start : common_stop + 1],
                color="#111111",
                linewidth=2.1,
                alpha=0.9,
                label="True spectrum" if panel_index == 0 else None,
            )
            for algorithm in algorithms:
                reconstruction = predictions_by_algorithm.get(algorithm)
                if reconstruction is None:
                    continue
                channel_indices = channels_by_algorithm[algorithm]
                start_offset = common_start - int(channel_indices[0])
                stop_offset = start_offset + common_channels.shape[0]
                axis.plot(
                    common_channels,
                    reconstruction[panel_index, start_offset:stop_offset],
                    color=ALGORITHM_COLORS[algorithm],
                    linewidth=1.0,
                    alpha=0.9,
                    label=ALGORITHM_LABELS[algorithm] if panel_index == 0 else None,
                )
            comp_text = ", ".join(f"{value:.2f}" for value in composition[sample_index])
            axis.set_title(f"{sample_ids[sample_index]} | composition=({comp_text})", fontsize=10)
            axis.grid(axis="both", linestyle=":", linewidth=0.6, color="#e9ecef")

        for axis in flat_axes[n_samples:]:
            axis.axis("off")

        fig.suptitle(
            f"{SCENARIO_LABELS[scenario]}: random held-out spectra reconstructed by all reconstruction-capable algorithms",
            fontsize=14,
            y=0.995,
        )
        handles, labels = flat_axes[0].get_legend_handles_labels()
        fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.01))
        fig.subplots_adjust(left=0.06, right=0.99, top=0.91, bottom=0.12, hspace=0.30, wspace=0.10)
        output_path = output_dir / f"random_reconstructions_{scenario}.png"
        fig.savefig(output_path, dpi=180, bbox_inches="tight")
        plt.close(fig)
        output_paths.append(output_path)
    return output_paths


def main() -> None:
    args = parse_args()
    figure_dir = ensure_dir(args.figure_dir)
    table_dir = ensure_dir(args.table_dir)

    records = load_best_trials(args.studies_roots)
    representatives = select_reconstruction_representatives(records)
    samples_by_scenario: dict[str, dict[str, np.ndarray | list[str]]] = {}
    skipped_scenarios: dict[str, str] = {}
    for scenario in SCENARIO_ORDER:
        if not any(record.scenario == scenario for record in representatives):
            continue
        try:
            samples_by_scenario[scenario] = load_scenario_test_data(scenario, records=representatives)
        except ValueError as exc:
            skipped_scenarios[scenario] = str(exc)

    if skipped_scenarios:
        for scenario, message in skipped_scenarios.items():
            print(f"Skipping scenario '{scenario}': {message}")

    representatives = [record for record in representatives if record.scenario in samples_by_scenario]
    if not representatives:
        raise RuntimeError("No reconstruction representatives remain after manifest validation.")

    representative_csv = write_representative_csv(
        representatives,
        table_dir / "reconstruction_representatives.csv",
    )
    average_paths = plot_average_absolute_error_curves(
        representatives,
        output_dir=figure_dir,
        samples_by_scenario=samples_by_scenario,
        seed=args.seed,
    )
    ranked_paths = plot_ranked_reconstruction_triptychs(
        representatives,
        output_dir=figure_dir,
        samples_by_scenario=samples_by_scenario,
        seed=args.seed,
    )
    random_paths = plot_random_reconstruction_overlays(
        representatives,
        output_dir=figure_dir,
        samples_by_scenario=samples_by_scenario,
        samples_per_scenario=args.samples_per_scenario,
        seed=args.seed,
    )

    print(representative_csv)
    for path in average_paths:
        print(path)
    for path in ranked_paths:
        print(path)
    for path in random_paths:
        print(path)


if __name__ == "__main__":
    main()
