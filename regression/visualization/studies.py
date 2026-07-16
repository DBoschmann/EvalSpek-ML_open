from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import numpy as np

from regression.utils.paths import (
    FIGURES_DIR,
    REGRESSION_V2_CHECKPOINTS_DIR,
    TABLES_DIR,
    ensure_dir,
)


matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm
from matplotlib.colors import LogNorm
from matplotlib.patches import Patch, Rectangle


SCENARIO_ORDER = [
    "real_only",
    "simulated_pretrain_real_finetune",
    "improved_simulated_pretrain_real_finetune",
    "improved_simulated_mixed_real_train",
]

SCENARIO_LABELS = {
    "real_only": "Real only",
    "simulated_pretrain_real_finetune": "Simulated pretrain -> real finetune",
    "improved_simulated_pretrain_real_finetune": "Improved simulated pretrain -> real finetune",
    "improved_simulated_mixed_real_train": "Real + improved simulated mixed train",
}

ALGORITHM_ORDER = [
    "ridge",
    "svm",
    "random_forest",
    "xgboost",
    "mlp_regressor",
    "cnn_regressor",
    "transformer_regressor",
    "mlp_ae",
    "mlp_vae",
    "cnn_ae",
    "cnn_vae",
    "transformer_ae",
    "transformer_vae",
    "dual_head_split_latent",
    "dual_head_split_latent_v2_base",
    "dual_head_split_latent_v2_independence",
    "dual_head_split_latent_v2_warmstart",
    "dual_head_split_latent_v2_peak_routing",
    "dual_head_split_latent_v2_adaptive_weight",
    "dual_head_constrained_additive",
    "dual_head_mlp_free_ae",
    "dual_head_mlp_free_vae",
]

ALGORITHM_LABELS = {
    "ridge": "Ridge",
    "svm": "SVM",
    "random_forest": "Random Forest",
    "xgboost": "XGBoost",
    "mlp_regressor": "MLP Regressor",
    "cnn_regressor": "CNN Regressor",
    "transformer_regressor": "Transformer Regressor",
    "mlp_ae": "MLP AE",
    "mlp_vae": "MLP VAE",
    "cnn_ae": "CNN AE",
    "cnn_vae": "CNN VAE",
    "transformer_ae": "Transformer AE",
    "transformer_vae": "Transformer VAE",
    "dual_head_split_latent": "Dual-Head Split-Latent",
    "dual_head_split_latent_v2_base": "Dual-Head Split-Latent v2 Base",
    "dual_head_split_latent_v2_independence": "Dual-Head Split-Latent v2 + Independence",
    "dual_head_split_latent_v2_warmstart": "Dual-Head Split-Latent v2 + Warmstart",
    "dual_head_split_latent_v2_peak_routing": "Dual-Head Split-Latent v2 + Peak Routing",
    "dual_head_split_latent_v2_adaptive_weight": "Dual-Head Split-Latent v2 + Adaptive Weight",
    "dual_head_constrained_additive": "Dual-Head Constrained Additive",
    "dual_head_mlp_free_ae": "Dual-Head MLP-Free AE",
    "dual_head_mlp_free_vae": "Dual-Head MLP-Free VAE",
}

ALGORITHM_COLORS = {
    "ridge": "#6c757d",
    "svm": "#868e96",
    "random_forest": "#495057",
    "xgboost": "#343a40",
    "mlp_regressor": "#0b7285",
    "cnn_regressor": "#1c7ed6",
    "transformer_regressor": "#364fc7",
    "mlp_ae": "#2b8a3e",
    "mlp_vae": "#5c940d",
    "cnn_ae": "#f08c00",
    "cnn_vae": "#e67700",
    "transformer_ae": "#c2255c",
    "transformer_vae": "#a61e4d",
    "dual_head_split_latent": "#d9480f",
    "dual_head_split_latent_v2_base": "#e8590c",
    "dual_head_split_latent_v2_independence": "#f08c00",
    "dual_head_split_latent_v2_warmstart": "#fab005",
    "dual_head_split_latent_v2_peak_routing": "#82c91e",
    "dual_head_split_latent_v2_adaptive_weight": "#2f9e44",
    "dual_head_constrained_additive": "#6741d9",
    "dual_head_mlp_free_ae": "#0c8599",
    "dual_head_mlp_free_vae": "#087f5b",
}

METRIC_LABELS = {
    "composition_mse": "comp",
    "recon_global_mse": "global",
    "recon_peak_weighted_mse": "peak",
    "recon_background_mse": "bg",
    "recon_huber": "huber",
}

METRIC_DISPLAY_NAMES = {
    "composition_mse": "Composition MSE",
    "recon_global_mse": "Recon Global MSE",
    "recon_peak_weighted_mse": "Recon Peak-weighted MSE",
    "recon_background_mse": "Recon Background MSE",
    "recon_huber": "Recon Huber",
}

METRIC_SELECTION_NAMES = {
    "composition_mse": "Selection: Composition",
    "recon_global_mse": "Selection: Global",
    "recon_peak_weighted_mse": "Selection: Peak-weighted",
    "recon_background_mse": "Selection: Background",
    "recon_huber": "Selection: Huber",
}

RECONSTRUCTION_METRICS = [
    "recon_global_mse",
    "recon_peak_weighted_mse",
    "recon_background_mse",
    "recon_huber",
]
METRIC_ORDER = ["composition_mse", *RECONSTRUCTION_METRICS]

METRIC_HATCHES = {
    "composition_mse": "",
    "recon_global_mse": "\\\\\\",
    "recon_peak_weighted_mse": "oo",
    "recon_background_mse": "..",
    "recon_huber": "xx",
}


@dataclass(frozen=True)
class BestTrialRecord:
    scenario: str
    algorithm: str
    metric_name: str
    study_name: str
    objective: float
    val_selected_metric_value: float
    test_selected_metric_value: float
    val_composition_mse: float
    test_composition_mse: float
    validation_metrics: dict[str, float]
    test_metrics: dict[str, float]
    path: Path
    source_root: Path
    source_root_name: str


@dataclass(frozen=True)
class TrialMetricRecord:
    scenario: str
    algorithm: str
    metric_name: str
    val_composition_mse: float
    test_composition_mse: float
    path: Path
    source_root: Path
    source_root_name: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot regression Optuna architecture performance by scenario.")
    parser.add_argument(
        "--studies-root",
        type=Path,
        default=REGRESSION_V2_CHECKPOINTS_DIR / "studies_full",
        help="Single root directory that contains regression study artifacts.",
    )
    parser.add_argument(
        "--studies-roots",
        nargs="*",
        type=Path,
        default=None,
        help="Optional list of study roots to combine in one comparison.",
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=FIGURES_DIR,
        help="Directory for generated figure files.",
    )
    parser.add_argument(
        "--table-dir",
        type=Path,
        default=TABLES_DIR,
        help="Directory for generated summary tables.",
    )
    parser.add_argument(
        "--split",
        choices=["validation", "test"],
        default="test",
        help="Metric split used to select the best study per algorithm within each scenario.",
    )
    parser.add_argument(
        "--output-stem",
        type=str,
        default="regression_architecture_performance_by_scenario",
        help="Base filename for the generated outputs.",
    )
    return parser.parse_args()


def _read_best_trial(path: Path, *, source_root: Path) -> BestTrialRecord:
    payload = json.loads(path.read_text())
    metrics = payload["metrics"]
    validation = metrics["validation"]
    test = metrics["test"]
    validation_metrics = {str(key): float(value) for key, value in validation.items() if isinstance(value, (int, float))}
    test_metrics = {str(key): float(value) for key, value in test.items() if isinstance(value, (int, float))}
    return BestTrialRecord(
        scenario=str(payload["scenario"]),
        algorithm=str(payload["algorithm"]),
        metric_name=str(payload["metric_name"]),
        study_name=str(payload["study_name"]),
        objective=float(payload["objective"]),
        val_selected_metric_value=float(validation[payload["metric_name"]]),
        test_selected_metric_value=float(test[payload["metric_name"]]),
        val_composition_mse=float(validation["composition_mse"]),
        test_composition_mse=float(test["composition_mse"]),
        validation_metrics=validation_metrics,
        test_metrics=test_metrics,
        path=path,
        source_root=source_root,
        source_root_name=source_root.name,
    )


def load_best_trials(study_roots: list[Path]) -> list[BestTrialRecord]:
    records: list[BestTrialRecord] = []
    for studies_root in study_roots:
        records.extend(_read_best_trial(path, source_root=studies_root) for path in studies_root.rglob("best_trial.json"))
    if not records:
        roots_text = ", ".join(str(root) for root in study_roots)
        raise FileNotFoundError(f"No best_trial.json files found under {roots_text}.")
    return records


def _read_completed_trial(metrics_path: Path, *, source_root: Path) -> TrialMetricRecord | None:
    relative = metrics_path.relative_to(source_root)
    if len(relative.parts) < 7:
        return None
    scenario, _regression_type, algorithm, metric_name = relative.parts[:4]
    payload = json.loads(metrics_path.read_text())
    validation = payload.get("validation", {})
    test = payload.get("test", {})
    if "composition_mse" not in validation or "composition_mse" not in test:
        return None
    return TrialMetricRecord(
        scenario=str(scenario),
        algorithm=str(algorithm),
        metric_name=str(metric_name),
        val_composition_mse=float(validation["composition_mse"]),
        test_composition_mse=float(test["composition_mse"]),
        path=metrics_path,
        source_root=source_root,
        source_root_name=source_root.name,
    )


def load_completed_trials(study_roots: list[Path]) -> list[TrialMetricRecord]:
    records: list[TrialMetricRecord] = []
    for studies_root in study_roots:
        for metrics_path in studies_root.glob("**/trials/trial_*/metrics.json"):
            record = _read_completed_trial(metrics_path, source_root=studies_root)
            if record is not None:
                records.append(record)
    return records


def compute_topk_trial_stats(
    trials: list[TrialMetricRecord],
    *,
    split: str,
    top_k: int = 5,
) -> dict[tuple[str, str], dict[str, float]]:
    grouped: dict[tuple[str, str], list[TrialMetricRecord]] = {}
    for trial in trials:
        grouped.setdefault((trial.scenario, trial.algorithm), []).append(trial)

    stats: dict[tuple[str, str], dict[str, float]] = {}
    for key, candidates in grouped.items():
        if split == "validation":
            ranked = sorted(candidates, key=lambda trial: trial.val_composition_mse)
        else:
            ranked = sorted(candidates, key=lambda trial: trial.test_composition_mse)
        selected = ranked[:top_k]
        values = np.asarray([trial.test_composition_mse for trial in selected], dtype=np.float64)
        if values.size == 0:
            continue
        std_value = float(np.std(values, ddof=1)) if values.size > 1 else 0.0
        stats[key] = {
            "count": float(values.size),
            "mean_test_composition_mse": float(np.mean(values)),
            "std_test_composition_mse": std_value,
        }
    return stats


def select_best_per_algorithm(records: list[BestTrialRecord], *, split: str) -> list[BestTrialRecord]:
    selected: dict[tuple[str, str], BestTrialRecord] = {}
    for record in records:
        key = (record.scenario, record.algorithm)
        score = record.test_composition_mse if split == "test" else record.val_composition_mse
        current = selected.get(key)
        if current is None:
            selected[key] = record
            continue
        current_score = current.test_composition_mse if split == "test" else current.val_composition_mse
        if score < current_score:
            selected[key] = record
    ordered: list[BestTrialRecord] = []
    for scenario in SCENARIO_ORDER:
        for algorithm in ALGORITHM_ORDER:
            record = selected.get((scenario, algorithm))
            if record is not None:
                ordered.append(record)
    return ordered


def write_summary_csv(records: list[BestTrialRecord], path: Path, *, topk_stats: dict[tuple[str, str], dict[str, float]] | None = None) -> Path:
    ensure_dir(path.parent)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scenario",
                "scenario_label",
                "algorithm",
                "algorithm_label",
                "selected_metric_name",
                "selected_metric_label",
                "selected_metric_display_name",
                "validation_composition_mse",
                "test_composition_mse",
                "validation_selected_metric_value",
                "test_selected_metric_value",
                "objective",
                "test_recon_global_mse",
                "test_recon_peak_weighted_mse",
                "test_recon_background_mse",
                "test_recon_huber",
                "top5_test_composition_mse_std",
                "top5_test_composition_mse_mean",
                "top5_test_composition_mse_n",
                "source_root_name",
                "source_root",
                "study_name",
                "best_trial_json",
            ],
        )
        writer.writeheader()
        for record in records:
            stats = (topk_stats or {}).get((record.scenario, record.algorithm), {})
            writer.writerow(
                {
                    "scenario": record.scenario,
                    "scenario_label": SCENARIO_LABELS[record.scenario],
                    "algorithm": record.algorithm,
                    "algorithm_label": ALGORITHM_LABELS[record.algorithm],
                    "selected_metric_name": record.metric_name,
                    "selected_metric_label": METRIC_LABELS.get(record.metric_name, record.metric_name),
                    "selected_metric_display_name": METRIC_DISPLAY_NAMES.get(record.metric_name, record.metric_name),
                    "validation_composition_mse": record.val_composition_mse,
                    "test_composition_mse": record.test_composition_mse,
                    "validation_selected_metric_value": record.val_selected_metric_value,
                    "test_selected_metric_value": record.test_selected_metric_value,
                    "objective": record.objective,
                    "test_recon_global_mse": record.test_metrics.get("recon_global_mse"),
                    "test_recon_peak_weighted_mse": record.test_metrics.get("recon_peak_weighted_mse"),
                    "test_recon_background_mse": record.test_metrics.get("recon_background_mse"),
                    "test_recon_huber": record.test_metrics.get("recon_huber"),
                    "top5_test_composition_mse_std": stats.get("std_test_composition_mse"),
                    "top5_test_composition_mse_mean": stats.get("mean_test_composition_mse"),
                    "top5_test_composition_mse_n": int(stats["count"]) if "count" in stats else None,
                    "source_root_name": record.source_root_name,
                    "source_root": str(record.source_root),
                    "study_name": record.study_name,
                    "best_trial_json": str(record.path),
                }
            )
    return path


def write_all_metrics_csv(records: list[BestTrialRecord], path: Path, *, split: str) -> Path:
    ensure_dir(path.parent)
    record_map = _record_lookup(records)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "scenario",
                "scenario_label",
                "algorithm",
                "algorithm_label",
                "metric_name",
                "metric_display_name",
                "source_metric_name",
                "source_metric_display_name",
                "derived_metric_column_record",
                "validation_composition_mse",
                "test_composition_mse",
                "validation_metric_value",
                "test_metric_value",
                "test_recon_global_mse",
                "test_recon_peak_weighted_mse",
                "test_recon_background_mse",
                "test_recon_huber",
                "source_root_name",
                "source_root",
                "study_name",
                "best_trial_json",
            ],
        )
        writer.writeheader()
        for scenario in SCENARIO_ORDER:
            for algorithm in ALGORITHM_ORDER:
                for metric_name in METRIC_ORDER:
                    record, derived = _resolve_metric_column_record(
                        records,
                        record_map,
                        scenario=scenario,
                        algorithm=algorithm,
                        metric_name=metric_name,
                        split=split,
                    )
                    if record is None:
                        continue
                    writer.writerow(
                        {
                            "scenario": record.scenario,
                            "scenario_label": SCENARIO_LABELS[record.scenario],
                            "algorithm": record.algorithm,
                            "algorithm_label": ALGORITHM_LABELS[record.algorithm],
                            "metric_name": metric_name,
                            "metric_display_name": METRIC_DISPLAY_NAMES.get(metric_name, metric_name),
                            "source_metric_name": record.metric_name,
                            "source_metric_display_name": METRIC_DISPLAY_NAMES.get(record.metric_name, record.metric_name),
                            "derived_metric_column_record": derived,
                            "validation_composition_mse": record.val_composition_mse,
                            "test_composition_mse": record.test_composition_mse,
                            "validation_metric_value": _metric_value_for_column(record, metric_name, split="validation"),
                            "test_metric_value": _metric_value_for_column(record, metric_name, split="test"),
                            "test_recon_global_mse": record.test_metrics.get("recon_global_mse"),
                            "test_recon_peak_weighted_mse": record.test_metrics.get("recon_peak_weighted_mse"),
                            "test_recon_background_mse": record.test_metrics.get("recon_background_mse"),
                            "test_recon_huber": record.test_metrics.get("recon_huber"),
                            "source_root_name": record.source_root_name,
                            "source_root": str(record.source_root),
                            "study_name": record.study_name,
                            "best_trial_json": str(record.path),
                        }
                    )
    return path


def _scenario_records(records: list[BestTrialRecord], scenario: str) -> list[BestTrialRecord]:
    by_algorithm = {record.algorithm: record for record in records if record.scenario == scenario}
    return [by_algorithm[algorithm] for algorithm in ALGORITHM_ORDER if algorithm in by_algorithm]


def _record_lookup(records: list[BestTrialRecord]) -> dict[tuple[str, str, str], BestTrialRecord]:
    return {(record.scenario, record.algorithm, record.metric_name): record for record in records}


def _resolve_metric_column_record(
    records: list[BestTrialRecord],
    record_map: dict[tuple[str, str, str], BestTrialRecord],
    *,
    scenario: str,
    algorithm: str,
    metric_name: str,
    split: str,
) -> tuple[BestTrialRecord | None, bool]:
    exact = record_map.get((scenario, algorithm, metric_name))
    if exact is not None:
        return exact, False
    if metric_name != "composition_mse":
        return None, False
    candidates = [record for record in records if record.scenario == scenario and record.algorithm == algorithm]
    if not candidates:
        return None, False
    if split == "validation":
        best = min(candidates, key=lambda record: record.val_composition_mse)
    else:
        best = min(candidates, key=lambda record: record.test_composition_mse)
    return best, True


def _metric_value_for_column(record: BestTrialRecord, metric_name: str, *, split: str) -> float | None:
    if split == "validation":
        if metric_name == "composition_mse":
            return record.val_composition_mse
        return record.validation_metrics.get(metric_name)
    if metric_name == "composition_mse":
        return record.test_composition_mse
    return record.test_metrics.get(metric_name)


def plot_bar_chart(
    records: list[BestTrialRecord],
    path: Path,
    *,
    split: str,
    topk_stats: dict[tuple[str, str], dict[str, float]] | None = None,
) -> Path:
    ensure_dir(path.parent)
    fig, axes = plt.subplots(1, len(SCENARIO_ORDER), figsize=(20, 9.5), sharey=True)
    if len(SCENARIO_ORDER) == 1:
        axes = [axes]

    max_value = max(
        record.test_composition_mse + (topk_stats or {}).get((record.scenario, record.algorithm), {}).get("std_test_composition_mse", 0.0)
        for record in records
    ) * 1.45
    min_value = min(record.test_composition_mse for record in records) * 0.7

    for index, scenario in enumerate(SCENARIO_ORDER):
        axis = axes[index]
        scenario_records = _scenario_records(records, scenario)
        values = [record.test_composition_mse for record in scenario_records]
        errors = [
            (topk_stats or {}).get((record.scenario, record.algorithm), {}).get("std_test_composition_mse", 0.0)
            for record in scenario_records
        ]
        positions = np.arange(len(scenario_records))
        colors = [ALGORITHM_COLORS[record.algorithm] for record in scenario_records]
        bars = axis.barh(
            positions,
            values,
            xerr=np.asarray(errors, dtype=np.float64),
            color=colors,
            edgecolor="#212529",
            linewidth=0.7,
            error_kw={"elinewidth": 1.1, "ecolor": "#212529", "capsize": 3},
        )
        axis.set_title(SCENARIO_LABELS[scenario], fontsize=11, pad=12)
        axis.set_xscale("log")
        axis.set_xlim(min_value, max_value)
        axis.grid(axis="x", which="both", linestyle=":", linewidth=0.8, color="#adb5bd")
        axis.set_axisbelow(True)

        axis.set_yticks(positions, [ALGORITHM_LABELS[record.algorithm] for record in scenario_records])
        if index == 0:
            axis.tick_params(axis="y", labelsize=9, labelleft=True)
        else:
            axis.tick_params(axis="y", labelleft=False)

        best_record = min(scenario_records, key=lambda record: record.test_composition_mse)
        for bar, record, error in zip(bars, scenario_records, errors):
            bar.set_hatch(METRIC_HATCHES.get(record.metric_name, ""))
            if record.algorithm == best_record.algorithm:
                bar.set_linewidth(1.6)
                bar.set_edgecolor("#000000")
            axis.text(
                (bar.get_width() + max(error, 0.0)) * 1.04,
                bar.get_y() + bar.get_height() / 2.0,
                f"comp={record.test_composition_mse:.2e} | {METRIC_SELECTION_NAMES.get(record.metric_name, record.metric_name)}",
                va="center",
                ha="left",
                fontsize=8,
                color="#212529",
            )

        axis.invert_yaxis()
        axis.set_xlabel("Best test composition MSE")

    fig.suptitle(
        f"Regression v2 Optuna performance by scenario\nBest {split} composition MSE selected per algorithm; bars show test composition MSE, error bars show std of the top 5 completed trials, and hatch shows the selected Optuna objective",
        fontsize=14,
        y=0.98,
    )
    legend_handles = [
        Patch(
            facecolor="#ced4da",
            edgecolor="#212529",
            hatch=METRIC_HATCHES[metric_name],
            label=METRIC_DISPLAY_NAMES[metric_name],
        )
        for metric_name in ["composition_mse", *RECONSTRUCTION_METRICS]
    ]
    fig.legend(handles=legend_handles, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 0.01), fontsize=9)
    fig.subplots_adjust(left=0.22, right=0.98, top=0.88, bottom=0.14, wspace=0.2)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_heatmap(records: list[BestTrialRecord], path: Path, *, split: str) -> Path:
    ensure_dir(path.parent)
    matrix = np.zeros((len(ALGORITHM_ORDER), len(SCENARIO_ORDER)), dtype=np.float64)
    annotation = [["" for _ in SCENARIO_ORDER] for _ in ALGORITHM_ORDER]
    record_map = {(record.algorithm, record.scenario): record for record in records}

    for row_index, algorithm in enumerate(ALGORITHM_ORDER):
        for col_index, scenario in enumerate(SCENARIO_ORDER):
            record = record_map.get((algorithm, scenario))
            if record is None:
                matrix[row_index, col_index] = np.nan
                annotation[row_index][col_index] = "n/a"
                continue
            matrix[row_index, col_index] = record.test_composition_mse
            annotation[row_index][col_index] = (
                f"{record.test_composition_mse:.1e}\n{METRIC_DISPLAY_NAMES.get(record.metric_name, record.metric_name)}"
            )

    finite_values = matrix[np.isfinite(matrix)]
    fig, axis = plt.subplots(figsize=(8.5, 10))
    image = axis.imshow(
        matrix,
        aspect="auto",
        cmap="viridis_r",
        norm=LogNorm(vmin=float(np.nanmin(finite_values)), vmax=float(np.nanmax(finite_values))),
    )
    axis.set_xticks(np.arange(len(SCENARIO_ORDER)), [SCENARIO_LABELS[scenario] for scenario in SCENARIO_ORDER], rotation=20, ha="right")
    axis.set_yticks(np.arange(len(ALGORITHM_ORDER)), [ALGORITHM_LABELS[algorithm] for algorithm in ALGORITHM_ORDER])
    axis.set_title(
        f"Regression v2 Optuna heatmap\nBest {split} composition MSE selected per algorithm; cells show test composition MSE",
        fontsize=13,
        pad=14,
    )

    for row_index, algorithm in enumerate(ALGORITHM_ORDER):
        for col_index, scenario in enumerate(SCENARIO_ORDER):
            label = annotation[row_index][col_index]
            value = matrix[row_index, col_index]
            text_color = "#ffffff" if np.isfinite(value) and value > np.nanmedian(finite_values) else "#111111"
            axis.text(col_index, row_index, label, ha="center", va="center", fontsize=8, color=text_color)

    colorbar = fig.colorbar(image, ax=axis, shrink=0.9)
    colorbar.set_label("Test composition MSE (log scale)")
    fig.tight_layout()
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_reconstruction_heatmaps(records: list[BestTrialRecord], path: Path) -> Path:
    ensure_dir(path.parent)
    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    axes = axes.flatten()
    record_map = {(record.algorithm, record.scenario): record for record in records}

    for axis_index, (axis, metric_name) in enumerate(zip(axes, RECONSTRUCTION_METRICS)):
        matrix = np.full((len(ALGORITHM_ORDER), len(SCENARIO_ORDER)), np.nan, dtype=np.float64)
        annotations = [["n/a" for _ in SCENARIO_ORDER] for _ in ALGORITHM_ORDER]

        for row_index, algorithm in enumerate(ALGORITHM_ORDER):
            for col_index, scenario in enumerate(SCENARIO_ORDER):
                record = record_map.get((algorithm, scenario))
                if record is None:
                    continue
                metric_value = record.test_metrics.get(metric_name)
                if metric_value is None:
                    continue
                matrix[row_index, col_index] = metric_value
                selected_marker = " *" if record.metric_name == metric_name else ""
                annotations[row_index][col_index] = f"{metric_value:.1e}{selected_marker}"

        finite_values = matrix[np.isfinite(matrix)]
        if finite_values.size == 0:
            axis.axis("off")
            continue

        image = axis.imshow(
            matrix,
            aspect="auto",
            cmap="magma_r",
            norm=LogNorm(vmin=float(np.nanmin(finite_values)), vmax=float(np.nanmax(finite_values))),
        )
        axis.set_xticks(
            np.arange(len(SCENARIO_ORDER)),
            [SCENARIO_LABELS[scenario] for scenario in SCENARIO_ORDER],
            rotation=20,
            ha="right",
        )
        axis.set_yticks(np.arange(len(ALGORITHM_ORDER)), [ALGORITHM_LABELS[algorithm] for algorithm in ALGORITHM_ORDER])
        if axis_index % 2 == 1:
            axis.tick_params(axis="y", labelleft=False)
        axis.set_title(METRIC_DISPLAY_NAMES[metric_name], fontsize=12, pad=10)

        threshold = float(np.nanmedian(finite_values))
        for row_index, algorithm in enumerate(ALGORITHM_ORDER):
            for col_index, scenario in enumerate(SCENARIO_ORDER):
                label = annotations[row_index][col_index]
                value = matrix[row_index, col_index]
                if np.isfinite(value):
                    text_color = "#ffffff" if value > threshold else "#111111"
                    axis.text(col_index, row_index, label, ha="center", va="center", fontsize=8, color=text_color)
                    if record_map[(algorithm, scenario)].metric_name == metric_name:
                        axis.add_patch(
                            Rectangle(
                                (col_index - 0.5, row_index - 0.5),
                                1.0,
                                1.0,
                                fill=False,
                                edgecolor="#111111",
                                linewidth=2.0,
                            )
                        )
                else:
                    axis.text(col_index, row_index, label, ha="center", va="center", fontsize=8, color="#6c757d")

        colorbar = fig.colorbar(image, ax=axis, shrink=0.82, pad=0.03)
        colorbar.set_label(f"{METRIC_DISPLAY_NAMES[metric_name]} (log scale)")

    fig.suptitle(
        "Regression v2 reconstruction metrics by scenario\nCells show test reconstruction error for the same runs selected in the composition plot; outlined cells mark the objective used to select that run",
        fontsize=14,
        y=0.98,
    )
    fig.subplots_adjust(left=0.17, right=0.97, top=0.90, bottom=0.12, wspace=0.34, hspace=0.28)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_composition_metric_columns(records: list[BestTrialRecord], path: Path, *, split: str) -> Path:
    ensure_dir(path.parent)
    record_map = _record_lookup(records)
    finite_values = np.asarray([record.test_composition_mse for record in records], dtype=np.float64)
    norm = LogNorm(vmin=float(np.nanmin(finite_values)), vmax=float(np.nanmax(finite_values)))

    fig, axes = plt.subplots(1, len(SCENARIO_ORDER), figsize=(19, 10), sharey=True)
    if len(SCENARIO_ORDER) == 1:
        axes = [axes]

    for index, scenario in enumerate(SCENARIO_ORDER):
        axis = axes[index]
        matrix = np.full((len(ALGORITHM_ORDER), len(METRIC_ORDER)), np.nan, dtype=np.float64)
        annotations = [["n/a" for _ in METRIC_ORDER] for _ in ALGORITHM_ORDER]

        for row_index, algorithm in enumerate(ALGORITHM_ORDER):
            for col_index, metric_name in enumerate(METRIC_ORDER):
                record, derived = _resolve_metric_column_record(
                    records,
                    record_map,
                    scenario=scenario,
                    algorithm=algorithm,
                    metric_name=metric_name,
                    split=split,
                )
                if record is None:
                    continue
                matrix[row_index, col_index] = record.test_composition_mse
                if derived:
                    annotations[row_index][col_index] = f"{record.test_composition_mse:.1e}\nfrom {METRIC_LABELS.get(record.metric_name, record.metric_name)}"
                else:
                    annotations[row_index][col_index] = f"{record.test_composition_mse:.1e}"

        image = axis.imshow(matrix, aspect="auto", cmap="viridis_r", norm=norm)
        axis.set_title(SCENARIO_LABELS[scenario], fontsize=12, pad=12)
        axis.set_xticks(
            np.arange(len(METRIC_ORDER)),
            [METRIC_DISPLAY_NAMES[metric_name].replace("Recon ", "").replace("Composition ", "Comp ") for metric_name in METRIC_ORDER],
            rotation=25,
            ha="right",
        )
        axis.set_yticks(np.arange(len(ALGORITHM_ORDER)), [ALGORITHM_LABELS[algorithm] for algorithm in ALGORITHM_ORDER])
        if index != 0:
            axis.tick_params(axis="y", labelleft=False)

        threshold = float(np.nanmedian(finite_values))
        for row_index in range(len(ALGORITHM_ORDER)):
            for col_index in range(len(METRIC_ORDER)):
                value = matrix[row_index, col_index]
                label = annotations[row_index][col_index]
                if np.isfinite(value):
                    text_color = "#ffffff" if value > threshold else "#111111"
                else:
                    text_color = "#6c757d"
                axis.text(col_index, row_index, label, ha="center", va="center", fontsize=7.5, color=text_color)

        for separator in np.arange(-0.5, len(METRIC_ORDER), 1.0):
            axis.axvline(separator, color="#dee2e6", linewidth=0.8)
        for separator in np.arange(-0.5, len(ALGORITHM_ORDER), 1.0):
            axis.axhline(separator, color="#f1f3f5", linewidth=0.6)

    fig.suptitle(
        "Regression v2 composition performance with independent metric columns\nCells show test composition MSE for each scenario / architecture / study metric combination; for reconstructive architectures, Comp MSE is taken from the reconstruction study with the best composition MSE",
        fontsize=14,
        y=0.98,
    )
    fig.subplots_adjust(left=0.10, right=0.91, top=0.88, bottom=0.18, wspace=0.14)
    cax = fig.add_axes([0.93, 0.23, 0.015, 0.58])
    colorbar = fig.colorbar(image, cax=cax)
    colorbar.set_label("Test composition MSE (log scale)")
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_corresponding_metric_error_columns(records: list[BestTrialRecord], path: Path, *, split: str) -> Path:
    ensure_dir(path.parent)
    record_map = _record_lookup(records)
    best_by_metric: dict[str, float] = {}
    for metric_name in METRIC_ORDER:
        values = []
        for scenario in SCENARIO_ORDER:
            for algorithm in ALGORITHM_ORDER:
                record, _ = _resolve_metric_column_record(
                    records,
                    record_map,
                    scenario=scenario,
                    algorithm=algorithm,
                    metric_name=metric_name,
                    split=split,
                )
                if record is None:
                    continue
                value = _metric_value_for_column(record, metric_name, split="test")
                if value is not None:
                    values.append(value)
        values = np.asarray(values, dtype=np.float64)
        best_by_metric[metric_name] = float(np.nanmin(values))

    relative_values = []
    for metric_name in METRIC_ORDER:
        for scenario in SCENARIO_ORDER:
            for algorithm in ALGORITHM_ORDER:
                record, _ = _resolve_metric_column_record(
                    records,
                    record_map,
                    scenario=scenario,
                    algorithm=algorithm,
                    metric_name=metric_name,
                    split=split,
                )
                if record is None:
                    continue
                value = _metric_value_for_column(record, metric_name, split="test")
                if value is None:
                    continue
                relative_values.append(100.0 * value / best_by_metric[metric_name])
    relative_values = np.asarray(relative_values, dtype=np.float64)
    norm = LogNorm(vmin=100.0, vmax=max(101.0, float(np.nanmax(relative_values))))

    fig, axes = plt.subplots(1, len(SCENARIO_ORDER), figsize=(19, 10), sharey=True)
    if len(SCENARIO_ORDER) == 1:
        axes = [axes]
    cmap = matplotlib.colormaps["magma_r"]

    for index, scenario in enumerate(SCENARIO_ORDER):
        axis = axes[index]
        rgba = np.ones((len(ALGORITHM_ORDER), len(METRIC_ORDER), 4), dtype=np.float64)
        rgba[:, :, :3] = 0.97
        rgba[:, :, 3] = 1.0
        annotations = [["n/a" for _ in METRIC_ORDER] for _ in ALGORITHM_ORDER]

        for row_index, algorithm in enumerate(ALGORITHM_ORDER):
            for col_index, metric_name in enumerate(METRIC_ORDER):
                record, derived = _resolve_metric_column_record(
                    records,
                    record_map,
                    scenario=scenario,
                    algorithm=algorithm,
                    metric_name=metric_name,
                    split=split,
                )
                if record is None:
                    rgba[row_index, col_index, :3] = (0.95, 0.95, 0.95)
                    continue
                value = _metric_value_for_column(record, metric_name, split="test")
                if value is None:
                    rgba[row_index, col_index, :3] = (0.95, 0.95, 0.95)
                    continue
                relative_percent = 100.0 * value / best_by_metric[metric_name]
                rgba[row_index, col_index] = cmap(norm(relative_percent))
                if derived:
                    annotations[row_index][col_index] = (
                        f"{value:.1e}\n{relative_percent:.0f}% {METRIC_LABELS.get(record.metric_name, record.metric_name)}"
                    )
                else:
                    annotations[row_index][col_index] = f"{value:.1e}\n{relative_percent:.0f}%"

        axis.imshow(rgba, aspect="auto")
        axis.set_title(SCENARIO_LABELS[scenario], fontsize=12, pad=12)
        axis.set_xticks(
            np.arange(len(METRIC_ORDER)),
            [METRIC_DISPLAY_NAMES[metric_name].replace("Recon ", "").replace("Composition ", "Comp ") for metric_name in METRIC_ORDER],
            rotation=25,
            ha="right",
        )
        axis.set_yticks(np.arange(len(ALGORITHM_ORDER)), [ALGORITHM_LABELS[algorithm] for algorithm in ALGORITHM_ORDER])
        if index != 0:
            axis.tick_params(axis="y", labelleft=False)

        for row_index in range(len(ALGORITHM_ORDER)):
            for col_index in range(len(METRIC_ORDER)):
                label = annotations[row_index][col_index]
                record, _ = _resolve_metric_column_record(
                    records,
                    record_map,
                    scenario=scenario,
                    algorithm=ALGORITHM_ORDER[row_index],
                    metric_name=METRIC_ORDER[col_index],
                    split=split,
                )
                if record is None:
                    text_color = "#868e96"
                else:
                    rgba_value = rgba[row_index, col_index, :3]
                    luminance = 0.2126 * rgba_value[0] + 0.7152 * rgba_value[1] + 0.0722 * rgba_value[2]
                    text_color = "#111111" if luminance > 0.6 else "#ffffff"
                axis.text(col_index, row_index, label, ha="center", va="center", fontsize=7.5, color=text_color)

        for separator in np.arange(-0.5, len(METRIC_ORDER), 1.0):
            axis.axvline(separator, color="#dee2e6", linewidth=0.8)
        for separator in np.arange(-0.5, len(ALGORITHM_ORDER), 1.0):
            axis.axhline(separator, color="#f1f3f5", linewidth=0.6)

    fig.subplots_adjust(left=0.10, right=0.91, top=0.88, bottom=0.18, wspace=0.14)
    cax = fig.add_axes([0.93, 0.23, 0.015, 0.58])
    scalar_mappable = cm.ScalarMappable(norm=norm, cmap=cmap)
    colorbar = fig.colorbar(scalar_mappable, cax=cax)
    candidate_ticks = [100.0, 200.0, 500.0]
    max_power = int(math.ceil(math.log10(norm.vmax))) if norm.vmax > 0 else 0
    for power in range(1, max_power + 1):
        candidate_ticks.extend([1.0 * (10**power), 2.0 * (10**power), 5.0 * (10**power)])
    ticks = sorted({tick for tick in candidate_ticks if norm.vmin <= tick <= norm.vmax})
    if ticks:
        colorbar.set_ticks(ticks)
        colorbar.set_ticklabels([f"{tick:.0f}%" for tick in ticks])
    colorbar.set_label("Relative error vs best in metric column (%)")
    fig.suptitle(
        "Regression v2 corresponding metric error with independent metric columns\nCells show the test error of the metric used in that column and its value relative to the best result in that metric column; for reconstructive architectures, Comp MSE is taken from the reconstruction study with the best composition MSE",
        fontsize=14,
        y=0.98,
    )
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    args = parse_args()
    study_roots = args.studies_roots if args.studies_roots else [args.studies_root]
    records = load_best_trials(study_roots)
    completed_trials = load_completed_trials(study_roots)
    topk_stats = compute_topk_trial_stats(completed_trials, split=args.split, top_k=5)
    selected_records = select_best_per_algorithm(records, split=args.split)

    figure_dir = ensure_dir(args.figure_dir)
    table_dir = ensure_dir(args.table_dir)

    summary_csv_path = table_dir / f"{args.output_stem}.csv"
    all_metrics_csv_path = table_dir / f"{args.output_stem}_all_metrics.csv"
    bar_chart_path = figure_dir / f"{args.output_stem}.png"
    heatmap_path = figure_dir / f"{args.output_stem}_heatmap.png"
    reconstruction_path = figure_dir / f"{args.output_stem}_reconstruction.png"
    metric_columns_composition_path = figure_dir / f"{args.output_stem}_metric_columns_composition.png"
    metric_columns_objective_path = figure_dir / f"{args.output_stem}_metric_columns_objective.png"

    write_summary_csv(selected_records, summary_csv_path, topk_stats=topk_stats)
    write_all_metrics_csv(records, all_metrics_csv_path, split=args.split)
    plot_bar_chart(selected_records, bar_chart_path, split=args.split, topk_stats=topk_stats)
    plot_heatmap(selected_records, heatmap_path, split=args.split)
    plot_reconstruction_heatmaps(selected_records, reconstruction_path)
    plot_composition_metric_columns(records, metric_columns_composition_path, split=args.split)
    plot_corresponding_metric_error_columns(records, metric_columns_objective_path, split=args.split)

    print(summary_csv_path)
    print(all_metrics_csv_path)
    print(bar_chart_path)
    print(heatmap_path)
    print(reconstruction_path)
    print(metric_columns_composition_path)
    print(metric_columns_objective_path)


if __name__ == "__main__":
    main()
