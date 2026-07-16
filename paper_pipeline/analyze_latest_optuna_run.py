from __future__ import annotations

import csv
import json
import math
import re
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from textwrap import dedent
from typing import Any

import matplotlib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.data.scenarios import REGRESSION_AND_RECONSTRUCTION_ALGORITHMS, REGRESSION_ONLY_ALGORITHMS
from regression.visualization.studies import (
    ALGORITHM_LABELS,
    SCENARIO_LABELS,
    SCENARIO_ORDER,
    compute_topk_trial_stats,
    load_best_trials,
    load_completed_trials,
    plot_bar_chart,
    plot_composition_metric_columns,
    plot_corresponding_metric_error_columns,
    plot_heatmap,
    plot_reconstruction_heatmaps,
    select_best_per_algorithm,
    write_all_metrics_csv,
    write_summary_csv,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt


DATA_GENERATION_STUDIES_DIR = PROJECT_ROOT / "data_generation" / "studies"
CLASSIFICATION_RUNS_DIR = PROJECT_ROOT / "classification" / "runs"
REGRESSION_ROOT_DIR = PROJECT_ROOT / "data" / "checkpoints" / "regression_v2"
EXPORTS_DIR = PROJECT_ROOT / "data" / "processed" / "exports"
SPLIT_MANIFESTS_DIR = PROJECT_ROOT / "data" / "processed" / "split_manifests"

REPORT_STEM = "latest_optuna_run_20260407"
REPORT_ROOT = PROJECT_ROOT / "data" / "reports"
FIGURE_DIR = REPORT_ROOT / "figures" / REPORT_STEM
TABLE_DIR = REPORT_ROOT / "tables" / REPORT_STEM
DIAGRAM_DIR = REPORT_ROOT / "diagrams" / REPORT_STEM
SUMMARY_DIR = REPORT_ROOT / "summaries"
SUMMARY_PATH = SUMMARY_DIR / f"{REPORT_STEM}.md"
SUMMARY_JSON_PATH = SUMMARY_DIR / f"{REPORT_STEM}.json"


@dataclass(frozen=True)
class DeltaFamilyRecord:
    model_type: str
    best_trial_number: int
    n_trials: int
    study_validation_corrected_mse: float
    study_test_corrected_mse: float
    study_validation_corrected_linf: float
    study_test_corrected_linf: float
    study_validation_mse_improvement: float
    study_test_mse_improvement: float
    best_params: dict[str, Any]


@dataclass(frozen=True)
class ClassificationRunRecord:
    run_dir: Path
    simulated_dills: tuple[Path, ...]
    test_accuracy: float
    validation_accuracy: float
    test_f1: float
    test_precision: float
    test_recall: float
    confusion_matrix: tuple[tuple[int, int], tuple[int, int]] | None
    modified_time: float


@dataclass(frozen=True)
class DeltaClassificationRow:
    model_type: str
    best_trial_number: int
    study_validation_corrected_mse: float
    study_test_corrected_mse: float
    study_test_mse_improvement: float
    classification_run_dir: Path | None
    classification_test_accuracy: float | None
    classification_validation_accuracy: float | None
    classification_test_f1: float | None
    classification_test_precision: float | None
    classification_test_recall: float | None
    classification_confusion_matrix: tuple[tuple[int, int], tuple[int, int]] | None


@dataclass(frozen=True)
class RegressionWinnerRow:
    scenario: str
    scenario_label: str
    algorithm: str
    algorithm_label: str
    family: str
    selected_metric_name: str
    test_composition_mse: float
    validation_composition_mse: float
    objective: float
    test_recon_global_mse: float | None
    test_recon_peak_weighted_mse: float | None
    test_recon_background_mse: float | None
    test_recon_huber: float | None
    best_trial_json: Path


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def latest_directory(root: Path, *, prefix: str | None = None) -> Path:
    candidates = [path for path in root.iterdir() if path.is_dir() and (prefix is None or path.name.startswith(prefix))]
    if not candidates:
        raise FileNotFoundError(f"No matching directories found under {root}.")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def write_csv(path: Path, rows: list[dict[str, Any]], *, fieldnames: list[str]) -> None:
    ensure_dir(path.parent)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def load_delta_family_rows(study_dir: Path) -> list[DeltaFamilyRecord]:
    payload = load_json(study_dir / "model_family_summary.json")
    rows: list[DeltaFamilyRecord] = []
    for family in payload["families"]:
        attrs = family["best_user_attrs"]
        rows.append(
            DeltaFamilyRecord(
                model_type=str(family["model_type"]),
                best_trial_number=int(family["best_trial_number"]),
                n_trials=int(family["n_trials"]),
                study_validation_corrected_mse=float(attrs["validation_corrected_mse"]),
                study_test_corrected_mse=float(attrs["test_corrected_mse"]),
                study_validation_corrected_linf=float(attrs["validation_corrected_linf"]),
                study_test_corrected_linf=float(attrs["test_corrected_linf"]),
                study_validation_mse_improvement=float(attrs["validation_mse_improvement"]),
                study_test_mse_improvement=float(attrs["test_mse_improvement"]),
                best_params=dict(family["best_params"]),
            )
        )
    return sorted(rows, key=lambda row: (row.study_validation_corrected_mse, row.model_type))


def expected_improved_dill_paths(study_name: str, trial_number: int) -> tuple[Path, ...]:
    trial_token = f"trial_{trial_number:04d}"
    return (
        PROJECT_ROOT / "data_generation" / "outputs" / f"{study_name}_{trial_token}_retrain" / "improved_data_sim_root.dill",
        PROJECT_ROOT / "data_generation" / "outputs" / trial_token / "improved_data_sim_root.dill",
    )


def scan_classification_runs() -> list[ClassificationRunRecord]:
    rows: list[ClassificationRunRecord] = []
    for run_dir in sorted(CLASSIFICATION_RUNS_DIR.iterdir()):
        if not run_dir.is_dir():
            continue
        metrics_path = run_dir / "metrics.json"
        config_path = run_dir / "config.json"
        if not metrics_path.exists() or not config_path.exists():
            continue
        metrics = load_json(metrics_path)
        config = load_json(config_path)
        simulated_dills = tuple((PROJECT_ROOT / str(path)).resolve() for path in config.get("simulated_dill", []))
        confusion_matrix = metrics.get("test", {}).get("metrics", {}).get("confusion_matrix")
        confusion_tuple = None
        if (
            isinstance(confusion_matrix, list)
            and len(confusion_matrix) == 2
            and all(isinstance(row, list) and len(row) == 2 for row in confusion_matrix)
        ):
            confusion_tuple = (
                (int(confusion_matrix[0][0]), int(confusion_matrix[0][1])),
                (int(confusion_matrix[1][0]), int(confusion_matrix[1][1])),
            )
        rows.append(
            ClassificationRunRecord(
                run_dir=run_dir,
                simulated_dills=simulated_dills,
                test_accuracy=float(metrics["test"]["metrics"]["accuracy"]),
                validation_accuracy=float(metrics["validation"]["metrics"]["accuracy"]),
                test_f1=float(metrics["test"]["metrics"]["f1"]),
                test_precision=float(metrics["test"]["metrics"]["precision"]),
                test_recall=float(metrics["test"]["metrics"]["recall"]),
                confusion_matrix=confusion_tuple,
                modified_time=run_dir.stat().st_mtime,
            )
        )
    return rows


def match_classification_runs(
    study_name: str,
    delta_rows: list[DeltaFamilyRecord],
    classification_runs: list[ClassificationRunRecord],
) -> list[DeltaClassificationRow]:
    rows: list[DeltaClassificationRow] = []
    for delta_row in delta_rows:
        expected_paths = {path.resolve() for path in expected_improved_dill_paths(study_name, delta_row.best_trial_number)}
        matching_runs = [
            record
            for record in classification_runs
            if any(sim_path in expected_paths for sim_path in record.simulated_dills)
        ]
        selected_run = max(matching_runs, key=lambda record: record.modified_time) if matching_runs else None
        rows.append(
            DeltaClassificationRow(
                model_type=delta_row.model_type,
                best_trial_number=delta_row.best_trial_number,
                study_validation_corrected_mse=delta_row.study_validation_corrected_mse,
                study_test_corrected_mse=delta_row.study_test_corrected_mse,
                study_test_mse_improvement=delta_row.study_test_mse_improvement,
                classification_run_dir=None if selected_run is None else selected_run.run_dir,
                classification_test_accuracy=None if selected_run is None else selected_run.test_accuracy,
                classification_validation_accuracy=None if selected_run is None else selected_run.validation_accuracy,
                classification_test_f1=None if selected_run is None else selected_run.test_f1,
                classification_test_precision=None if selected_run is None else selected_run.test_precision,
                classification_test_recall=None if selected_run is None else selected_run.test_recall,
                classification_confusion_matrix=None if selected_run is None else selected_run.confusion_matrix,
            )
        )
    return rows


def plot_delta_family_mse(rows: list[DeltaClassificationRow], path: Path) -> None:
    ensure_dir(path.parent)
    labels = [row.model_type for row in rows]
    y = np.arange(len(rows), dtype=np.float64)
    val_values = np.asarray([row.study_validation_corrected_mse for row in rows], dtype=np.float64)
    test_values = np.asarray([row.study_test_corrected_mse for row in rows], dtype=np.float64)

    fig, axis = plt.subplots(figsize=(10, max(5.5, len(rows) * 0.55)))
    axis.scatter(val_values, y, color="#1f77b4", s=70, label="Validation corrected MSE")
    axis.scatter(test_values, y, color="#d9480f", s=70, marker="s", label="Test corrected MSE")
    for idx, row in enumerate(rows):
        axis.plot([val_values[idx], test_values[idx]], [y[idx], y[idx]], color="#adb5bd", linewidth=1.2, zorder=0)
        axis.text(
            max(val_values[idx], test_values[idx]) * 1.02,
            y[idx],
            f"trial {row.best_trial_number:04d}",
            va="center",
            fontsize=8,
            color="#495057",
        )
    axis.set_xscale("log")
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.grid(axis="x", which="both", linestyle=":", alpha=0.35)
    axis.set_xlabel("Corrected MSE")
    axis.set_title("Delta-model family ranking\nBest Optuna trial per family from the latest data-generation study")
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_delta_vs_classification(rows: list[DeltaClassificationRow], path: Path) -> None:
    ensure_dir(path.parent)
    filtered = [row for row in rows if row.classification_test_accuracy is not None]
    fig, axis = plt.subplots(figsize=(10, 7))
    for row in filtered:
        x_value = row.study_validation_corrected_mse
        y_value = 100.0 * float(row.classification_test_accuracy)
        axis.scatter(x_value, y_value, s=90, color="#0c8599")
        axis.text(x_value, y_value + 0.08, row.model_type, fontsize=8, ha="center")
    axis.axhline(50.0, color="#868e96", linestyle="--", linewidth=1.2, label="Chance level (indistinguishable)")
    axis.axhline(100.0, color="#ced4da", linestyle=":", linewidth=1.0)
    axis.set_xscale("log")
    axis.set_xlabel("Validation corrected MSE (lower is better)")
    axis.set_ylabel("Classification test accuracy (%)\nLower is better for domain alignment")
    axis.set_title("Correction quality vs downstream separability")
    axis.grid(which="both", linestyle=":", alpha=0.3)
    axis.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_classification_accuracy(rows: list[DeltaClassificationRow], path: Path) -> None:
    ensure_dir(path.parent)
    filtered = [row for row in rows if row.classification_test_accuracy is not None]
    filtered.sort(key=lambda row: (float(row.classification_test_accuracy), row.study_validation_corrected_mse))
    labels = [row.model_type for row in filtered]
    values = np.asarray([100.0 * float(row.classification_test_accuracy) for row in filtered], dtype=np.float64)
    colors = ["#d9480f" if value < 100.0 else "#1f77b4" for value in values]
    fig, axis = plt.subplots(figsize=(10, max(5.5, len(filtered) * 0.55)))
    y = np.arange(len(filtered), dtype=np.float64)
    bars = axis.barh(y, values, color=colors, edgecolor="#212529", linewidth=0.8)
    axis.set_yticks(y, labels)
    axis.invert_yaxis()
    axis.set_xlim(95.0, 100.5)
    axis.axvline(50.0, color="#868e96", linestyle="--", linewidth=1.0)
    axis.grid(axis="x", linestyle=":", alpha=0.35)
    axis.set_xlabel("Classification test accuracy (%)")
    axis.set_title("Real vs improved-simulated classification\nLower is better; 50% would indicate domain indistinguishability")
    for bar, row, value in zip(bars, filtered, values):
        axis.text(
            min(100.2, value + 0.05),
            bar.get_y() + bar.get_height() / 2.0,
            f"trial {row.best_trial_number:04d} | val MSE {row.study_validation_corrected_mse:.3f}",
            va="center",
            fontsize=8,
        )
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def create_confusion_matrix_plot(row: DeltaClassificationRow, path: Path) -> None:
    if row.classification_confusion_matrix is None:
        return
    ensure_dir(path.parent)
    matrix = np.asarray(row.classification_confusion_matrix, dtype=np.float64)
    fig, axis = plt.subplots(figsize=(4.8, 4.3))
    image = axis.imshow(matrix, cmap="Blues")
    axis.set_xticks([0, 1], ["Pred Real", "Pred Improved"])
    axis.set_yticks([0, 1], ["True Real", "True Improved"])
    axis.set_title(f"Confusion Matrix\n{row.model_type} (trial {row.best_trial_number:04d})")
    for i in range(2):
        for j in range(2):
            axis.text(j, i, f"{int(matrix[i, j])}", ha="center", va="center", color="#111111", fontsize=12)
    fig.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def load_dataset_manifest(dataset_name: str) -> dict[str, Any]:
    return load_json(EXPORTS_DIR / dataset_name / "manifest.json")


def split_counts(manifest_name: str) -> dict[str, int]:
    payload = load_json(SPLIT_MANIFESTS_DIR / manifest_name)
    return {split_name: len(split_rows) for split_name, split_rows in payload["splits"].items()}


def render_dot(diagram_name: str, dot_source: str) -> tuple[Path, Path]:
    ensure_dir(DIAGRAM_DIR)
    dot_path = DIAGRAM_DIR / f"{diagram_name}.dot"
    svg_path = DIAGRAM_DIR / f"{diagram_name}.svg"
    dot_path.write_text(dot_source, encoding="utf-8")
    subprocess.run(["dot", "-Tsvg", str(dot_path), "-o", str(svg_path)], check=True, cwd=PROJECT_ROOT)
    return dot_path, svg_path


def render_architecture_diagrams() -> dict[str, tuple[Path, Path]]:
    diagrams: dict[str, str] = {
        "pipeline_overview": dedent(
            """
            digraph G {
              rankdir=LR;
              graph [fontname="Helvetica", fontsize=18, labelloc="t", label="End-to-End Experimental Pipeline"];
              node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="#495057"];
              edge [color="#495057", penwidth=1.4];

              real [label="Real spectra\\n`data/dills/spectra_list.dill`", fillcolor="#f8f9fa"];
              sim [label="Simulated spectra\\npaired + v2 exports", fillcolor="#f8f9fa"];
              pair [label="Paired real/sim set\\n312 pairs\\n100..12800 channels", fillcolor="#e7f5ff"];
              delta [label="Delta-model Optuna study\\n11 families x 2 trials", fillcolor="#fff3bf"];
              improved [label="Improved simulated dill outputs\\nroot + v2", fillcolor="#e6fcf5"];
              clf [label="Real vs improved classification\\nGADF / GASF / MTF -> ResNet18", fillcolor="#f3f0ff"];
              exports [label="Regression export bundles\\nreal_main / simulated_v2 / improved_simulated_*", fillcolor="#e7f5ff"];
              reg [label="Regression Optuna sweep\\n4 scenarios x 17 architectures", fillcolor="#fff3bf"];

              real -> pair;
              sim -> pair;
              pair -> delta;
              delta -> improved;
              improved -> clf;
              real -> clf;
              real -> exports;
              sim -> exports;
              improved -> exports;
              exports -> reg;
            }
            """
        ).strip()
        + "\n",
        "gated_residual_autoencoder": dedent(
            """
            digraph G {
              rankdir=LR;
              graph [fontname="Helvetica", fontsize=18, labelloc="t", label="Gated Residual Autoencoder"];
              node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="#495057"];
              edge [color="#495057", penwidth=1.4];

              input [label="Simulated spectrum x_sim\\nlog1p-normalized counts", fillcolor="#f8f9fa"];
              enc [label="Signal encoder\\nLinear -> ReLU -> Linear -> ReLU", fillcolor="#e7f5ff"];
              lat [label="Latent head\\nLinear -> z", fillcolor="#fff3bf"];
              dec [label="Decoder\\nMLP(z) -> raw delta", fillcolor="#e6fcf5"];
              gate [label="Alpha head\\nMLP(z) -> sigmoid(alpha)", fillcolor="#f3f0ff"];
              mult [label="Elementwise gate\\ndelta = alpha * raw delta", fillcolor="#fff3bf"];
              out [label="Corrected spectrum\\nx_hat = x_sim + delta", fillcolor="#e6fcf5"];

              input -> enc -> lat;
              lat -> dec;
              lat -> gate;
              dec -> mult;
              gate -> mult;
              input -> out;
              mult -> out;
            }
            """
        ).strip()
        + "\n",
        "classification_gadf_resnet": dedent(
            """
            digraph G {
              rankdir=LR;
              graph [fontname="Helvetica", fontsize=18, labelloc="t", label="Classification Domain-Gap Probe"];
              node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=12, color="#495057"];
              edge [color="#495057", penwidth=1.4];

              signal [label="Spectrum\\n50..12500 channels\\nlog-normalized", fillcolor="#f8f9fa"];
              img [label="3-channel image stack\\nGADF | GASF | MTF", fillcolor="#e7f5ff"];
              net [label="Backbone\\nauto ResNet18 / ResNet18-like", fillcolor="#fff3bf"];
              head [label="Binary classifier head", fillcolor="#f3f0ff"];
              pred [label="Prediction\\nreal vs improved simulated", fillcolor="#e6fcf5"];

              signal -> img -> net -> head -> pred;
            }
            """
        ).strip()
        + "\n",
        "dual_head_constrained_additive": dedent(
            """
            digraph G {
              rankdir=LR;
              graph [fontname="Helvetica", fontsize=18, labelloc="t", label="Dual-Head Constrained Additive Regressor"];
              node [shape=box, style="rounded,filled", fontname="Helvetica", fontsize=11, color="#495057"];
              edge [color="#495057", penwidth=1.3];

              input [label="Input spectrum x", fillcolor="#f8f9fa"];
              cnn [label="CNN encoder\\nbackground / free branch", fillcolor="#e7f5ff"];
              zf [label="z_free", fillcolor="#fff3bf"];
              free_dec [label="Free decoder MLP", fillcolor="#e6fcf5"];
              free_rec [label="free reconstruction", fillcolor="#e6fcf5"];

              tr [label="Transformer encoder\\ncomposition branch", fillcolor="#e7f5ff"];
              logits [label="z_comp logits", fillcolor="#fff3bf"];
              zc [label="softmax(z_comp logits)\\nnonnegative, sums to 1", fillcolor="#fff3bf"];
              comp_dec [label="Composition decoder\\nLinear, no bias", fillcolor="#e6fcf5"];
              comp_rec [label="composition reconstruction", fillcolor="#e6fcf5"];
              direct [label="Direct composition head", fillcolor="#f3f0ff"];
              latent [label="Latent composition head", fillcolor="#f3f0ff"];

              recon [label="x_hat = free + composition", fillcolor="#e6fcf5"];
              comp [label="y_hat = direct + latent", fillcolor="#f3f0ff"];
              loss [label="Loss = comp + w_rec recon + w_ind independence", fillcolor="#fff5f5"];

              input -> cnn -> zf -> free_dec -> free_rec -> recon;
              input -> tr -> logits -> zc -> comp_dec -> comp_rec -> recon;
              tr -> direct -> comp;
              zc -> latent -> comp;
              zf -> loss;
              zc -> loss;
              recon -> loss;
              comp -> loss;
            }
            """
        ).strip()
        + "\n",
    }
    rendered: dict[str, tuple[Path, Path]] = {}
    for name, dot_source in diagrams.items():
        rendered[name] = render_dot(name, dot_source)
    return rendered


def generate_regression_outputs(regression_root: Path) -> dict[str, Any]:
    ensure_dir(FIGURE_DIR)
    ensure_dir(TABLE_DIR)
    output_stem = f"{REPORT_STEM}_regression"
    records = load_best_trials([regression_root])
    completed_trials = load_completed_trials([regression_root])
    topk_stats = compute_topk_trial_stats(completed_trials, split="test", top_k=5)
    selected_records = select_best_per_algorithm(records, split="test")

    summary_csv = TABLE_DIR / f"{output_stem}.csv"
    all_metrics_csv = TABLE_DIR / f"{output_stem}_all_metrics.csv"
    bar_path = FIGURE_DIR / f"{output_stem}.png"
    heatmap_path = FIGURE_DIR / f"{output_stem}_heatmap.png"
    metric_columns_comp_path = FIGURE_DIR / f"{output_stem}_metric_columns_composition.png"
    metric_columns_obj_path = FIGURE_DIR / f"{output_stem}_metric_columns_objective.png"
    reconstruction_path = FIGURE_DIR / f"{output_stem}_reconstruction.png"

    write_summary_csv(selected_records, summary_csv, topk_stats=topk_stats)
    write_all_metrics_csv(records, all_metrics_csv, split="test")
    plot_bar_chart(selected_records, bar_path, split="test", topk_stats=topk_stats)
    plot_heatmap(selected_records, heatmap_path, split="test")
    plot_composition_metric_columns(records, metric_columns_comp_path, split="test")
    plot_corresponding_metric_error_columns(records, metric_columns_obj_path, split="test")
    plot_reconstruction_heatmaps(selected_records, reconstruction_path)

    reconstruction_figure_dir = FIGURE_DIR / "reconstruction_plots"
    subprocess.run(
        [
            sys.executable,
            "-m",
            "regression.visualization.reconstruction_plots",
            "--studies-roots",
            str(regression_root),
            "--figure-dir",
            str(reconstruction_figure_dir),
            "--table-dir",
            str(TABLE_DIR),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )

    winners: list[RegressionWinnerRow] = []
    for scenario in SCENARIO_ORDER:
        scenario_records = [record for record in selected_records if record.scenario == scenario]
        best_record = min(scenario_records, key=lambda record: record.test_composition_mse)
        family = "regression_plus_reconstruction" if best_record.algorithm in REGRESSION_AND_RECONSTRUCTION_ALGORITHMS else "regression_only"
        winners.append(
            RegressionWinnerRow(
                scenario=best_record.scenario,
                scenario_label=SCENARIO_LABELS[best_record.scenario],
                algorithm=best_record.algorithm,
                algorithm_label=ALGORITHM_LABELS[best_record.algorithm],
                family=family,
                selected_metric_name=best_record.metric_name,
                test_composition_mse=best_record.test_composition_mse,
                validation_composition_mse=best_record.val_composition_mse,
                objective=best_record.objective,
                test_recon_global_mse=best_record.test_metrics.get("recon_global_mse"),
                test_recon_peak_weighted_mse=best_record.test_metrics.get("recon_peak_weighted_mse"),
                test_recon_background_mse=best_record.test_metrics.get("recon_background_mse"),
                test_recon_huber=best_record.test_metrics.get("recon_huber"),
                best_trial_json=best_record.path,
            )
        )

    write_csv(
        TABLE_DIR / f"{output_stem}_scenario_winners.csv",
        [
            {
                "scenario": row.scenario,
                "scenario_label": row.scenario_label,
                "algorithm": row.algorithm,
                "algorithm_label": row.algorithm_label,
                "family": row.family,
                "selected_metric_name": row.selected_metric_name,
                "validation_composition_mse": row.validation_composition_mse,
                "test_composition_mse": row.test_composition_mse,
                "objective": row.objective,
                "test_recon_global_mse": row.test_recon_global_mse,
                "test_recon_peak_weighted_mse": row.test_recon_peak_weighted_mse,
                "test_recon_background_mse": row.test_recon_background_mse,
                "test_recon_huber": row.test_recon_huber,
                "best_trial_json": str(row.best_trial_json),
            }
            for row in winners
        ],
        fieldnames=[
            "scenario",
            "scenario_label",
            "algorithm",
            "algorithm_label",
            "family",
            "selected_metric_name",
            "validation_composition_mse",
            "test_composition_mse",
            "objective",
            "test_recon_global_mse",
            "test_recon_peak_weighted_mse",
            "test_recon_background_mse",
            "test_recon_huber",
            "best_trial_json",
        ],
    )

    return {
        "records": records,
        "selected_records": selected_records,
        "winners": winners,
        "summary_csv": summary_csv,
        "all_metrics_csv": all_metrics_csv,
        "bar_path": bar_path,
        "heatmap_path": heatmap_path,
        "metric_columns_comp_path": metric_columns_comp_path,
        "metric_columns_obj_path": metric_columns_obj_path,
        "reconstruction_path": reconstruction_path,
        "reconstruction_figure_dir": reconstruction_figure_dir,
    }


def relative_to_project(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def write_report(
    *,
    study_dir: Path,
    regression_root: Path,
    delta_rows: list[DeltaFamilyRecord],
    merged_rows: list[DeltaClassificationRow],
    regression_payload: dict[str, Any],
    diagrams: dict[str, tuple[Path, Path]],
) -> None:
    best_delta = delta_rows[0]
    classification_rows = [row for row in merged_rows if row.classification_test_accuracy is not None]
    hardest_to_classify = min(classification_rows, key=lambda row: float(row.classification_test_accuracy))
    regression_winners: list[RegressionWinnerRow] = regression_payload["winners"]

    real_manifest = load_dataset_manifest("real_main")
    simulated_manifest = load_dataset_manifest("simulated_v2")
    improved_manifest = load_dataset_manifest("improved_simulated_residual_vae_v2")
    pipeline_improved_manifest = load_dataset_manifest("improved_simulated_v2")

    delta_split_counts = load_json(
        PROJECT_ROOT
        / "data_generation"
        / "runs"
        / f"{study_dir.name}_trial_{best_delta.best_trial_number:04d}_retrain"
        / "metrics.json"
    )["split_summary"]
    regression_real_split_counts = split_counts("regression__real_only__seed42.json")

    delta_table_rows = [
        "| Model family | Best trial | Val corrected MSE | Test corrected MSE | Test MSE improvement | Classification test acc |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in merged_rows:
        accuracy = "n/a" if row.classification_test_accuracy is None else f"{100.0 * row.classification_test_accuracy:.2f}%"
        delta_table_rows.append(
            f"| `{row.model_type}` | {row.best_trial_number:04d} | {row.study_validation_corrected_mse:.6f} | "
            f"{row.study_test_corrected_mse:.6f} | {row.study_test_mse_improvement:.3f} | {accuracy} |"
        )

    regression_table_rows = [
        "| Scenario | Winner | Family | Selected metric | Test composition MSE |",
        "| --- | --- | --- | --- | ---: |",
    ]
    for row in regression_winners:
        regression_table_rows.append(
            f"| {row.scenario_label} | `{row.algorithm}` | `{row.family}` | `{row.selected_metric_name}` | {row.test_composition_mse:.6e} |"
        )

    best_delta_retrain_metrics_path = (
        PROJECT_ROOT
        / "data_generation"
        / "runs"
        / f"{study_dir.name}_trial_{best_delta.best_trial_number:04d}_retrain"
        / "metrics.json"
    )
    best_delta_retrain_metrics = load_json(best_delta_retrain_metrics_path)
    selected_regression_origin = improved_manifest["origin"]

    report = (
        dedent(
        f"""
        # Latest Optuna Run Analysis

        ## Executive Summary

        The latest data-generation Optuna study is `{study_dir.name}`. It evaluates 11 correction families with 22 total trials and identifies `gated_residual_autoencoder` (trial `{best_delta.best_trial_number:04d}`) as the best study configuration by validation corrected MSE. That model reaches `validation_corrected_mse={best_delta.study_validation_corrected_mse:.6f}` and `test_corrected_mse={best_delta.study_test_corrected_mse:.6f}`, with a test MSE improvement of `{best_delta.study_test_mse_improvement:.3f}` over the uncorrected spectra.

        The downstream classification probe remains saturated for every corrected dataset variant. The lowest current classification test accuracy is `{100.0 * float(hardest_to_classify.classification_test_accuracy):.2f}%` for `{hardest_to_classify.model_type}` (trial `{hardest_to_classify.best_trial_number:04d}`), which means even the hardest variant is still almost perfectly distinguishable from real spectra. In practice, the latest correction study improves reconstruction strongly but does not close the sim-to-real domain gap enough to fool the classifier.

        The latest regression sweep is `{regression_root.name}`. It is comprehensive across 4 scenarios and 17 regression architectures, but it is not end-to-end aligned with the best April 7 delta model. Its improved-simulated dataset comes from `{selected_regression_origin}`, which is trial `0004` (`residual_vae`), not the study-best trial `{best_delta.best_trial_number:04d}`. That provenance mismatch needs to be stated explicitly in any paper.

        ## Provenance

        - Latest delta study: `{relative_to_project(study_dir)}`
        - Latest regression sweep: `{relative_to_project(regression_root)}`
        - Real regression export: `{real_manifest["origin"]}`
        - Simulated regression export: `{simulated_manifest["origin"]}`
        - Regression improved-simulated export: `{improved_manifest["origin"]}`
        - Older pipeline improved-simulated export: `{pipeline_improved_manifest["origin"]}`
        - This report: `{relative_to_project(SUMMARY_PATH)}`

        ## Data Overview

        - Delta training pairs: `{best_delta_retrain_metrics["n_pairs"]}` paired real/simulated spectra from `data/dills/real_sim_pairs.dill`
        - Delta channel window: `{best_delta_retrain_metrics["channel_start"]}..{best_delta_retrain_metrics["channel_stop"]}` (`{best_delta_retrain_metrics["channel_count"]}` channels)
        - Delta split counts: train `{delta_split_counts["train"]}`, validation `{delta_split_counts["val"]}`, test `{delta_split_counts["test"]}`
        - Spectrum axis summary: energy axis from `70.0` to `8960.0`, median step `~0.7`
        - Classification class counts in the latest reruns: `300` real vs `300` improved simulated
        - Regression export sizes: `real_main={real_manifest["num_samples"]}`, `simulated_v2={simulated_manifest["num_samples"]}`, `improved_simulated_residual_vae_v2={improved_manifest["num_samples"]}`
        - Regression real split counts: train `{regression_real_split_counts["train"]}`, validation `{regression_real_split_counts["validation"]}`, test `{regression_real_split_counts["test"]}`

        ## Data Generation Results

        The latest study is configured as a small balanced family sweep: each model family receives two Optuna trials. The objective is validation corrected MSE in the `log1p(normalized_counts)` delta space with channel window `100..12800`. The best study trial is still backed by a full retrain artifact under `{relative_to_project(best_delta_retrain_metrics_path.parent)}`.

        {chr(10).join(delta_table_rows)}

        Main takeaways:

        - `gated_residual_autoencoder` is the best correction model by study objective.
        - `gbm_pca_delta` is statistically close on correction MSE and slightly better on test corrected MSE than the study winner, but it loses on validation objective.
        - `residual_vae` and `split_background_peak` are the easiest corrected variants to classify as “still simulated” less often, but both remain far from domain-indistinguishable.
        - Classical pipelines (`pls_delta`, `svr_pca_delta`, `krr_pca_delta`, `gbm_pca_delta`) remain competitive on correction MSE and should not be treated as weak baselines.

        Recommended figures:

        - Study objective history: `{relative_to_project(study_dir / "figures" / "objective_history.png")}`
        - Family MSE ranking: `{relative_to_project(FIGURE_DIR / "delta_family_mse.png")}`
        - Correction vs classification tradeoff: `{relative_to_project(FIGURE_DIR / "delta_vs_classification_tradeoff.png")}`
        - Best-model training history: `{relative_to_project(best_delta_retrain_metrics_path.parent / "figures" / "training_history.png")}`
        - Best-model test overlays: `{relative_to_project(best_delta_retrain_metrics_path.parent / "figures" / "test_example_overlays.png")}`
        - Best-model improvement scatter: `{relative_to_project(best_delta_retrain_metrics_path.parent / "figures" / "test_improvement_scatter.png")}`
        - Gated residual autoencoder diagram: `{relative_to_project(diagrams["gated_residual_autoencoder"][1])}`

        ## Classification Results

        The classifier converts each spectrum into a 3-channel image stack (`GADF`, `GASF`, `MTF`) over channels `50..12500`, then trains an `auto` backbone that resolves to ResNet18 when available. Accuracy is interpreted inversely here: lower accuracy means the improved spectra are harder to distinguish from real spectra.

        Main takeaways:

        - No corrected dataset variant approaches chance-level classification.
        - The lowest current test accuracy is `{100.0 * float(hardest_to_classify.classification_test_accuracy):.2f}%` for `{hardest_to_classify.model_type}`.
        - The study-best correction model (`{best_delta.model_type}`) still yields `{100.0 * float(next(row.classification_test_accuracy for row in classification_rows if row.model_type == best_delta.model_type)):.2f}%` classification test accuracy.
        - This stage behaves as a domain-gap diagnostic, not as a close-to-real validation.

        Recommended figures:

        - Classification accuracy ranking: `{relative_to_project(FIGURE_DIR / "classification_accuracy_by_family.png")}`
        - Lowest-accuracy confusion matrix: `{relative_to_project(FIGURE_DIR / "classification_lowest_accuracy_confusion_matrix.png")}`
        - Classification architecture diagram: `{relative_to_project(diagrams["classification_gadf_resnet"][1])}`

        ## Regression Results

        The latest regression sweep benchmarks 17 architectures across four scenarios:

        - `real_only`
        - `simulated_pretrain_real_finetune`
        - `improved_simulated_pretrain_real_finetune`
        - `improved_simulated_mixed_real_train`

        The improved-simulated scenarios currently use `improved_simulated_residual_vae_v2`, which is derived from the April 7 residual VAE retrain. That means the regression sweep evaluates a reasonable improved dataset, but not the data-generation study winner.

        {chr(10).join(regression_table_rows)}

        Main takeaways:

        - The regression benchmark is broad and paper-ready at the architecture-comparison level.
        - The benchmark should be described as “latest full downstream sweep on the residual-VAE improved dataset,” not as an end-to-end sweep on the latest best delta model.
        - The dual-head reconstructive models are fully benchmarked in this sweep and have a dedicated architecture diagram below.

        Recommended figures:

        - Scenario bar comparison: `{relative_to_project(regression_payload["bar_path"])}`
        - Scenario heatmap: `{relative_to_project(regression_payload["heatmap_path"])}`
        - Reconstruction metric heatmaps: `{relative_to_project(regression_payload["reconstruction_path"])}`
        - Composition metric columns: `{relative_to_project(regression_payload["metric_columns_comp_path"])}`
        - Objective-relative metric columns: `{relative_to_project(regression_payload["metric_columns_obj_path"])}`
        - Reconstruction representative figures: `{relative_to_project(regression_payload["reconstruction_figure_dir"])}/`
        - Dual-head constrained additive diagram: `{relative_to_project(diagrams["dual_head_constrained_additive"][1])}`

        ## Paper-Writing Guidance

        Suggested framing that is supported by the artifacts:

        - The project is a staged sim-to-real pipeline: delta-based correction, domain-gap probing by classification, and downstream composition regression.
        - The latest correction study shows that several small-data families achieve near-identical corrected MSE, with a slight edge for the gated residual autoencoder.
        - Classification remains nearly perfect across all corrected variants, so the domain gap is reduced but not removed.
        - The latest regression sweep is methodologically strong but currently tied to the residual-VAE improved dataset, not the April 7 study winner.

        Suggested limitations section:

        - Some correction trials have multiple matching classification runs (for example, study-checkpoint vs retrained-checkpoint variants); this report resolves them by matching improved-dill paths and taking the most recent run directory.
        - The regression scenarios are still hard-wired to `improved_simulated_residual_vae_v2`.
        - The current benchmark therefore mixes stage-specific “latest” artifacts rather than one fully synchronized end-to-end rerun.

        ## Generated Assets

        - Dataset / provenance summary JSON: `{relative_to_project(SUMMARY_JSON_PATH)}`
        - Delta + classification CSV: `{relative_to_project(TABLE_DIR / "delta_classification_summary.csv")}`
        - Regression summary CSV: `{relative_to_project(regression_payload["summary_csv"])}`
        - Regression all-metrics CSV: `{relative_to_project(regression_payload["all_metrics_csv"])}`
        - Regression scenario winners CSV: `{relative_to_project(TABLE_DIR / f"{REPORT_STEM}_regression_scenario_winners.csv")}`
        - Pipeline overview diagram: `{relative_to_project(diagrams["pipeline_overview"][1])}`
        """
        )
        .replace("\n        ", "\n")
        .strip()
        + "\n"
    )

    ensure_dir(SUMMARY_PATH.parent)
    SUMMARY_PATH.write_text(report, encoding="utf-8")


def main() -> None:
    ensure_dir(FIGURE_DIR)
    ensure_dir(TABLE_DIR)
    ensure_dir(DIAGRAM_DIR)
    ensure_dir(SUMMARY_DIR)

    latest_delta_study = latest_directory(DATA_GENERATION_STUDIES_DIR)
    latest_regression_root = latest_directory(REGRESSION_ROOT_DIR, prefix="regression_v2")

    delta_rows = load_delta_family_rows(latest_delta_study)
    classification_runs = scan_classification_runs()
    merged_rows = match_classification_runs(latest_delta_study.name, delta_rows, classification_runs)

    delta_classification_csv = TABLE_DIR / "delta_classification_summary.csv"
    write_csv(
        delta_classification_csv,
        [
            {
                "model_type": row.model_type,
                "best_trial_number": row.best_trial_number,
                "study_validation_corrected_mse": row.study_validation_corrected_mse,
                "study_test_corrected_mse": row.study_test_corrected_mse,
                "study_test_mse_improvement": row.study_test_mse_improvement,
                "classification_run_dir": None if row.classification_run_dir is None else str(row.classification_run_dir),
                "classification_validation_accuracy": row.classification_validation_accuracy,
                "classification_test_accuracy": row.classification_test_accuracy,
                "classification_test_f1": row.classification_test_f1,
                "classification_test_precision": row.classification_test_precision,
                "classification_test_recall": row.classification_test_recall,
            }
            for row in merged_rows
        ],
        fieldnames=[
            "model_type",
            "best_trial_number",
            "study_validation_corrected_mse",
            "study_test_corrected_mse",
            "study_test_mse_improvement",
            "classification_run_dir",
            "classification_validation_accuracy",
            "classification_test_accuracy",
            "classification_test_f1",
            "classification_test_precision",
            "classification_test_recall",
        ],
    )

    plot_delta_family_mse(merged_rows, FIGURE_DIR / "delta_family_mse.png")
    plot_delta_vs_classification(merged_rows, FIGURE_DIR / "delta_vs_classification_tradeoff.png")
    plot_classification_accuracy(merged_rows, FIGURE_DIR / "classification_accuracy_by_family.png")

    classification_rows = [row for row in merged_rows if row.classification_test_accuracy is not None]
    lowest_accuracy_row = min(classification_rows, key=lambda row: float(row.classification_test_accuracy))
    create_confusion_matrix_plot(lowest_accuracy_row, FIGURE_DIR / "classification_lowest_accuracy_confusion_matrix.png")

    regression_payload = generate_regression_outputs(latest_regression_root)
    diagrams = render_architecture_diagrams()

    summary_payload = {
        "latest_delta_study": str(latest_delta_study),
        "latest_regression_root": str(latest_regression_root),
        "best_delta_model_type": delta_rows[0].model_type,
        "best_delta_trial_number": delta_rows[0].best_trial_number,
        "best_delta_validation_corrected_mse": delta_rows[0].study_validation_corrected_mse,
        "hardest_to_classify_model_type": lowest_accuracy_row.model_type,
        "hardest_to_classify_trial_number": lowest_accuracy_row.best_trial_number,
        "hardest_to_classify_test_accuracy": lowest_accuracy_row.classification_test_accuracy,
        "report_path": str(SUMMARY_PATH),
        "figure_dir": str(FIGURE_DIR),
        "table_dir": str(TABLE_DIR),
        "diagram_dir": str(DIAGRAM_DIR),
    }
    save_json(SUMMARY_JSON_PATH, summary_payload)

    write_report(
        study_dir=latest_delta_study,
        regression_root=latest_regression_root,
        delta_rows=delta_rows,
        merged_rows=merged_rows,
        regression_payload=regression_payload,
        diagrams=diagrams,
    )

    print(SUMMARY_PATH)
    print(SUMMARY_JSON_PATH)


if __name__ == "__main__":
    main()
