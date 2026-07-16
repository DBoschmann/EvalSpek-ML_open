from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from data_generation.training import PredictionBundle, TrainingArtifacts

os.environ["MPLCONFIGDIR"] = "/tmp/matplotlib"


def _load_pyplot():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def _ensure_figure_dir(base_dir: Path) -> Path:
    figure_dir = base_dir / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    return figure_dir


def plot_training_history(history: list[dict[str, object]], output_path: Path, *, loss_name: str) -> Path:
    plt = _load_pyplot()
    objective_label = "L_inf objective" if loss_name == "linf" else "MSE objective"
    epochs = [int(row["epoch"]) for row in history]
    train_loss = [float(row["train_loss"]) for row in history]
    val_loss = [float(row["val_loss"]) for row in history]
    train_corrected_mse = [float(row["train_metrics"]["corrected_mse"]) for row in history]
    val_corrected_mse = [float(row["val_metrics"]["corrected_mse"]) for row in history]
    train_corrected_linf = [float(row["train_metrics"]["corrected_linf"]) for row in history]
    val_corrected_linf = [float(row["val_metrics"]["corrected_linf"]) for row in history]

    test_epochs = [int(row["epoch"]) for row in history if row.get("test_metrics") is not None]
    test_loss = [float(row["test_loss"]) for row in history if row.get("test_loss") is not None]
    test_corrected_mse = [float(row["test_metrics"]["corrected_mse"]) for row in history if row.get("test_metrics") is not None]
    test_corrected_linf = [float(row["test_metrics"]["corrected_linf"]) for row in history if row.get("test_metrics") is not None]

    fig, axes = plt.subplots(1, 3, figsize=(18, 4.8))
    axes[0].plot(epochs, train_loss, label="train", linewidth=2.0)
    axes[0].plot(epochs, val_loss, label="validation", linewidth=2.0)
    if test_epochs:
        axes[0].plot(test_epochs, test_loss, marker="o", label="test", linewidth=1.8)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel(objective_label)
    axes[0].set_title("Objective Progression")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(epochs, train_corrected_mse, label="train", linewidth=2.0)
    axes[1].plot(epochs, val_corrected_mse, label="validation", linewidth=2.0)
    if test_epochs:
        axes[1].plot(test_epochs, test_corrected_mse, marker="o", label="test", linewidth=1.8)
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("MSE")
    axes[1].set_title("Corrected MSE Progression")
    axes[1].legend()
    axes[1].grid(alpha=0.3)

    axes[2].plot(epochs, train_corrected_linf, label="train", linewidth=2.0)
    axes[2].plot(epochs, val_corrected_linf, label="validation", linewidth=2.0)
    if test_epochs:
        axes[2].plot(test_epochs, test_corrected_linf, marker="o", label="test", linewidth=1.8)
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("L_inf")
    axes[2].set_title("Corrected L_inf Progression")
    axes[2].legend()
    axes[2].grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_improvement_scatter(predictions: PredictionBundle, output_path: Path) -> Path:
    plt = _load_pyplot()
    before = np.asarray([row["uncorrected_mse"] for row in predictions.sample_metrics], dtype=np.float64)
    after = np.asarray([row["corrected_mse"] for row in predictions.sample_metrics], dtype=np.float64)
    bound = float(max(before.max(initial=0.0), after.max(initial=0.0)))

    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    ax.scatter(before, after, alpha=0.8)
    ax.plot([0.0, bound], [0.0, bound], linestyle="--", color="black", linewidth=1.0)
    ax.set_xlabel("Uncorrected MSE")
    ax.set_ylabel("Corrected MSE")
    ax.set_title("Pair-Level Improvement")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_improvement_histogram(predictions: PredictionBundle, output_path: Path) -> Path:
    plt = _load_pyplot()
    improvements = np.asarray([row["mse_improvement"] for row in predictions.sample_metrics], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(improvements, bins=min(20, max(5, improvements.shape[0] // 4)), alpha=0.85)
    ax.axvline(0.0, linestyle="--", color="black", linewidth=1.0)
    ax.set_xlabel("MSE improvement")
    ax.set_ylabel("Number of pairs")
    ax.set_title("Distribution of Correction Gains")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_example_overlays(predictions: PredictionBundle, output_path: Path, *, max_examples: int = 4) -> Path:
    plt = _load_pyplot()
    ordered = sorted(predictions.sample_metrics, key=lambda row: float(row["mse_improvement"]), reverse=True)
    chosen = ordered[: max_examples]
    n_examples = len(chosen)
    channels = np.arange(predictions.channel_start, predictions.channel_stop + 1, dtype=np.int64)
    fig, axes = plt.subplots(n_examples, 1, figsize=(12, max(3.0 * n_examples, 3.0)), sharex=True)
    if n_examples == 1:
        axes = [axes]

    for axis, row in zip(axes, chosen, strict=False):
        pair_index = predictions.pair_ids.index(str(row["pair_id"]))
        axis.plot(channels, predictions.simulated_counts_log1p[pair_index], label="simulated", alpha=0.75)
        axis.plot(channels, predictions.corrected_counts_log1p[pair_index], label="corrected", alpha=0.85)
        axis.plot(channels, predictions.real_counts_log1p[pair_index], label="real", alpha=0.75)
        axis.set_ylabel("log1p(counts)")
        axis.set_title(
            f"{row['pair_id']} | "
            f"uncorrected={row['uncorrected_mse']:.4f} "
            f"corrected={row['corrected_mse']:.4f}"
        )
        axis.grid(alpha=0.25)

    axes[0].legend(loc="upper right")
    axes[-1].set_xlabel("Channel")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_channel_mean_absolute_error(predictions: PredictionBundle, output_path: Path) -> Path:
    plt = _load_pyplot()
    before = predictions.channel_metrics["uncorrected_mean_abs_error"]
    after = predictions.channel_metrics["corrected_mean_abs_error"]
    improvement = predictions.channel_metrics["mean_abs_error_improvement"]
    channels = np.arange(predictions.channel_start, predictions.channel_stop + 1, dtype=np.int64)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7), sharex=True)
    axes[0].plot(channels, before, label="uncorrected mean abs error", alpha=0.8)
    axes[0].plot(channels, after, label="corrected mean abs error", alpha=0.85)
    axes[0].set_ylabel("Mean absolute error")
    axes[0].set_title("Average Error Per Channel")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(channels, improvement, label="abs error improvement")
    axes[1].axhline(0.0, linestyle="--", color="black", linewidth=1.0)
    axes[1].set_xlabel("Channel")
    axes[1].set_ylabel("Improvement")
    axes[1].set_title("Per-Channel Improvement")
    axes[1].grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_channel_mean_signed_error(predictions: PredictionBundle, output_path: Path) -> Path:
    plt = _load_pyplot()
    before = predictions.channel_metrics["uncorrected_mean_signed_error"]
    after = predictions.channel_metrics["corrected_mean_signed_error"]
    channels = np.arange(predictions.channel_start, predictions.channel_stop + 1, dtype=np.int64)

    fig, ax = plt.subplots(figsize=(14, 4.5))
    ax.plot(channels, before, label="uncorrected mean signed error", alpha=0.8)
    ax.plot(channels, after, label="corrected mean signed error", alpha=0.85)
    ax.axhline(0.0, linestyle="--", color="black", linewidth=1.0)
    ax.set_xlabel("Channel")
    ax.set_ylabel("Mean signed error")
    ax.set_title("Signed Error Per Channel")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_run_visualizations(artifacts: TrainingArtifacts, *, split_name: str = "test") -> list[Path]:
    figure_dir = _ensure_figure_dir(artifacts.run_dir)
    predictions = artifacts.test_predictions if split_name == "test" else artifacts.validation_predictions
    outputs = [
        plot_training_history(artifacts.history, figure_dir / "training_history.png", loss_name=artifacts.config.loss_name),
        plot_improvement_scatter(predictions, figure_dir / f"{split_name}_improvement_scatter.png"),
        plot_improvement_histogram(predictions, figure_dir / f"{split_name}_improvement_histogram.png"),
        plot_example_overlays(predictions, figure_dir / f"{split_name}_example_overlays.png"),
        plot_channel_mean_absolute_error(predictions, figure_dir / f"{split_name}_channel_mean_absolute_error.png"),
        plot_channel_mean_signed_error(predictions, figure_dir / f"{split_name}_channel_mean_signed_error.png"),
    ]
    return outputs


def _completed_trials(trials: list[dict[str, object]]) -> list[dict[str, object]]:
    return [trial for trial in trials if trial["state"] == "COMPLETE" and trial["value"] is not None]


def plot_study_objective_history(trials: list[dict[str, object]], output_path: Path, *, objective_label: str) -> Path:
    plt = _load_pyplot()
    completed = _completed_trials(trials)
    x = [int(trial["number"]) for trial in completed]
    y = [float(trial["value"]) for trial in completed]
    running_best = np.minimum.accumulate(np.asarray(y, dtype=np.float64)) if y else np.asarray([], dtype=np.float64)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(x, y, marker="o", label="trial objective")
    if running_best.size > 0:
        ax.plot(x, running_best, label="best so far", linewidth=2.0)
    ax.set_xlabel("Trial")
    ax.set_ylabel(objective_label)
    ax.set_title("Optuna Objective History")
    ax.grid(alpha=0.3)
    ax.legend()

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def plot_study_param_scatter(
    trials: list[dict[str, object]],
    *,
    param_name: str,
    output_path: Path,
    objective_label: str,
) -> Path | None:
    completed = [trial for trial in _completed_trials(trials) if param_name in trial["params"]]
    if not completed:
        return None

    plt = _load_pyplot()
    x_values = [trial["params"][param_name] for trial in completed]
    y_values = [float(trial["value"]) for trial in completed]

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(x_values, y_values, alpha=0.85)
    if param_name in {"lr", "weight_decay"}:
        ax.set_xscale("log")
    ax.set_xlabel(param_name)
    ax.set_ylabel(objective_label)
    ax.set_title(f"Parameter Sweep: {param_name}")
    ax.grid(alpha=0.3)

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return output_path


def write_study_visualizations(study_dir: Path, trials: list[dict[str, object]], *, objective_label: str) -> list[Path]:
    figure_dir = _ensure_figure_dir(study_dir)
    outputs: list[Path] = []
    outputs.append(plot_study_objective_history(trials, figure_dir / "objective_history.png", objective_label=objective_label))
    for param_name in ("lr", "weight_decay", "hidden_dim", "latent_dim", "batch_size", "epochs", "patience"):
        result = plot_study_param_scatter(
            trials,
            param_name=param_name,
            output_path=figure_dir / f"{param_name}_scatter.png",
            objective_label=objective_label,
        )
        if result is not None:
            outputs.append(result)
    return outputs
