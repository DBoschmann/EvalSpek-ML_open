from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate summary plots for a completed paper pipeline run.")
    parser.add_argument(
        "--pipeline-root",
        type=Path,
        default=Path("data/paper_pipeline_runs/paper_pipeline_ch100_12800"),
        help="Pipeline run directory that contains pipeline_manifest.json.",
    )
    parser.add_argument(
        "--figure-dir",
        type=Path,
        default=Path("data/reports/figures/paper_pipeline_ch100_12800"),
        help="Directory for generated figure files.",
    )
    parser.add_argument(
        "--table-dir",
        type=Path,
        default=Path("data/reports/tables/paper_pipeline_ch100_12800"),
        help="Directory for generated summary tables.",
    )
    return parser.parse_args()


def load_manifest(path: Path) -> dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def candidate_rows(manifest: dict[str, object]) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for iteration_payload in manifest.get("iterations", []):
        iteration = int(iteration_payload["iteration"])
        selected_trial = int(iteration_payload["selected_candidate_trial_number"])
        selected_model = str(iteration_payload["selected_candidate_model_type"])
        for rank, candidate in enumerate(iteration_payload.get("candidates", []), start=1):
            rows.append(
                {
                    "iteration": iteration,
                    "candidate_rank": rank,
                    "model_type": str(candidate["model_type"]),
                    "delta_trial_number": int(candidate["delta_trial_number"]),
                    "delta_objective_value": float(candidate["delta_objective_value"]),
                    "classification_best_trial": int(candidate["classification_best_trial"]),
                    "classification_best_validation_accuracy": float(candidate["classification_best_validation_accuracy"]),
                    "classification_best_test_accuracy": float(candidate["classification_best_test_accuracy"]),
                    "selected": (
                        int(candidate["delta_trial_number"]) == selected_trial
                        and str(candidate["model_type"]) == selected_model
                    ),
                }
            )
    return rows


def write_candidate_csv(rows: list[dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "iteration",
        "candidate_rank",
        "model_type",
        "delta_trial_number",
        "delta_objective_value",
        "classification_best_trial",
        "classification_best_validation_accuracy",
        "classification_best_test_accuracy",
        "selected",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_selected_accuracy(rows: list[dict[str, object]], *, threshold: float, path: Path) -> None:
    selected_rows = sorted((row for row in rows if row["selected"]), key=lambda row: int(row["iteration"]))
    iterations = [int(row["iteration"]) for row in selected_rows]
    accuracies = [100.0 * float(row["classification_best_test_accuracy"]) for row in selected_rows]
    labels = [str(row["model_type"]) for row in selected_rows]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(iterations, accuracies, marker="o", linewidth=2.5, color="#1f77b4")
    ax.axhline(100.0 * threshold, color="#c44e52", linestyle="--", linewidth=1.5, label=f"Threshold ({threshold:.0%})")
    for x, y, label in zip(iterations, accuracies, labels):
        ax.text(x, y + 0.25, label, ha="center", va="bottom", fontsize=9)
    ax.set_title("Selected Candidate Classification Accuracy by Iteration")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best Test Accuracy (%)")
    ax.set_xticks(iterations)
    ax.set_ylim(min(100.0 * threshold - 5.0, min(accuracies) - 1.0), 101.0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_candidate_bars(rows: list[dict[str, object]], path: Path) -> None:
    iterations = sorted({int(row["iteration"]) for row in rows})
    fig, (ax_acc, ax_obj) = plt.subplots(2, 1, figsize=(12, 9), sharex=True)
    width = 0.35
    colors = ["#4c78a8", "#f58518"]

    for idx, iteration in enumerate(iterations):
        iteration_rows = sorted(
            (row for row in rows if int(row["iteration"]) == iteration),
            key=lambda row: int(row["candidate_rank"]),
        )
        for rank_index, row in enumerate(iteration_rows):
            x = iteration + (rank_index - 0.5) * width
            accuracy = 100.0 * float(row["classification_best_test_accuracy"])
            objective = float(row["delta_objective_value"])
            color = colors[rank_index % len(colors)]
            edgecolor = "#111111" if bool(row["selected"]) else color
            linewidth = 2.0 if bool(row["selected"]) else 1.0
            label = f"rank {int(row['candidate_rank'])}" if idx == 0 else None
            ax_acc.bar(x, accuracy, width=width, color=color, alpha=0.9, edgecolor=edgecolor, linewidth=linewidth, label=label)
            ax_obj.bar(x, objective, width=width, color=color, alpha=0.9, edgecolor=edgecolor, linewidth=linewidth)
            ax_acc.text(x, accuracy + 0.15, str(row["model_type"]), ha="center", va="bottom", fontsize=8, rotation=20)
            ax_obj.text(x, objective + max(objective * 0.01, 0.002), f"{objective:.3f}", ha="center", va="bottom", fontsize=8, rotation=20)

    ax_acc.set_title("Top-2 Candidates per Iteration")
    ax_acc.set_ylabel("Classification Best Test Accuracy (%)")
    ax_acc.set_ylim(95.0, 101.0)
    ax_acc.grid(axis="y", alpha=0.25)
    ax_acc.legend(loc="lower right")

    ax_obj.set_ylabel("Delta Validation Corrected MSE")
    ax_obj.set_xlabel("Iteration")
    ax_obj.set_xticks(iterations)
    ax_obj.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_candidate_scatter(rows: list[dict[str, object]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 6))
    cmap = plt.get_cmap("tab10")
    for row in rows:
        iteration = int(row["iteration"])
        accuracy = 100.0 * float(row["classification_best_test_accuracy"])
        objective = float(row["delta_objective_value"])
        marker = "o" if bool(row["selected"]) else "s"
        ax.scatter(objective, accuracy, color=cmap((iteration - 1) % 10), s=90, marker=marker, alpha=0.9)
        ax.text(objective, accuracy + 0.12, f"it{iteration}:{row['model_type']}", fontsize=8, ha="center")
    ax.set_title("Candidate Tradeoff: Delta Objective vs Classification Accuracy")
    ax.set_xlabel("Delta Validation Corrected MSE")
    ax.set_ylabel("Classification Best Test Accuracy (%)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def write_summary_json(manifest: dict[str, object], rows: list[dict[str, object]], path: Path, *, pipeline_root: Path) -> None:
    selected_rows = sorted((row for row in rows if row["selected"]), key=lambda row: int(row["iteration"]))
    payload = {
        "pipeline_root": str(pipeline_root),
        "stop_reason": manifest.get("stop_reason"),
        "stop_iteration": manifest.get("stop_iteration"),
        "channel_start": manifest.get("channel_start"),
        "channel_stop": manifest.get("channel_stop"),
        "final_candidate": manifest.get("final_candidate"),
        "selected_candidates": selected_rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def main() -> None:
    args = parse_args()
    manifest = load_manifest(args.pipeline_root / "pipeline_manifest.json")
    rows = candidate_rows(manifest)

    output_stem = args.pipeline_root.name
    write_candidate_csv(rows, args.table_dir / f"{output_stem}_candidate_summary.csv")
    write_summary_json(
        manifest,
        rows,
        args.table_dir / f"{output_stem}_summary.json",
        pipeline_root=args.pipeline_root,
    )
    plot_selected_accuracy(
        rows,
        threshold=float(manifest.get("classification_threshold", 0.80)),
        path=args.figure_dir / f"{output_stem}_selected_accuracy.png",
    )
    plot_candidate_bars(rows, args.figure_dir / f"{output_stem}_candidate_bars.png")
    plot_candidate_scatter(rows, args.figure_dir / f"{output_stem}_candidate_scatter.png")


if __name__ == "__main__":
    main()
