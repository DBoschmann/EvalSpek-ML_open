from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classification.data import save_classification_data_dill
from data_generation.apply_correction import apply_checkpoint_to_dills
from data_generation.data import load_spectrum_collection
from data_generation.training import TrainingConfig, save_json, train_delta_model
from data_generation.visualization import write_run_visualizations


DEFAULT_SELECTED_WINNERS_CSV = Path("data/full_pipeline_runs/1/results/tables/selected_iteration_winners.csv")
DEFAULT_OUTPUT_DIR = Path("data/full_pipeline_runs/1/diffusion_iteration_comparison")
DEFAULT_REAL_DILL = Path("data/dills/spectra_list.dill")
DEFAULT_PAIR_DILL = Path("data/dills/real_sim_pairs.dill")
DEFAULT_SIMULATED_ROOT_DILL = Path("data/dills/data_sim_root.dill")
DEFAULT_CHANNEL_START = 100
DEFAULT_CHANNEL_STOP = 12800


@dataclass(frozen=True)
class WinnerContext:
    row: dict[str, str]
    iteration: int
    input_pair_dill: Path
    input_simulated_root_dill: Path
    winner_split_manifest: Path | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a conditional diffusion residual corrector against each selected paper-pipeline iteration winner."
    )
    parser.add_argument("--selected-winners-csv", type=Path, default=DEFAULT_SELECTED_WINNERS_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--real-dill", type=Path, default=DEFAULT_REAL_DILL)
    parser.add_argument("--initial-pair-dill", type=Path, default=DEFAULT_PAIR_DILL)
    parser.add_argument("--initial-simulated-root-dill", type=Path, default=DEFAULT_SIMULATED_ROOT_DILL)
    parser.add_argument("--channel-start", type=int, default=DEFAULT_CHANNEL_START)
    parser.add_argument("--channel-stop", type=int, default=DEFAULT_CHANNEL_STOP)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--diffusion-steps", type=int, default=16)
    parser.add_argument("--diffusion-beta-schedule", choices=["linear", "cosine"], default="cosine")
    parser.add_argument("--diffusion-target-scale-mode", choices=["none", "train_rms"], default="train_rms")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=6)
    parser.add_argument("--classification-trials", type=int, default=5)
    parser.add_argument("--classification-backbone-space", choices=["auto_only", "torchvision_only", "custom_only", "spectrum_1d_only", "mixed"], default="mixed")
    parser.add_argument("--classification-representation-mode", choices=["gadf_gasf_mtf", "gadf_only_repeated", "raw_signal_1d"], default="gadf_gasf_mtf")
    parser.add_argument("--classification-signal-mode", choices=["counts", "normalized", "log_normalized"], default="log_normalized")
    parser.add_argument("--fixed-split-manifest", type=Path, default=None, help="Override the classifier split manifest from the winners CSV.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-iterations", type=int, default=None)
    parser.add_argument("--max-apply-spectra", type=int, default=None, help="Optional cap for corrected simulated spectra; mainly for smoke checks.")
    parser.add_argument("--skip-classification", action="store_true")
    parser.add_argument("--resume-existing", action="store_true", help="Reuse existing per-iteration diffusion and classifier artifacts when present.")
    parser.add_argument("--smoke", action="store_true", help="Use tiny delta/classifier budgets for wiring checks.")
    return parser.parse_args()


def resolve_repo_path(path: str | Path | None) -> Path | None:
    if path is None:
        return None
    resolved = Path(path)
    if not str(resolved):
        return None
    return resolved if resolved.is_absolute() else PROJECT_ROOT / resolved


def read_winner_rows(path: Path) -> list[dict[str, str]]:
    resolved = resolve_repo_path(path)
    if resolved is None or not resolved.exists():
        raise FileNotFoundError(f"Selected winners CSV not found: {path}")
    with resolved.open("r", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise ValueError(f"Selected winners CSV has no rows: {resolved}")
    return sorted(rows, key=lambda row: int(row["iteration"]))


def build_iteration_contexts(
    rows: list[dict[str, str]],
    *,
    initial_pair_dill: Path,
    initial_simulated_root_dill: Path,
    fixed_split_manifest: Path | None,
) -> list[WinnerContext]:
    contexts: list[WinnerContext] = []
    current_pair_dill = resolve_repo_path(initial_pair_dill)
    current_simulated_root_dill = resolve_repo_path(initial_simulated_root_dill)
    if current_pair_dill is None or current_simulated_root_dill is None:
        raise ValueError("Initial pair and simulated-root dill paths are required.")

    for row in rows:
        iteration = int(row["iteration"])
        split_manifest = resolve_repo_path(fixed_split_manifest)
        if split_manifest is None:
            split_manifest = resolve_repo_path(row.get("classification_fixed_split_manifest"))
        contexts.append(
            WinnerContext(
                row=row,
                iteration=iteration,
                input_pair_dill=current_pair_dill,
                input_simulated_root_dill=current_simulated_root_dill,
                winner_split_manifest=split_manifest,
            )
        )
        current_pair_dill = resolve_repo_path(row["next_pair_dill"])
        current_simulated_root_dill = resolve_repo_path(row["improved_root_dill"])
        if current_pair_dill is None or current_simulated_root_dill is None:
            raise ValueError(f"Winner row for iteration {iteration} is missing next context paths.")
    return contexts


def read_best_classification_metrics(study_dir: Path) -> tuple[int, float, float]:
    best_payload = json.loads((study_dir / "best_trial.json").read_text(encoding="utf-8"))
    trials_payload = json.loads((study_dir / "trials_summary.json").read_text(encoding="utf-8"))
    best_trial_number = int(best_payload["best_trial_number"])
    best_validation_accuracy = float(best_payload["best_value"])
    best_test_accuracy = float("nan")
    for row in trials_payload.get("trials", []):
        if int(row["number"]) == best_trial_number:
            best_test_accuracy = float(row.get("user_attrs", {}).get("test_accuracy", float("nan")))
            break
    return best_trial_number, best_validation_accuracy, best_test_accuracy


def run_classification_study(
    *,
    classification_data_dill: Path,
    studies_root: Path,
    study_name: str,
    args: argparse.Namespace,
    fixed_split_manifest: Path | None,
    seed: int,
) -> Path:
    studies_root.mkdir(parents=True, exist_ok=True)
    command = [
        sys.executable,
        "classification/optuna_study.py",
        "--classification-dill",
        str(classification_data_dill),
        "--study-name",
        study_name,
        "--studies-root",
        str(studies_root),
        "--n-trials",
        str(args.classification_trials),
        "--seed",
        str(seed),
        "--start-channel",
        str(args.channel_start),
        "--end-channel",
        str(args.channel_stop + 1),
        "--backbone-space",
        args.classification_backbone_space,
        "--representation-mode",
        args.classification_representation_mode,
        "--signal-mode",
        args.classification_signal_mode,
    ]
    if fixed_split_manifest is not None:
        if not fixed_split_manifest.exists():
            raise FileNotFoundError(f"Fixed split manifest not found: {fixed_split_manifest}")
        command.extend(["--fixed-split-manifest", str(fixed_split_manifest)])
    if args.smoke:
        command.append("--smoke")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
    return studies_root / study_name


def train_or_load_diffusion(
    *,
    context: WinnerContext,
    iteration_dir: Path,
    args: argparse.Namespace,
    seed: int,
) -> tuple[Path, dict[str, Any]]:
    run_dir = iteration_dir / "diffusion_delta"
    metrics_path = run_dir / "metrics.json"
    checkpoint_path = run_dir / "best_model.pt"
    if args.resume_existing and metrics_path.exists() and checkpoint_path.exists():
        return checkpoint_path, json.loads(metrics_path.read_text(encoding="utf-8"))
    if run_dir.exists() and not args.resume_existing:
        raise FileExistsError(f"Refusing to overwrite existing diffusion run directory: {run_dir}")

    winner_delta_split = resolve_repo_path(context.row.get("candidate_dir"))
    split_manifest = winner_delta_split / "delta_retrain" / "splits.json" if winner_delta_split is not None else None
    if split_manifest is not None and not split_manifest.exists():
        split_manifest = None
    if args.smoke:
        split_manifest = None
    config = TrainingConfig(
        pair_dill=context.input_pair_dill,
        channel_start=args.channel_start,
        channel_stop=args.channel_stop,
        model_type="conditional_diffusion_1d",
        hidden_dim=args.hidden_dim,
        diffusion_steps=args.diffusion_steps,
        diffusion_beta_schedule=args.diffusion_beta_schedule,
        diffusion_target_scale_mode=args.diffusion_target_scale_mode,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        loss_name="mse",
        smoothness_lambda=0.0,
        seed=seed,
        patience=args.patience,
        test_eval_interval=max(1, min(args.epochs, 5)),
        split_manifest_path=split_manifest,
        run_name=run_dir.name,
        output_root=run_dir.parent,
        save_checkpoints=True,
        smoke=args.smoke,
    )
    artifacts = train_delta_model(config, run_dir=run_dir)
    write_run_visualizations(artifacts)
    if artifacts.checkpoint_path is None:
        raise RuntimeError(f"Diffusion training for iteration {context.iteration} did not produce a checkpoint.")
    return artifacts.checkpoint_path, artifacts.to_metrics_payload()


def run_iteration_comparison(
    *,
    context: WinnerContext,
    output_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    iteration_dir = output_dir / f"iteration_{context.iteration:02d}"
    iteration_dir.mkdir(parents=True, exist_ok=True)
    seed = int(args.seed) + context.iteration - 1

    checkpoint_path, metrics_payload = train_or_load_diffusion(
        context=context,
        iteration_dir=iteration_dir,
        args=args,
        seed=seed,
    )
    correction_output_dir = iteration_dir / "corrected_root"
    correction_summary_path = correction_output_dir / "correction_summary.json"
    if args.resume_existing and correction_summary_path.exists():
        correction_summary = json.loads(correction_summary_path.read_text(encoding="utf-8"))
    else:
        correction_summary = apply_checkpoint_to_dills(
            checkpoint_path,
            [context.input_simulated_root_dill],
            output_dir=correction_output_dir,
            max_spectra=(8 if args.smoke and args.max_apply_spectra is None else args.max_apply_spectra),
        )
    diffusion_improved_root_dill = Path(str(correction_summary["outputs"][0]["output_dill"]))

    classification_best_trial: int | None = None
    classification_best_validation_accuracy: float | None = None
    classification_best_test_accuracy: float | None = None
    classification_study_dir: Path | None = None
    classification_data_dill: Path | None = None
    classifier_fixed_split: Path | None = None
    if not args.skip_classification:
        classification_data_dill = iteration_dir / "classification_data.dill"
        if not (args.resume_existing and classification_data_dill.exists()):
            save_classification_data_dill(
                classification_data_dill,
                real_spectra=load_spectrum_collection(resolve_repo_path(args.real_dill)),
                simulated_spectra=load_spectrum_collection(diffusion_improved_root_dill),
                metadata={
                    "source": "diffusion_iteration_comparison",
                    "iteration": context.iteration,
                    "winner_model_type": context.row["model_type"],
                    "diffusion_checkpoint": str(checkpoint_path),
                    "input_pair_dill": str(context.input_pair_dill),
                    "input_simulated_root_dill": str(context.input_simulated_root_dill),
                },
            )
        classification_study_dir = iteration_dir / "classification_studies" / f"diffusion_iteration_{context.iteration:02d}"
        classifier_fixed_split = None if args.smoke else context.winner_split_manifest
        if not (args.resume_existing and (classification_study_dir / "best_trial.json").exists()):
            classification_study_dir = run_classification_study(
                classification_data_dill=classification_data_dill,
                studies_root=iteration_dir / "classification_studies",
                study_name=f"diffusion_iteration_{context.iteration:02d}",
                args=args,
                fixed_split_manifest=classifier_fixed_split,
                seed=seed,
            )
        (
            classification_best_trial,
            classification_best_validation_accuracy,
            classification_best_test_accuracy,
        ) = read_best_classification_metrics(classification_study_dir)

    validation_metrics = metrics_payload["validation"]["metrics"]
    test_metrics = metrics_payload["test"]["metrics"]
    row = {
        "iteration": context.iteration,
        "winner_model_type": context.row["model_type"],
        "winner_candidate_rank": int(context.row["candidate_rank"]),
        "winner_delta_trial_number": int(context.row["delta_trial_number"]),
        "winner_delta_objective_value": float(context.row["delta_objective_value"]),
        "winner_classification_best_test_accuracy": float(context.row["classification_best_test_accuracy"]),
        "winner_classification_best_validation_accuracy": float(context.row["classification_best_validation_accuracy"]),
        "diffusion_validation_corrected_mse": float(validation_metrics["corrected_mse"]),
        "diffusion_validation_uncorrected_mse": float(validation_metrics["uncorrected_mse"]),
        "diffusion_test_corrected_mse": float(test_metrics["corrected_mse"]),
        "diffusion_test_uncorrected_mse": float(test_metrics["uncorrected_mse"]),
        "diffusion_best_epoch": int(metrics_payload["best_epoch"]),
        "diffusion_checkpoint_path": str(checkpoint_path),
        "diffusion_improved_root_dill": str(diffusion_improved_root_dill),
        "diffusion_classification_best_trial": classification_best_trial,
        "diffusion_classification_best_validation_accuracy": classification_best_validation_accuracy,
        "diffusion_classification_best_test_accuracy": classification_best_test_accuracy,
        "diffusion_minus_winner_classification_test_accuracy": (
            None
            if classification_best_test_accuracy is None
            else float(classification_best_test_accuracy) - float(context.row["classification_best_test_accuracy"])
        ),
        "classification_data_dill": str(classification_data_dill) if classification_data_dill is not None else None,
        "classification_study_dir": str(classification_study_dir) if classification_study_dir is not None else None,
        "input_pair_dill": str(context.input_pair_dill),
        "input_simulated_root_dill": str(context.input_simulated_root_dill),
        "classifier_fixed_split_manifest": (
            str(classifier_fixed_split)
            if classifier_fixed_split is not None
            else None
        ),
        "winner_fixed_split_manifest": str(context.winner_split_manifest) if context.winner_split_manifest is not None else None,
    }
    save_json(iteration_dir / "comparison_row.json", row)
    return row


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    output_dir = resolve_repo_path(args.output_dir)
    if output_dir is None:
        raise ValueError("--output-dir is required.")
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_winner_rows(args.selected_winners_csv)
    if args.max_iterations is not None:
        rows = rows[: max(0, int(args.max_iterations))]
    contexts = build_iteration_contexts(
        rows,
        initial_pair_dill=args.initial_pair_dill,
        initial_simulated_root_dill=args.initial_simulated_root_dill,
        fixed_split_manifest=args.fixed_split_manifest,
    )
    manifest: dict[str, Any] = {
        "started_at_utc": datetime.now(UTC).isoformat(),
        "selected_winners_csv": str(resolve_repo_path(args.selected_winners_csv)),
        "output_dir": str(output_dir),
        "settings": {
            "channel_start": args.channel_start,
            "channel_stop": args.channel_stop,
            "hidden_dim": args.hidden_dim,
            "diffusion_steps": args.diffusion_steps,
            "diffusion_beta_schedule": args.diffusion_beta_schedule,
            "diffusion_target_scale_mode": args.diffusion_target_scale_mode,
            "batch_size": args.batch_size,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "classification_trials": args.classification_trials,
            "classification_backbone_space": args.classification_backbone_space,
            "classification_representation_mode": args.classification_representation_mode,
            "classification_signal_mode": args.classification_signal_mode,
            "seed": args.seed,
            "smoke": args.smoke,
            "skip_classification": args.skip_classification,
            "max_apply_spectra": args.max_apply_spectra,
        },
        "rows": [],
    }
    save_json(output_dir / "comparison_manifest.json", manifest)
    comparison_rows: list[dict[str, Any]] = []
    for context in contexts:
        row = run_iteration_comparison(context=context, output_dir=output_dir, args=args)
        comparison_rows.append(row)
        manifest["rows"] = comparison_rows
        save_json(output_dir / "comparison_manifest.json", manifest)
        write_csv(output_dir / "diffusion_vs_iteration_winners.csv", comparison_rows)
    manifest["finished_at_utc"] = datetime.now(UTC).isoformat()
    save_json(output_dir / "comparison_manifest.json", manifest)
    write_csv(output_dir / "diffusion_vs_iteration_winners.csv", comparison_rows)
    print(f"Wrote comparison to {output_dir / 'diffusion_vs_iteration_winners.csv'}")


if __name__ == "__main__":
    main()
