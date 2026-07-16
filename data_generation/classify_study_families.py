from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classification.training import (
    DEFAULT_REAL_DILL,
    DEFAULT_RUNS_DIR as DEFAULT_CLASSIFICATION_RUNS_DIR,
    TrainingConfig as ClassificationTrainingConfig,
    train_classifier,
)
from data_generation.apply_correction import apply_checkpoint_to_dills, corrected_dill_output_path
from data_generation.retrain_trial_and_classify import (
    _latest_existing_checkpoint_run,
    _unique_run_name,
    load_trial_training_config,
)
from data_generation.training import (
    DEFAULT_OUTPUTS_DIR,
    DEFAULT_RUNS_DIR,
    TrainingArtifacts,
    save_json,
    train_delta_model,
)
from data_generation.visualization import write_run_visualizations


DEFAULT_STUDY_DIR = Path("data_generation/studies/paired_delta_improved_variants_20260407T084153Z")
DEFAULT_SIMULATED_DILL = Path("data/dills/data_sim_root.dill")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Retrain or reuse the best trial from each correction model family in a study, "
            "apply it to simulated spectra, then train a real-vs-improved classifier and rank families."
        )
    )
    parser.add_argument("--study-dir", type=Path, default=DEFAULT_STUDY_DIR)
    parser.add_argument("--real-dill", type=Path, default=DEFAULT_REAL_DILL)
    parser.add_argument("--simulated-dill", type=Path, default=DEFAULT_SIMULATED_DILL)
    parser.add_argument("--correction-runs-root", type=Path, default=DEFAULT_RUNS_DIR)
    parser.add_argument("--correction-output-root", type=Path, default=DEFAULT_OUTPUTS_DIR)
    parser.add_argument("--classification-output-root", type=Path, default=DEFAULT_CLASSIFICATION_RUNS_DIR)
    parser.add_argument("--start-channel", type=int, default=50)
    parser.add_argument("--end-channel", type=int, default=12500)
    parser.add_argument("--image-size", type=int, default=64)
    parser.add_argument("--signal-mode", choices=["counts", "normalized", "log_normalized"], default="log_normalized")
    parser.add_argument(
        "--classification-backbone",
        choices=["auto", "torchvision_resnet18", "custom_resnet18_like"],
        default="auto",
    )
    parser.add_argument("--classification-batch-size", type=int, default=16)
    parser.add_argument("--classification-epochs", type=int, default=5)
    parser.add_argument("--classification-lr", type=float, default=3e-4)
    parser.add_argument("--classification-weight-decay", type=float, default=1e-4)
    parser.add_argument("--classification-patience", type=int, default=3)
    parser.add_argument("--classification-balance-mode", choices=["undersample", "none"], default="undersample")
    parser.add_argument("--classification-max-per-class", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force-retrain-correction", action="store_true")
    parser.add_argument("--force-retrain-classification", action="store_true")
    parser.add_argument(
        "--model-type",
        action="append",
        default=[],
        help="Optional model family filter. Repeat to evaluate only selected families.",
    )
    parser.add_argument(
        "--output-name",
        type=str,
        default="classification_family_summary.json",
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


def _latest_existing_run(output_root: Path, base_name: str) -> Path | None:
    candidates = sorted(
        output_root.glob(f"{base_name}*"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    for candidate in candidates:
        metrics_path = candidate / "metrics.json"
        if metrics_path.exists():
            return candidate
    return None


def _retrain_prefix(study_dir: Path, trial_number: int) -> str:
    return f"{study_dir.name}_trial_{trial_number:04d}_retrain"


def _ensure_correction_checkpoint(
    *,
    study_dir: Path,
    family_entry: dict[str, Any],
    correction_runs_root: Path,
    force_retrain: bool,
) -> tuple[Path, str, Path]:
    trial_number = int(family_entry["best_trial_number"])
    trial_dir = study_dir / "trials" / f"trial_{trial_number:04d}"
    trial_checkpoint = trial_dir / "best_model.pt"
    if trial_checkpoint.exists() and not force_retrain:
        return trial_checkpoint, "study_trial_checkpoint", trial_dir

    retrain_prefix = _retrain_prefix(study_dir, trial_number)
    reusable_run_dir = None if force_retrain else _latest_existing_checkpoint_run(correction_runs_root, retrain_prefix)
    if reusable_run_dir is not None:
        return reusable_run_dir / "best_model.pt", "existing_retrain_checkpoint", reusable_run_dir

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
    return artifacts.checkpoint_path, "retrained_checkpoint", artifacts.run_dir


def _ensure_improved_dill(
    *,
    checkpoint_path: Path,
    correction_root_dir: Path,
    simulated_dill: Path,
    correction_output_root: Path,
    trial_number: int,
) -> Path:
    output_dir = correction_output_root / correction_root_dir.name
    output_name_tag = f"trial_{trial_number:04d}"
    expected_output = corrected_dill_output_path(
        simulated_dill,
        output_dir,
        output_name_tag=output_name_tag,
    )
    if expected_output.exists():
        return expected_output
    summary = apply_checkpoint_to_dills(
        checkpoint_path,
        [simulated_dill],
        output_dir=output_dir,
        output_name_tag=output_name_tag,
    )
    return Path(str(summary["outputs"][0]["output_dill"]))


def _load_classification_metrics(run_dir: Path) -> dict[str, Any]:
    metrics_path = run_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(f"Missing classification metrics: {metrics_path}")
    return json.loads(metrics_path.read_text(encoding="utf-8"))


def _ensure_classification_run(
    *,
    correction_root_dir: Path,
    improved_dill: Path,
    cli_args: argparse.Namespace,
) -> tuple[Path, dict[str, Any], str]:
    base_name = (
        f"real_vs_improved_{correction_root_dir.name}_"
        f"ch{cli_args.start_channel}_{cli_args.end_channel}"
    )
    reusable_run = None if cli_args.force_retrain_classification else _latest_existing_run(
        cli_args.classification_output_root,
        base_name,
    )
    if reusable_run is not None:
        return reusable_run, _load_classification_metrics(reusable_run), "existing_classification_run"

    run_name = _unique_run_name(cli_args.classification_output_root, base_name)
    classification_config = ClassificationTrainingConfig(
        real_dill=cli_args.real_dill,
        simulated_dill=[improved_dill],
        signal_mode=cli_args.signal_mode,
        start_channel=cli_args.start_channel,
        end_channel=cli_args.end_channel,
        image_size=cli_args.image_size,
        balance_mode=cli_args.classification_balance_mode,
        max_per_class=cli_args.classification_max_per_class,
        batch_size=cli_args.classification_batch_size,
        epochs=cli_args.classification_epochs,
        lr=cli_args.classification_lr,
        weight_decay=cli_args.classification_weight_decay,
        seed=cli_args.seed,
        backbone=cli_args.classification_backbone,
        patience=cli_args.classification_patience,
        run_name=run_name,
        output_root=cli_args.classification_output_root,
    )
    artifacts = train_classifier(classification_config)
    return artifacts.run_dir, artifacts.to_metrics_payload(), "new_classification_run"


def _result_row(
    *,
    family_entry: dict[str, Any],
    checkpoint_path: Path,
    checkpoint_source: str,
    correction_root_dir: Path,
    improved_dill: Path,
    classification_run_dir: Path,
    classification_metrics: dict[str, Any],
    classification_source: str,
) -> dict[str, Any]:
    validation = classification_metrics["validation"]
    test = classification_metrics["test"]
    return {
        "model_type": str(family_entry["model_type"]),
        "best_trial_number": int(family_entry["best_trial_number"]),
        "correction_validation_corrected_mse": float(family_entry["best_value"]),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_source": checkpoint_source,
        "correction_root_dir": str(correction_root_dir),
        "improved_dill": str(improved_dill),
        "classification_run_dir": str(classification_run_dir),
        "classification_source": classification_source,
        "classification_best_epoch": int(classification_metrics["best_epoch"]),
        "classification_device": str(classification_metrics["device"]),
        "classification_val_accuracy": float(validation["metrics"]["accuracy"]),
        "classification_val_loss": float(validation["loss"]),
        "classification_test_accuracy": float(test["metrics"]["accuracy"]),
        "classification_test_loss": float(test["loss"]),
        "classification_test_f1": float(test["metrics"]["f1"]),
        "classification_test_precision": float(test["metrics"]["precision"]),
        "classification_test_recall": float(test["metrics"]["recall"]),
        "classification_test_score_mean": float(test["metrics"].get("score_mean", 0.0)),
    }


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
        checkpoint_path, checkpoint_source, correction_root_dir = _ensure_correction_checkpoint(
            study_dir=cli_args.study_dir,
            family_entry=family_entry,
            correction_runs_root=cli_args.correction_runs_root,
            force_retrain=cli_args.force_retrain_correction,
        )
        improved_dill = _ensure_improved_dill(
            checkpoint_path=checkpoint_path,
            correction_root_dir=correction_root_dir,
            simulated_dill=cli_args.simulated_dill,
            correction_output_root=cli_args.correction_output_root,
            trial_number=trial_number,
        )
        classification_run_dir, classification_metrics, classification_source = _ensure_classification_run(
            correction_root_dir=correction_root_dir,
            improved_dill=improved_dill,
            cli_args=cli_args,
        )
        result = _result_row(
            family_entry=family_entry,
            checkpoint_path=checkpoint_path,
            checkpoint_source=checkpoint_source,
            correction_root_dir=correction_root_dir,
            improved_dill=improved_dill,
            classification_run_dir=classification_run_dir,
            classification_metrics=classification_metrics,
            classification_source=classification_source,
        )
        results.append(result)
        print(
            "  "
            f"test_accuracy={result['classification_test_accuracy']:.4f} "
            f"test_loss={result['classification_test_loss']:.4f}"
        )

    ranking = sorted(
        results,
        key=lambda row: (
            row["classification_test_accuracy"],
            -row["classification_test_loss"],
            row["correction_validation_corrected_mse"],
        ),
    )
    summary = {
        "study_dir": str(cli_args.study_dir),
        "real_dill": str(cli_args.real_dill),
        "simulated_dill": str(cli_args.simulated_dill),
        "classification_settings": {
            "start_channel": cli_args.start_channel,
            "end_channel": cli_args.end_channel,
            "image_size": cli_args.image_size,
            "signal_mode": cli_args.signal_mode,
            "classification_backbone": cli_args.classification_backbone,
            "classification_batch_size": cli_args.classification_batch_size,
            "classification_epochs": cli_args.classification_epochs,
            "classification_lr": cli_args.classification_lr,
            "classification_weight_decay": cli_args.classification_weight_decay,
            "classification_patience": cli_args.classification_patience,
            "classification_balance_mode": cli_args.classification_balance_mode,
            "classification_max_per_class": cli_args.classification_max_per_class,
            "seed": cli_args.seed,
        },
        "ranking_criterion": (
            "lower classification_test_accuracy is better; ties break on higher classification_test_loss, "
            "then lower correction_validation_corrected_mse"
        ),
        "model_family_results": results,
        "ranked_by_classification_difficulty": ranking,
    }
    output_path = cli_args.study_dir / cli_args.output_name
    save_json(output_path, summary)
    print(f"Summary written to: {output_path}")


if __name__ == "__main__":
    main()
