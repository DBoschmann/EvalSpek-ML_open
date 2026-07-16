from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import optuna

from classification.data import PreparedClassificationDataset
from classification.models import is_torchvision_resnet18_available
from classification.training import (
    DEFAULT_REAL_DILL,
    DEFAULT_SIMULATED_DILL,
    DEFAULT_STUDIES_DIR,
    TrainingConfig,
    TrialPrunedSignal,
    build_run_dir,
    config_to_dict,
    save_json,
    train_classifier,
    train_classifier_on_prepared_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run an Optuna study for GADF/GASF/MTF-based real-vs-simulated classification."
    )
    parser.add_argument(
        "--classification-dill",
        type=Path,
        default=None,
        help="Optional combined classification payload with classes 0=real and 1=improved_simulated.",
    )
    parser.add_argument("--real-dill", type=Path, default=DEFAULT_REAL_DILL)
    parser.add_argument(
        "--simulated-dill",
        type=Path,
        nargs="+",
        default=[DEFAULT_SIMULATED_DILL],
        help="One or more simulated dill files. Default uses paired simulated-real spectra.",
    )
    parser.add_argument("--study-name", type=str, default="real_vs_simulated_gadf")
    parser.add_argument("--studies-root", type=Path, default=DEFAULT_STUDIES_DIR)
    parser.add_argument("--storage", type=str, default=None, help="Optuna storage URI. Defaults to sqlite in studies-root.")
    parser.add_argument("--n-trials", type=int, default=10)
    parser.add_argument(
        "--target-total-trials",
        type=int,
        default=None,
        help="Resume until the study reaches this total Optuna trial count instead of always adding --n-trials more.",
    )
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--signal-mode", choices=["counts", "normalized", "log_normalized"], default="log_normalized")
    parser.add_argument(
        "--representation-mode",
        choices=["gadf_gasf_mtf", "gadf_only_repeated", "raw_signal_1d"],
        default="gadf_gasf_mtf",
    )
    parser.add_argument("--start-channel", type=int, default=120)
    parser.add_argument("--end-channel", type=int, default=12000)
    parser.add_argument("--balance-mode", choices=["undersample", "none"], default="undersample")
    parser.add_argument("--max-per-class", type=int, default=None)
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument(
        "--fixed-split-manifest",
        type=Path,
        default=None,
        help="Optional classification split manifest. When provided, all trials reuse the exact same train/val/test split.",
    )
    parser.add_argument(
        "--backbone-space",
        choices=["auto_only", "torchvision_only", "custom_only", "spectrum_1d_only", "mixed"],
        default="auto_only",
        help="Search space for classifier backbones.",
    )
    parser.add_argument("--smoke", action="store_true", help="Run a tiny study configuration for a quick end-to-end check.")
    parser.add_argument(
        "--retrain-best",
        action="store_true",
        help="After optimization, retrain the best trial with checkpoint saving enabled.",
    )
    parser.add_argument(
        "--disable-stop-on-perfect-test",
        action="store_true",
        help="Keep the study running even if a trial classifies the entire test split without errors.",
    )
    return parser.parse_args()


def suggest_backbone(trial: optuna.Trial, backbone_space: str) -> str:
    if backbone_space == "auto_only":
        return "auto"
    if backbone_space == "torchvision_only":
        return "torchvision_resnet18"
    if backbone_space == "custom_only":
        return "custom_resnet18_like"
    if backbone_space == "spectrum_1d_only":
        return "spectrum_cnn_1d"
    if not is_torchvision_resnet18_available():
        return "custom_resnet18_like"
    return trial.suggest_categorical(
        "backbone",
        ["torchvision_resnet18", "custom_resnet18_like"],
    )


def default_backbone(backbone_space: str) -> str:
    if backbone_space == "torchvision_only":
        return "torchvision_resnet18"
    if backbone_space == "custom_only":
        return "custom_resnet18_like"
    if backbone_space == "spectrum_1d_only":
        return "spectrum_cnn_1d"
    if backbone_space == "mixed" and not is_torchvision_resnet18_available():
        return "custom_resnet18_like"
    return "auto"


def count_target_trials(study: optuna.Study) -> int:
    target_states = {optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED}
    return sum(1 for trial in study.trials if trial.state in target_states)


def build_trial_config(cli_args: argparse.Namespace, trial: optuna.Trial, trial_run_dir: Path) -> TrainingConfig:
    backbone = suggest_backbone(trial, cli_args.backbone_space)
    image_size = trial.suggest_categorical("image_size", [48, 64, 96])
    batch_size = trial.suggest_categorical("batch_size", [8, 16, 32])
    epochs = trial.suggest_int("epochs", 4, 12)
    patience = trial.suggest_int("patience", 2, 5)
    lr = trial.suggest_float("lr", 1e-4, 3e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-2, log=True)

    base_channels = 32
    if backbone == "custom_resnet18_like":
        base_channels = trial.suggest_categorical("base_channels", [16, 24, 32])

    config = TrainingConfig(
        classification_dill=cli_args.classification_dill,
        real_dill=cli_args.real_dill,
        simulated_dill=cli_args.simulated_dill,
        signal_mode=cli_args.signal_mode,
        representation_mode=cli_args.representation_mode,
        start_channel=cli_args.start_channel,
        end_channel=cli_args.end_channel,
        image_size=image_size,
        balance_mode=cli_args.balance_mode,
        max_per_class=cli_args.max_per_class,
        batch_size=batch_size,
        epochs=epochs,
        lr=lr,
        weight_decay=weight_decay,
        val_fraction=cli_args.val_fraction,
        test_fraction=cli_args.test_fraction,
        seed=cli_args.seed,
        num_workers=cli_args.num_workers,
        base_channels=base_channels,
        backbone=backbone,
        patience=patience,
        run_name=trial_run_dir.name,
        output_root=trial_run_dir.parent,
        fixed_split_manifest=cli_args.fixed_split_manifest,
        smoke=cli_args.smoke,
        save_checkpoints=False,
    )
    if cli_args.smoke:
        config.max_per_class = 8 if config.max_per_class is None else min(config.max_per_class, 8)
        config.image_size = min(config.image_size, 32)
        config.batch_size = min(config.batch_size, 4)
        config.epochs = min(config.epochs, 1)
        config.patience = min(config.patience, 1)
    return config


def study_storage_uri(cli_args: argparse.Namespace, study_dir: Path) -> str:
    if cli_args.storage:
        return cli_args.storage
    return f"sqlite:///{(study_dir / 'study.db').resolve()}"


def has_perfect_test_classification(metrics_payload: dict[str, object]) -> bool:
    test_metrics = metrics_payload["test"]["metrics"]
    confusion_matrix = test_metrics.get("confusion_matrix")
    if confusion_matrix is None:
        return False
    if test_metrics.get("accuracy") != 1.0:
        return False
    try:
        tn, fp = confusion_matrix[0]
        fn, tp = confusion_matrix[1]
    except (TypeError, ValueError, IndexError):
        return False
    return int(fp) == 0 and int(fn) == 0


def run_study(
    cli_args: argparse.Namespace,
    *,
    dataset_builder: Callable[[TrainingConfig], PreparedClassificationDataset] | None = None,
) -> None:
    study_dir = cli_args.studies_root / cli_args.study_name
    trials_dir = study_dir / "trials"
    study_dir.mkdir(parents=True, exist_ok=True)
    trials_dir.mkdir(parents=True, exist_ok=True)

    storage = study_storage_uri(cli_args, study_dir)
    sampler = optuna.samplers.TPESampler(seed=cli_args.seed)
    pruner = optuna.pruners.MedianPruner(n_startup_trials=2, n_warmup_steps=2)
    study = optuna.create_study(
        study_name=cli_args.study_name,
        storage=storage,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    study_config_payload = {
        "study_name": cli_args.study_name,
        "storage": storage,
        "n_trials": cli_args.n_trials,
        "target_total_trials": cli_args.target_total_trials,
        "timeout": cli_args.timeout,
        "seed": cli_args.seed,
        "classification_dill": str(cli_args.classification_dill) if cli_args.classification_dill is not None else None,
        "real_dill": str(cli_args.real_dill),
        "simulated_dill": [str(path) for path in cli_args.simulated_dill],
        "signal_mode": cli_args.signal_mode,
        "representation_mode": cli_args.representation_mode,
        "start_channel": cli_args.start_channel,
        "end_channel": cli_args.end_channel,
        "balance_mode": cli_args.balance_mode,
        "max_per_class": cli_args.max_per_class,
        "val_fraction": cli_args.val_fraction,
        "test_fraction": cli_args.test_fraction,
        "fixed_split_manifest": str(cli_args.fixed_split_manifest) if cli_args.fixed_split_manifest is not None else None,
        "backbone_space": cli_args.backbone_space,
        "smoke": cli_args.smoke,
        "stop_on_perfect_test": not cli_args.disable_stop_on_perfect_test,
        "dataset_builder": "provided" if dataset_builder is not None else None,
    }
    save_json(study_dir / "study_config.json", study_config_payload)

    def objective(trial: optuna.Trial) -> float:
        trial_run_dir = trials_dir / f"trial_{trial.number:04d}"
        trial_run_dir.mkdir(parents=True, exist_ok=True)
        config = build_trial_config(cli_args, trial, trial_run_dir).normalized()
        save_json(trial_run_dir / "trial_config.json", config_to_dict(config))
        try:
            if dataset_builder is None:
                artifacts = train_classifier(config, run_dir=trial_run_dir, trial=trial)
            else:
                artifacts = train_classifier_on_prepared_dataset(
                    config,
                    dataset_builder(config),
                    run_dir=trial_run_dir,
                    trial=trial,
                )
        except TrialPrunedSignal as exc:
            trial.set_user_attr("run_dir", str(trial_run_dir))
            trial.set_user_attr("status_reason", str(exc))
            raise optuna.TrialPruned(str(exc)) from exc

        metrics_payload = artifacts.to_metrics_payload()
        trial.set_user_attr("run_dir", str(trial_run_dir))
        trial.set_user_attr("best_epoch", artifacts.best_epoch)
        trial.set_user_attr("validation_accuracy", artifacts.validation.metrics["accuracy"])
        trial.set_user_attr("test_accuracy", artifacts.test.metrics["accuracy"])
        save_json(trial_run_dir / "trial_summary.json", metrics_payload)
        if not cli_args.disable_stop_on_perfect_test and has_perfect_test_classification(metrics_payload):
            trial.set_user_attr("stop_reason", "perfect_test_classification")
            study.set_user_attr("stop_reason", "perfect_test_classification")
            study.set_user_attr("stop_trial_number", trial.number)
            print(
                "Stopping Optuna study after trial "
                f"{trial.number}: test split classified without any errors."
            )
            study.stop()
        return artifacts.best_val_accuracy

    remaining_trials = cli_args.n_trials
    if cli_args.target_total_trials is not None:
        completed_trials = count_target_trials(study)
        remaining_trials = max(0, int(cli_args.target_total_trials) - completed_trials)
        print(
            f"Resuming classification study to total_trials={cli_args.target_total_trials}. "
            f"counted={completed_trials} total_records={len(study.trials)} remaining={remaining_trials}"
        )
    if remaining_trials > 0:
        study.optimize(objective, n_trials=remaining_trials, timeout=cli_args.timeout)
    else:
        print("Classification study already reached the requested total trial count; skipping optimization.")

    trials_payload: list[dict[str, object]] = []
    for trial in study.trials:
        trials_payload.append(
            {
                "number": trial.number,
                "state": trial.state.name,
                "value": trial.value,
                "params": trial.params,
                "user_attrs": trial.user_attrs,
            }
        )

    best_payload = {
        "best_trial_number": study.best_trial.number,
        "best_value": study.best_value,
        "best_params": study.best_trial.params,
        "best_user_attrs": study.best_trial.user_attrs,
    }
    save_json(study_dir / "trials_summary.json", {"trials": trials_payload})
    save_json(study_dir / "best_trial.json", best_payload)

    print(f"Study directory: {study_dir}")
    print(f"Best trial: {study.best_trial.number}")
    print(f"Best validation accuracy: {study.best_value:.4f}")
    print(f"Best params: {study.best_trial.params}")

    if cli_args.retrain_best:
        best_run_dir = build_run_dir(study_dir, f"best_retrain_trial_{study.best_trial.number:04d}", prefix="best_retrain")
        retrain_config = TrainingConfig(
            classification_dill=cli_args.classification_dill,
            real_dill=cli_args.real_dill,
            simulated_dill=cli_args.simulated_dill,
            signal_mode=cli_args.signal_mode,
            representation_mode=cli_args.representation_mode,
            start_channel=cli_args.start_channel,
            end_channel=cli_args.end_channel,
            image_size=study.best_trial.params.get("image_size", 64),
            balance_mode=cli_args.balance_mode,
            max_per_class=cli_args.max_per_class,
            batch_size=study.best_trial.params.get("batch_size", 16),
            epochs=study.best_trial.params.get("epochs", 8),
            lr=study.best_trial.params.get("lr", 3e-4),
            weight_decay=study.best_trial.params.get("weight_decay", 1e-4),
            val_fraction=cli_args.val_fraction,
            test_fraction=cli_args.test_fraction,
            seed=cli_args.seed,
            num_workers=cli_args.num_workers,
            base_channels=study.best_trial.params.get("base_channels", 32),
            backbone=study.best_trial.params.get("backbone", default_backbone(cli_args.backbone_space)),
            patience=study.best_trial.params.get("patience", 4),
            run_name=best_run_dir.name,
            output_root=best_run_dir.parent,
            fixed_split_manifest=cli_args.fixed_split_manifest,
            smoke=cli_args.smoke,
            save_checkpoints=True,
        )
        if dataset_builder is None:
            artifacts = train_classifier(retrain_config, run_dir=best_run_dir)
        else:
            artifacts = train_classifier_on_prepared_dataset(
                retrain_config,
                dataset_builder(retrain_config),
                run_dir=best_run_dir,
            )
        save_json(best_run_dir / "retrain_summary.json", artifacts.to_metrics_payload())
        print(f"Retrained best trial into: {best_run_dir}")


def main() -> None:
    run_study(parse_args())


if __name__ == "__main__":
    main()
