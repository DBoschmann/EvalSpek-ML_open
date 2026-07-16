from __future__ import annotations

import argparse
import json
import os
import shutil
import signal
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
from data_generation.data import load_dill_payload, load_pair_bundle, load_spectrum_collection, save_dill_payload
from data_generation.models import available_model_types
from data_generation.training import (
    TrainingConfig,
    compact_delta_metrics_payload,
    config_to_dict,
    prune_detailed_delta_artifacts,
    save_json,
    train_delta_model,
)
from data_generation.visualization import write_run_visualizations
from paper_pipeline.resource_checks import require_resource_preflight
from regression.data.dataset_registry import DatasetRegistry
from regression.data.exporters import (
    export_improved_simulated_spectra,
    export_real_spectra,
    export_simulated_spectra,
)


DEFAULT_CHANNEL_START = 100
DEFAULT_CHANNEL_STOP = 12800
DEFAULT_CLASSIFICATION_END_CHANNEL = DEFAULT_CHANNEL_STOP + 1
DEFAULT_REAL_DILL = Path("data/dills/spectra_list.dill")
DEFAULT_PAIR_DILL = Path("data/dills/real_sim_pairs.dill")
DEFAULT_SIMULATED_ROOT_DILL = Path("data/dills/data_sim_root.dill")
DEFAULT_SIMULATED_V2_DILL = Path("data/dills/data_sim_v2.dill")
DEFAULT_PIPELINE_ROOT = Path("data/paper_pipeline_runs")
DEFAULT_REGRESSION_STUDIES_ROOT = Path("data/checkpoints/regression_v2")


@dataclass
class DeltaTrialCandidate:
    model_type: str
    study_dir: Path
    trial_number: int
    objective_value: float
    trial_config_path: Path
    trial_summary_path: Path


@dataclass
class CandidateEvaluation:
    candidate_dir: Path
    delta_candidate: DeltaTrialCandidate
    checkpoint_path: Path
    improved_root_dill: Path
    improved_pair_simulated_dill: Path
    next_pair_dill: Path
    classification_data_dill: Path
    classification_study_dir: Path
    classification_best_trial: int
    classification_best_validation_accuracy: float
    classification_best_test_accuracy: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the complete paper pipeline.")
    parser.add_argument("--pipeline-name", type=str, default="paper_pipeline_ch100_12800")
    parser.add_argument("--pipeline-root", type=Path, default=DEFAULT_PIPELINE_ROOT)
    parser.add_argument("--real-dill", type=Path, default=DEFAULT_REAL_DILL)
    parser.add_argument("--pair-dill", type=Path, default=DEFAULT_PAIR_DILL)
    parser.add_argument("--simulated-root-dill", type=Path, default=DEFAULT_SIMULATED_ROOT_DILL)
    parser.add_argument("--simulated-v2-dill", type=Path, default=DEFAULT_SIMULATED_V2_DILL)
    parser.add_argument("--channel-start", type=int, default=DEFAULT_CHANNEL_START)
    parser.add_argument("--channel-stop", type=int, default=DEFAULT_CHANNEL_STOP)
    parser.add_argument("--delta-trials-per-algorithm", type=int, default=5)
    parser.add_argument("--classification-trials", type=int, default=10)
    parser.add_argument("--regression-trials", type=int, default=25)
    parser.add_argument("--classification-threshold", type=float, default=0.80)
    parser.add_argument(
        "--classification-decision-split",
        choices=["validation", "test"],
        default="validation",
        help="Split used to select correction candidates and apply the discriminator threshold.",
    )
    parser.add_argument(
        "--allow-classification-test-early-stop",
        action="store_true",
        help="Allow classifier Optuna to stop early when the test split is perfectly classified.",
    )
    parser.add_argument("--max-iterations", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--reset-studies", action="store_true", help="Stop running jobs and clear existing study folders before starting.")
    parser.add_argument(
        "--resume-existing",
        action="store_true",
        help="Continue an incomplete pipeline run from its existing pipeline_manifest.json.",
    )
    parser.add_argument(
        "--artifact-retention",
        choices=["minimal", "full"],
        default="minimal",
        help="minimal keeps checkpoints, configs, metrics, manifests, and selected dills; full keeps every intermediate payload.",
    )
    parser.add_argument(
        "--min-free-disk-gb",
        type=float,
        default=10.0,
        help="Fail before starting unless output disks have at least this much free space in GiB.",
    )
    parser.add_argument(
        "--min-available-ram-gb",
        type=float,
        default=4.0,
        help="Fail before starting unless system RAM has at least this much available in GiB.",
    )
    parser.add_argument("--skip-regression", action="store_true", help="Run only the iterative delta/classification loop.")
    return parser.parse_args()


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def run_python(args: list[str], *, cwd: Path = PROJECT_ROOT) -> None:
    subprocess.run([sys.executable, *args], cwd=cwd, check=True)


def stop_active_calculations() -> list[int]:
    matches: list[int] = []
    current_pid = os.getpid()
    ps_output = subprocess.check_output(["ps", "-eo", "pid=,cmd="], text=True, cwd=PROJECT_ROOT)
    patterns = (
        "regression/optuna/round_robin_studies.py",
        "data_generation/optuna_study.py",
        "classification/optuna_study.py",
        "data_generation/train_delta.py",
        "paper_pipeline/run_paper_pipeline.py",
    )
    for line in ps_output.splitlines():
        line = line.strip()
        if not line:
            continue
        pid_text, cmd = line.split(" ", 1)
        pid = int(pid_text)
        if pid == current_pid:
            continue
        if any(pattern in cmd for pattern in patterns):
            try:
                os.kill(pid, signal.SIGTERM)
                matches.append(pid)
            except ProcessLookupError:
                continue
    return matches


def clear_previous_studies() -> list[str]:
    removed: list[str] = []
    patterns = [
        Path("data/checkpoints/regression_v2"),
        Path("data_generation/studies"),
        Path("classification/studies"),
    ]
    for root in patterns:
        if not root.exists():
            continue
        for child in sorted(root.iterdir()):
            if root == Path("data/checkpoints/regression_v2") and not child.name.startswith("studies_"):
                continue
            if child.is_dir():
                shutil.rmtree(child)
                removed.append(str(child))
    return removed


def build_data_loader_summary(
    *,
    real_dill: Path,
    pair_dill: Path,
    simulated_root_dill: Path,
    channel_start: int,
    channel_stop: int,
) -> dict[str, object]:
    counts_length = channel_stop - channel_start + 1
    real_spectra = load_spectrum_collection(real_dill)
    simulated_spectra = load_spectrum_collection(simulated_root_dill)
    pair_bundle = load_pair_bundle(
        pair_dill,
        counts_length=counts_length,
        channel_start=channel_start,
        channel_stop=channel_stop,
    )
    return {
        "channel_start": channel_start,
        "channel_stop": channel_stop,
        "channel_count": counts_length,
        "real_dill": str(real_dill),
        "pair_dill": str(pair_dill),
        "simulated_root_dill": str(simulated_root_dill),
        "real_samples": len(real_spectra),
        "pair_samples": len(pair_bundle),
        "simulated_samples": len(simulated_spectra),
    }


def run_delta_studies_for_iteration(
    *,
    pair_dill: Path,
    iteration_dir: Path,
    n_trials: int,
    channel_start: int,
    channel_stop: int,
    seed: int,
    resume_existing: bool,
    skip_visualizations: bool,
) -> Path:
    studies_root = iteration_dir / "delta_studies"
    studies_root.mkdir(parents=True, exist_ok=True)
    failures: list[dict[str, object]] = []
    for model_type in available_model_types():
        study_name = f"iter_{iteration_dir.name}__{model_type}"
        study_dir = studies_root / study_name
        if resume_existing and (study_dir / "trials_summary.json").exists():
            continue
        command = [
            "data_generation/optuna_study.py",
            "--pair-dill",
            str(pair_dill),
            "--study-name",
            study_name,
            "--studies-root",
            str(studies_root),
            "--n-trials",
            str(n_trials),
            "--channel-start",
            str(channel_start),
            "--channel-stop",
            str(channel_stop),
            "--loss-name",
            "mse",
            "--fixed-model-type",
            model_type,
            "--seed",
            str(seed),
        ]
        if resume_existing:
            command.extend(["--target-total-trials", str(n_trials)])
        if skip_visualizations:
            command.append("--skip-visualizations")
        try:
            run_python(command)
        except subprocess.CalledProcessError as exc:
            failures.append(
                {
                    "model_type": model_type,
                    "study_name": study_name,
                    "returncode": exc.returncode,
                    "command": exc.cmd,
                }
            )
    write_json(iteration_dir / "delta_study_failures.json", {"failures": failures})
    return studies_root


def collect_top_delta_candidates(studies_root: Path, *, top_k: int = 2) -> list[DeltaTrialCandidate]:
    candidates: list[DeltaTrialCandidate] = []
    for study_dir in sorted(path for path in studies_root.iterdir() if path.is_dir()):
        trials_summary_path = study_dir / "trials_summary.json"
        if not trials_summary_path.exists():
            continue
        payload = json.loads(trials_summary_path.read_text(encoding="utf-8"))
        for row in payload.get("trials", []):
            if row.get("state") != "COMPLETE" or row.get("value") is None:
                continue
            trial_number = int(row["number"])
            trial_dir = study_dir / "trials" / f"trial_{trial_number:04d}"
            trial_config_path = trial_dir / "trial_config.json"
            trial_summary_path = trial_dir / "trial_summary.json"
            if not trial_config_path.exists() or not trial_summary_path.exists():
                continue
            config_payload = json.loads(trial_config_path.read_text(encoding="utf-8"))
            candidates.append(
                DeltaTrialCandidate(
                    model_type=str(config_payload["model_type"]),
                    study_dir=study_dir,
                    trial_number=trial_number,
                    objective_value=float(row["value"]),
                    trial_config_path=trial_config_path,
                    trial_summary_path=trial_summary_path,
                )
            )
    return sorted(candidates, key=lambda item: item.objective_value)[:top_k]


def load_delta_training_config_from_trial(
    trial_config_path: Path,
    *,
    run_name: str,
    output_root: Path,
) -> TrainingConfig:
    payload = json.loads(trial_config_path.read_text(encoding="utf-8"))
    return TrainingConfig(
        pair_dill=Path(str(payload["pair_dill"])),
        counts_length=int(payload["counts_length"]),
        channel_start=int(payload.get("channel_start", 0)),
        channel_stop=int(payload.get("channel_stop", int(payload["counts_length"]) - 1)),
        max_pairs=payload.get("max_pairs"),
        model_type=str(payload["model_type"]),
        hidden_dim=int(payload["hidden_dim"]),
        latent_dim=int(payload["latent_dim"]),
        conditioning_mode=str(payload.get("conditioning_mode", "none")),
        input_scaling_mode=str(payload.get("input_scaling_mode", "log1p")),
        beta_kl=float(payload.get("beta_kl", 1e-3)),
        diffusion_steps=int(payload.get("diffusion_steps", 32)),
        diffusion_beta_schedule=str(payload.get("diffusion_beta_schedule", "linear")),
        diffusion_target_scale_mode=str(payload.get("diffusion_target_scale_mode", "none")),
        batch_size=int(payload["batch_size"]),
        epochs=int(payload["epochs"]),
        lr=float(payload["lr"]),
        weight_decay=float(payload["weight_decay"]),
        loss_name=str(payload.get("loss_name", "mse")),
        smoothness_lambda=float(payload.get("smoothness_lambda", 0.0)),
        val_fraction=float(payload["val_fraction"]),
        test_fraction=float(payload["test_fraction"]),
        seed=int(payload.get("seed", 42)),
        num_workers=int(payload.get("num_workers", 0)),
        patience=int(payload.get("patience", 20)),
        test_eval_interval=int(payload.get("test_eval_interval", 10)),
        run_name=run_name,
        output_root=output_root,
        save_checkpoints=True,
        smoke=bool(payload.get("smoke", False)),
    )


def retrain_delta_candidate(
    candidate: DeltaTrialCandidate,
    *,
    candidate_dir: Path,
    write_visualizations: bool = True,
) -> Path:
    retrain_dir = candidate_dir / "delta_retrain"
    config = load_delta_training_config_from_trial(
        candidate.trial_config_path,
        run_name=retrain_dir.name,
        output_root=retrain_dir.parent,
    )
    artifacts = train_delta_model(config, run_dir=retrain_dir)
    if write_visualizations:
        write_run_visualizations(artifacts)
    metrics_payload = artifacts.to_metrics_payload()
    if not write_visualizations:
        metrics_payload = compact_delta_metrics_payload(metrics_payload)
        save_json(retrain_dir / "metrics.json", metrics_payload)
        removed = prune_detailed_delta_artifacts(retrain_dir)
        if removed:
            save_json(retrain_dir / "minimal_artifacts_cleanup.json", {"removed": removed})
    save_json(retrain_dir / "retrain_summary.json", metrics_payload)
    if artifacts.checkpoint_path is None:
        raise RuntimeError(f"No checkpoint produced for {candidate.study_dir.name} trial {candidate.trial_number}.")
    return artifacts.checkpoint_path


def rebuild_pair_mapping_with_improved_simulated(
    *,
    base_pair_dill: Path,
    improved_simulated_dill: Path,
    output_path: Path,
) -> Path:
    payload = load_dill_payload(base_pair_dill)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected pair mapping dict in {base_pair_dill}, got {type(payload)!r}")
    improved_spectra = load_spectrum_collection(improved_simulated_dill)
    improved_by_name = {
        str(getattr(spec, "name", getattr(spec, "_name", ""))): spec
        for spec in improved_spectra
    }
    updated: dict[str, tuple[Any, Any]] = {}
    for pair_id, (real_spec, sim_spec) in payload.items():
        sim_name = str(getattr(sim_spec, "name", getattr(sim_spec, "_name", f"{pair_id}sim")))
        if sim_name not in improved_by_name:
            raise KeyError(f"Improved simulated spectrum '{sim_name}' missing for pair '{pair_id}'.")
        updated[str(pair_id)] = (real_spec, improved_by_name[sim_name])
    return save_dill_payload(output_path, updated)


def extract_simulated_spectra_from_pair_dill(
    *,
    pair_dill: Path,
    output_path: Path,
) -> Path:
    payload = load_dill_payload(pair_dill)
    if not isinstance(payload, dict):
        raise TypeError(f"Expected pair mapping dict in {pair_dill}, got {type(payload)!r}")
    simulated_spectra = [sim_spec for _, sim_spec in payload.values()]
    return save_dill_payload(output_path, simulated_spectra)


def run_classification_study_for_candidate(
    *,
    classification_data_dill: Path,
    studies_root: Path,
    study_name: str,
    n_trials: int,
    channel_start: int,
    channel_stop: int,
    seed: int,
    disable_test_early_stop: bool,
) -> Path:
    studies_root.mkdir(parents=True, exist_ok=True)
    command = [
        "classification/optuna_study.py",
        "--classification-dill",
        str(classification_data_dill),
        "--study-name",
        study_name,
        "--studies-root",
        str(studies_root),
        "--n-trials",
        str(n_trials),
        "--seed",
        str(seed),
        "--start-channel",
        str(channel_start),
        "--end-channel",
        str(channel_stop + 1),
        "--backbone-space",
        "mixed",
    ]
    if disable_test_early_stop:
        command.append("--disable-stop-on-perfect-test")
    run_python(
        command
    )
    return studies_root / study_name


def read_best_classification_metrics(study_dir: Path) -> tuple[int, float, float]:
    best_payload = json.loads((study_dir / "best_trial.json").read_text(encoding="utf-8"))
    trials_payload = json.loads((study_dir / "trials_summary.json").read_text(encoding="utf-8"))
    best_trial_number = int(best_payload["best_trial_number"])
    best_validation_accuracy = float(best_payload["best_value"])
    best_test_accuracy = 0.0
    for row in trials_payload.get("trials", []):
        if int(row["number"]) != best_trial_number:
            continue
        best_test_accuracy = float(row.get("user_attrs", {}).get("test_accuracy", 0.0))
        break
    return best_trial_number, best_validation_accuracy, best_test_accuracy


def classification_decision_accuracy(evaluation: CandidateEvaluation, decision_split: str) -> float:
    if decision_split == "validation":
        return evaluation.classification_best_validation_accuracy
    if decision_split == "test":
        return evaluation.classification_best_test_accuracy
    raise ValueError(f"Unsupported classification decision split '{decision_split}'.")


def candidate_manifest_payload(item: CandidateEvaluation) -> dict[str, object]:
    return {
        "model_type": item.delta_candidate.model_type,
        "delta_trial_number": item.delta_candidate.trial_number,
        "delta_objective_value": item.delta_candidate.objective_value,
        "checkpoint_path": str(item.checkpoint_path),
        "improved_root_dill": str(item.improved_root_dill),
        "improved_pair_simulated_dill": str(item.improved_pair_simulated_dill),
        "next_pair_dill": str(item.next_pair_dill),
        "classification_study_dir": str(item.classification_study_dir),
        "classification_best_trial": item.classification_best_trial,
        "classification_best_validation_accuracy": item.classification_best_validation_accuracy,
        "classification_best_test_accuracy": item.classification_best_test_accuracy,
    }


def require_candidate_payload_fields(payload: dict[str, Any]) -> None:
    required = [
        "model_type",
        "delta_trial_number",
        "checkpoint_path",
        "improved_root_dill",
        "next_pair_dill",
        "classification_best_validation_accuracy",
        "classification_best_test_accuracy",
    ]
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"Candidate payload is missing required fields: {', '.join(missing)}")


def selected_candidate_payload_from_iteration(iteration_payload: dict[str, Any]) -> dict[str, Any]:
    candidates = iteration_payload.get("candidates")
    if not isinstance(candidates, list):
        raise ValueError("Pipeline manifest iteration is missing a candidates list.")
    selected_model_type = str(iteration_payload.get("selected_candidate_model_type"))
    try:
        selected_trial_number = int(iteration_payload["selected_candidate_trial_number"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Pipeline manifest iteration is missing selected_candidate_trial_number.") from exc
    for row in candidates:
        if not isinstance(row, dict):
            continue
        try:
            trial_number = int(row["delta_trial_number"])
        except (KeyError, TypeError, ValueError):
            continue
        if str(row.get("model_type")) == selected_model_type and trial_number == selected_trial_number:
            require_candidate_payload_fields(row)
            return row
    raise ValueError(
        "Pipeline manifest selected candidate does not match any candidate row: "
        f"{selected_model_type} trial {selected_trial_number}."
    )


def classification_decision_accuracy_from_payload(payload: dict[str, Any], decision_split: str) -> float:
    if decision_split == "validation":
        return float(payload["classification_best_validation_accuracy"])
    if decision_split == "test":
        return float(payload["classification_best_test_accuracy"])
    raise ValueError(f"Unsupported classification decision split '{decision_split}'.")


def ensure_max_iteration_stop_fields(
    manifest: dict[str, Any],
    *,
    max_iterations: int,
) -> bool:
    if manifest.get("stop_reason"):
        return False
    manifest["stop_reason"] = "max_iterations_reached"
    manifest["stop_iteration"] = max_iterations
    return True


def validate_completed_iterations(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    iterations = manifest.get("iterations", [])
    if not isinstance(iterations, list):
        raise ValueError("Pipeline manifest field 'iterations' must be a list.")
    for expected_iteration, iteration_payload in enumerate(iterations, start=1):
        if not isinstance(iteration_payload, dict):
            raise ValueError(f"Pipeline manifest iteration {expected_iteration} is not an object.")
        try:
            iteration_number = int(iteration_payload["iteration"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Pipeline manifest iteration {expected_iteration} is missing its iteration number.") from exc
        if iteration_number != expected_iteration:
            raise ValueError(
                "Pipeline manifest iterations must be contiguous from 1; "
                f"expected {expected_iteration}, got {iteration_number}."
            )
        selected_candidate_payload_from_iteration(iteration_payload)
    return iterations


def load_resume_manifest(manifest_path: Path) -> dict[str, Any]:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Cannot resume because {manifest_path} does not exist.")
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected {manifest_path} to contain a JSON object.")
    return payload


def is_max_iteration_extension(
    manifest: dict[str, Any],
    *,
    completed_iterations: list[dict[str, Any]],
    requested_max_iterations: int,
) -> bool:
    if not manifest.get("finished_at_utc"):
        return False
    if manifest.get("stop_reason") != "max_iterations_reached":
        return False
    return requested_max_iterations > len(completed_iterations)


def clear_terminal_manifest_fields_for_extension(manifest: dict[str, Any]) -> dict[str, Any]:
    cleared: dict[str, Any] = {}
    for key in (
        "finished_at_utc",
        "stop_reason",
        "stop_iteration",
        "stop_classification_decision_split",
        "stop_classification_decision_accuracy",
        "final_candidate",
        "regression_exports",
        "regression_study_root",
    ):
        if key in manifest:
            cleared[key] = manifest.pop(key)
    return cleared


def validate_resume_manifest(
    manifest: dict[str, Any],
    *,
    args: argparse.Namespace,
    data_loader_summary: dict[str, object],
) -> list[dict[str, Any]]:
    mismatches: list[str] = []
    iterations = validate_completed_iterations(manifest)
    extending_finished_max_iterations = is_max_iteration_extension(
        manifest,
        completed_iterations=iterations,
        requested_max_iterations=args.max_iterations,
    )
    if manifest.get("finished_at_utc") and not extending_finished_max_iterations:
        raise RuntimeError(
            "Pipeline run is already finished. Use a larger --max-iterations only when the "
            "previous run stopped with stop_reason='max_iterations_reached'."
        )

    scalar_checks = {
        "pipeline_name": args.pipeline_name,
        "channel_start": args.channel_start,
        "channel_stop": args.channel_stop,
        "channel_count": args.channel_stop - args.channel_start + 1,
        "classification_decision_split": args.classification_decision_split,
        "classification_threshold": args.classification_threshold,
        "delta_trials_per_algorithm": args.delta_trials_per_algorithm,
        "classification_trials": args.classification_trials,
        "regression_trials": args.regression_trials,
        "max_iterations": args.max_iterations,
        "seed": args.seed,
        "skip_regression": args.skip_regression,
        "artifact_retention": args.artifact_retention,
    }
    for key, expected in scalar_checks.items():
        if key in manifest and manifest.get(key) != expected:
            if (
                key == "max_iterations"
                and extending_finished_max_iterations
                and isinstance(manifest.get(key), int)
                and int(manifest[key]) < args.max_iterations
            ):
                continue
            mismatches.append(f"{key}: existing={manifest.get(key)!r} current={expected!r}")

    paths = manifest.get("paths")
    if not isinstance(paths, dict):
        raise ValueError("Pipeline manifest field 'paths' must be an object.")
    path_checks = {
        "real_dill": str(args.real_dill),
        "pair_dill": str(args.pair_dill),
        "simulated_root_dill": str(args.simulated_root_dill),
        "simulated_v2_dill": str(args.simulated_v2_dill),
        "pipeline_root": str(args.pipeline_root / args.pipeline_name),
    }
    for key, expected in path_checks.items():
        if paths.get(key) != expected:
            mismatches.append(f"paths.{key}: existing={paths.get(key)!r} current={expected!r}")

    existing_data_summary = manifest.get("data_loader_summary")
    if existing_data_summary is not None and existing_data_summary != data_loader_summary:
        mismatches.append("data_loader_summary differs from the current dill inputs/window")

    if mismatches:
        raise ValueError("Cannot resume pipeline with different settings. " + "; ".join(mismatches))
    return iterations


def require_existing_path(path: Path, *, label: str) -> None:
    if not path.exists():
        raise FileNotFoundError(f"Cannot resume because {label} is missing: {path}")


def path_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    total = 0
    for child in path.rglob("*"):
        if child.is_file():
            total += child.stat().st_size
    return total


def remove_artifact(path: Path, *, reason: str) -> dict[str, object] | None:
    if not path.exists():
        return None
    size_bytes = path_size_bytes(path)
    artifact_type = "directory" if path.is_dir() else "file"
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()
    return {
        "path": str(path),
        "artifact_type": artifact_type,
        "size_bytes": size_bytes,
        "reason": reason,
    }


def cleanup_iteration_artifacts(
    evaluations: list[CandidateEvaluation],
    *,
    selected: CandidateEvaluation,
    retention_policy: str,
) -> list[dict[str, object]]:
    if retention_policy == "full":
        return []
    if retention_policy != "minimal":
        raise ValueError(f"Unsupported artifact retention policy '{retention_policy}'.")

    selected_key = (selected.delta_candidate.model_type, selected.delta_candidate.trial_number)
    protected_paths = {
        selected.checkpoint_path.resolve(),
        selected.improved_root_dill.resolve(),
        selected.next_pair_dill.resolve(),
    }
    records: list[dict[str, object]] = []
    seen: set[Path] = set()

    def maybe_remove(path: Path, *, reason: str) -> None:
        resolved = path.resolve()
        if resolved in seen or resolved in protected_paths:
            return
        seen.add(resolved)
        record = remove_artifact(path, reason=reason)
        if record is not None:
            records.append(record)

    for evaluation in evaluations:
        is_selected = (
            evaluation.delta_candidate.model_type,
            evaluation.delta_candidate.trial_number,
        ) == selected_key
        maybe_remove(
            evaluation.classification_data_dill,
            reason="derived classifier input dill; reproducible from real dill plus improved simulated dill",
        )
        maybe_remove(
            evaluation.candidate_dir / "current_pair_simulated.dill",
            reason="transient pair-simulated correction input; reproducible from current pair dill",
        )
        maybe_remove(
            evaluation.improved_pair_simulated_dill,
            reason="derived pair-simulated correction payload; selected runs retain next_pair_dill instead",
        )
        maybe_remove(
            evaluation.candidate_dir / "delta_retrain" / "figures",
            reason="diagnostic figures are regenerable and are not required for result reproduction",
        )
        if is_selected:
            continue
        maybe_remove(
            evaluation.checkpoint_path,
            reason="discarded candidate checkpoint after selection",
        )
        maybe_remove(
            evaluation.improved_root_dill,
            reason="discarded candidate corrected root dill after selection",
        )
        maybe_remove(
            evaluation.next_pair_dill,
            reason="discarded candidate next-pair dill after selection",
        )
    return records


def evaluate_delta_candidate(
    *,
    candidate: DeltaTrialCandidate,
    iteration_dir: Path,
    candidate_index: int,
    current_pair_dill: Path,
    current_simulated_root_dill: Path,
    real_dill: Path,
    classification_trials: int,
    channel_start: int,
    channel_stop: int,
    seed: int,
    disable_classification_test_early_stop: bool,
    write_delta_visualizations: bool,
) -> CandidateEvaluation:
    candidate_dir = iteration_dir / f"candidate_{candidate_index:02d}__{candidate.model_type}__trial_{candidate.trial_number:04d}"
    candidate_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_path = retrain_delta_candidate(
        candidate,
        candidate_dir=candidate_dir,
        write_visualizations=write_delta_visualizations,
    )

    correction_output_dir = candidate_dir / "corrected_root"
    pair_simulated_input_dill = extract_simulated_spectra_from_pair_dill(
        pair_dill=current_pair_dill,
        output_path=candidate_dir / "current_pair_simulated.dill",
    )
    correction_summary = apply_checkpoint_to_dills(
        checkpoint_path,
        [current_simulated_root_dill, pair_simulated_input_dill],
        output_dir=correction_output_dir,
        output_name_tag=f"trial_{candidate.trial_number:04d}",
    )
    correction_outputs = {
        str(row["input_dill"]): Path(str(row["output_dill"]))
        for row in correction_summary["outputs"]
    }
    improved_root_dill = correction_outputs[str(current_simulated_root_dill)]
    improved_pair_simulated_dill = correction_outputs[str(pair_simulated_input_dill)]

    classification_data_dill = candidate_dir / "classification_data.dill"
    save_classification_data_dill(
        classification_data_dill,
        real_spectra=load_spectrum_collection(real_dill),
        simulated_spectra=load_spectrum_collection(improved_root_dill),
        metadata={
            "source": "paper_pipeline",
            "candidate_model_type": candidate.model_type,
            "candidate_trial_number": candidate.trial_number,
            "base_simulated_dill": str(current_simulated_root_dill),
            "improved_simulated_dill": str(improved_root_dill),
            "channel_start": channel_start,
            "channel_stop": channel_stop,
        },
    )

    classification_studies_root = candidate_dir / "classification_studies"
    classification_study_name = f"{candidate_dir.name}__classification"
    classification_study_dir = run_classification_study_for_candidate(
        classification_data_dill=classification_data_dill,
        studies_root=classification_studies_root,
        study_name=classification_study_name,
        n_trials=classification_trials,
        channel_start=channel_start,
        channel_stop=channel_stop,
        seed=seed,
        disable_test_early_stop=disable_classification_test_early_stop,
    )
    best_trial_number, best_validation_accuracy, best_test_accuracy = read_best_classification_metrics(classification_study_dir)

    next_pair_dill = rebuild_pair_mapping_with_improved_simulated(
        base_pair_dill=current_pair_dill,
        improved_simulated_dill=improved_pair_simulated_dill,
        output_path=candidate_dir / "improved_pairs.dill",
    )

    result = CandidateEvaluation(
        candidate_dir=candidate_dir,
        delta_candidate=candidate,
        checkpoint_path=checkpoint_path,
        improved_root_dill=improved_root_dill,
        improved_pair_simulated_dill=improved_pair_simulated_dill,
        next_pair_dill=next_pair_dill,
        classification_data_dill=classification_data_dill,
        classification_study_dir=classification_study_dir,
        classification_best_trial=best_trial_number,
        classification_best_validation_accuracy=best_validation_accuracy,
        classification_best_test_accuracy=best_test_accuracy,
    )
    write_json(
        candidate_dir / "candidate_summary.json",
        {
            "delta_candidate": {
                "model_type": candidate.model_type,
                "study_dir": str(candidate.study_dir),
                "trial_number": candidate.trial_number,
                "objective_value": candidate.objective_value,
            },
            "checkpoint_path": str(checkpoint_path),
            "improved_root_dill": str(improved_root_dill),
            "improved_pair_simulated_dill": str(improved_pair_simulated_dill),
            "next_pair_dill": str(next_pair_dill),
            "classification_data_dill": str(classification_data_dill),
            "classification_study_dir": str(classification_study_dir),
            "classification_best_trial": best_trial_number,
            "classification_best_validation_accuracy": best_validation_accuracy,
            "classification_best_test_accuracy": best_test_accuracy,
        },
    )
    return result


def export_final_regression_datasets(
    *,
    real_dill: Path,
    simulated_v2_dill: Path,
    improved_simulated_v2_dill: Path,
) -> dict[str, str]:
    registry = DatasetRegistry()
    real_dir = export_real_spectra(real_dill, dataset_name="real_main", registry=registry)
    simulated_dir = export_simulated_spectra(simulated_v2_dill, dataset_name="simulated_v2", registry=registry)
    improved_dir = export_improved_simulated_spectra(
        improved_simulated_v2_dill,
        dataset_name="improved_simulated_v2",
        registry=registry,
    )
    return {
        "real_main": str(real_dir),
        "simulated_v2": str(simulated_dir),
        "improved_simulated_v2": str(improved_dir),
        "registry_path": str(registry.registry_path),
    }


def existing_final_correction_output(
    *,
    summary_path: Path,
    checkpoint_path: Path,
    simulated_v2_dill: Path,
    output_name_tag: str,
) -> Path | None:
    if not summary_path.exists():
        return None
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected {summary_path} to contain a JSON object.")
    if payload.get("checkpoint") != str(checkpoint_path):
        return None
    if payload.get("output_name_tag") != output_name_tag:
        return None
    outputs = payload.get("outputs")
    if not isinstance(outputs, list) or len(outputs) != 1:
        return None
    output_row = outputs[0]
    if not isinstance(output_row, dict):
        return None
    if output_row.get("input_dill") != str(simulated_v2_dill):
        return None
    output_dill = Path(str(output_row.get("output_dill")))
    if not output_dill.exists():
        return None
    return output_dill


def regression_exports_are_complete(payload: object) -> bool:
    if not isinstance(payload, dict):
        return False
    required_keys = ("real_main", "simulated_v2", "improved_simulated_v2", "registry_path")
    for key in required_keys:
        value = payload.get(key)
        if not isinstance(value, str) or not Path(value).exists():
            return False
    return True


def run_regression_study(
    *,
    studies_root: Path,
    n_trials: int,
    channel_start: int,
    channel_stop: int,
) -> None:
    run_python(
        [
            "regression/optuna/round_robin_studies.py",
            "--studies-root",
            str(studies_root),
            "--n-trials",
            str(n_trials),
            "--target-total-trials",
            str(n_trials),
            "--channel-start",
            str(channel_start),
            "--channel-stop",
            str(channel_stop),
            "--pretrain-epochs",
            "50",
            "--finetune-epochs",
            "200",
            "--pruner-startup-trials",
            "10",
            "--pruner-warmup-steps",
            "50",
            "--pruner-interval-steps",
            "5",
            "--pruner-min-trials",
            "5",
            "--min-finetune-epochs-before-prune",
            "50",
            "--min-finetune-epochs-before-early-stop",
            "50",
        ]
    )


def main() -> None:
    args = parse_args()
    if args.resume_existing and args.reset_studies:
        raise ValueError("--resume-existing cannot be combined with --reset-studies.")
    pipeline_root = args.pipeline_root / args.pipeline_name
    regression_study_root = DEFAULT_REGRESSION_STUDIES_ROOT / f"{args.pipeline_name}__regression"
    preflight_paths = {"pipeline_root": pipeline_root}
    if not args.skip_regression:
        preflight_paths["regression_study_root"] = regression_study_root
    resource_preflight = require_resource_preflight(
        output_paths=preflight_paths,
        min_free_disk_gb=args.min_free_disk_gb,
        min_available_ram_gb=args.min_available_ram_gb,
    )
    pipeline_root.mkdir(parents=True, exist_ok=True)
    manifest_path = pipeline_root / "pipeline_manifest.json"
    write_json(pipeline_root / "resource_preflight.json", resource_preflight)

    if args.reset_studies:
        reset_summary = {
            "stopped_pids": stop_active_calculations(),
            "removed_study_dirs": clear_previous_studies(),
        }
        write_json(pipeline_root / "reset_summary.json", reset_summary)

    data_loader_summary = build_data_loader_summary(
        real_dill=args.real_dill,
        pair_dill=args.pair_dill,
        simulated_root_dill=args.simulated_root_dill,
        channel_start=args.channel_start,
        channel_stop=args.channel_stop,
    )

    if args.resume_existing:
        manifest = load_resume_manifest(manifest_path)
        completed_iterations = validate_resume_manifest(
            manifest,
            args=args,
            data_loader_summary=data_loader_summary,
        )
        resource_preflights = manifest.setdefault("resource_preflights", [])
        if not isinstance(resource_preflights, list):
            raise ValueError("Pipeline manifest field 'resource_preflights' must be a list when present.")
        resource_preflights.append(resource_preflight)
        resume_events = manifest.setdefault("resume_events", [])
        if not isinstance(resume_events, list):
            raise ValueError("Pipeline manifest field 'resume_events' must be a list when present.")
        start_iteration = len(completed_iterations) + 1
        chosen_candidate_payload: dict[str, Any] | None = None
        current_pair_dill = args.pair_dill
        current_simulated_root_dill = args.simulated_root_dill
        if completed_iterations:
            chosen_candidate_payload = selected_candidate_payload_from_iteration(completed_iterations[-1])
            current_pair_dill = Path(str(chosen_candidate_payload["next_pair_dill"]))
            current_simulated_root_dill = Path(str(chosen_candidate_payload["improved_root_dill"]))
            require_existing_path(current_pair_dill, label="selected next pair dill")
            require_existing_path(current_simulated_root_dill, label="selected improved simulated root dill")
        terminal_extension_fields: dict[str, Any] = {}
        if is_max_iteration_extension(
            manifest,
            completed_iterations=completed_iterations,
            requested_max_iterations=args.max_iterations,
        ):
            terminal_extension_fields = clear_terminal_manifest_fields_for_extension(manifest)
            manifest["max_iterations"] = args.max_iterations
        elif manifest.get("stop_reason"):
            start_iteration = args.max_iterations + 1
        resume_events.append(
            {
                "resumed_at_utc": datetime.now(UTC).isoformat(),
                "completed_iterations": len(completed_iterations),
                "next_iteration": start_iteration if start_iteration <= args.max_iterations else None,
                "resource_preflight_status": resource_preflight["status"],
                "extended_from_terminal_max_iterations": bool(terminal_extension_fields),
                "cleared_terminal_fields": sorted(terminal_extension_fields),
            }
        )
        write_json(manifest_path, manifest)
    else:
        manifest = {
            "pipeline_name": args.pipeline_name,
            "started_at_utc": datetime.now(UTC).isoformat(),
            "channel_start": args.channel_start,
            "channel_stop": args.channel_stop,
            "channel_count": args.channel_stop - args.channel_start + 1,
            "delta_trials_per_algorithm": args.delta_trials_per_algorithm,
            "classification_trials": args.classification_trials,
            "regression_trials": args.regression_trials,
            "max_iterations": args.max_iterations,
            "seed": args.seed,
            "skip_regression": args.skip_regression,
            "artifact_retention": args.artifact_retention,
            "classification_decision_split": args.classification_decision_split,
            "classification_threshold": args.classification_threshold,
            "resource_preflight": resource_preflight,
            "resource_preflights": [resource_preflight],
            "clean_test_policy": (
                "Correction-loop candidate selection and discriminator stopping use the configured "
                "classification_decision_split. Use validation for clean test separation; final test metrics "
                "are recorded for end-of-run reporting."
            ),
            "paths": {
                "real_dill": str(args.real_dill),
                "pair_dill": str(args.pair_dill),
                "simulated_root_dill": str(args.simulated_root_dill),
                "simulated_v2_dill": str(args.simulated_v2_dill),
                "pipeline_root": str(pipeline_root),
            },
            "reset": reset_summary if args.reset_studies else {},
            "iterations": [],
        }
        manifest["data_loader_summary"] = data_loader_summary
        write_json(pipeline_root / "data_loader_summary.json", data_loader_summary)
        start_iteration = 1
        current_pair_dill = args.pair_dill
        current_simulated_root_dill = args.simulated_root_dill
        chosen_candidate_payload = None

    for iteration_index in range(start_iteration, args.max_iterations + 1):
        iteration_dir = pipeline_root / f"iteration_{iteration_index:02d}"
        iteration_dir.mkdir(parents=True, exist_ok=True)
        delta_studies_root = run_delta_studies_for_iteration(
            pair_dill=current_pair_dill,
            iteration_dir=iteration_dir,
            n_trials=args.delta_trials_per_algorithm,
            channel_start=args.channel_start,
            channel_stop=args.channel_stop,
            seed=args.seed + iteration_index - 1,
            resume_existing=args.resume_existing,
            skip_visualizations=args.artifact_retention == "minimal",
        )
        top_candidates = collect_top_delta_candidates(delta_studies_root, top_k=2)
        if not top_candidates:
            raise RuntimeError(f"No completed delta trials found in {delta_studies_root}.")

        evaluated: list[CandidateEvaluation] = []
        for candidate_index, candidate in enumerate(top_candidates, start=1):
            evaluated.append(
                evaluate_delta_candidate(
                    candidate=candidate,
                    iteration_dir=iteration_dir,
                    candidate_index=candidate_index,
                    current_pair_dill=current_pair_dill,
                    current_simulated_root_dill=current_simulated_root_dill,
                    real_dill=args.real_dill,
                    classification_trials=args.classification_trials,
                    channel_start=args.channel_start,
                    channel_stop=args.channel_stop,
                    seed=args.seed + iteration_index - 1,
                    disable_classification_test_early_stop=not args.allow_classification_test_early_stop,
                    write_delta_visualizations=args.artifact_retention == "full",
                )
            )

        candidate_payloads = [candidate_manifest_payload(item) for item in evaluated]
        best_iteration_candidate = min(
            evaluated,
            key=lambda item: classification_decision_accuracy(item, args.classification_decision_split),
        )
        selected_decision_accuracy = classification_decision_accuracy(
            best_iteration_candidate,
            args.classification_decision_split,
        )
        cleanup_records = cleanup_iteration_artifacts(
            evaluated,
            selected=best_iteration_candidate,
            retention_policy=args.artifact_retention,
        )
        manifest["iterations"].append(
            {
                "iteration": iteration_index,
                "delta_studies_root": str(delta_studies_root),
                "candidates": candidate_payloads,
                "artifact_retention": args.artifact_retention,
                "artifact_cleanup": cleanup_records,
                "selected_candidate_model_type": best_iteration_candidate.delta_candidate.model_type,
                "selected_candidate_trial_number": best_iteration_candidate.delta_candidate.trial_number,
                "classification_decision_split": args.classification_decision_split,
                "selected_candidate_classification_decision_accuracy": selected_decision_accuracy,
                "selected_candidate_classification_best_validation_accuracy": best_iteration_candidate.classification_best_validation_accuracy,
                "selected_candidate_classification_best_test_accuracy": best_iteration_candidate.classification_best_test_accuracy,
            }
        )
        write_json(pipeline_root / "pipeline_manifest.json", manifest)

        chosen_candidate_payload = candidate_manifest_payload(best_iteration_candidate)
        if selected_decision_accuracy < args.classification_threshold:
            manifest["stop_reason"] = "classification_threshold_reached"
            manifest["stop_iteration"] = iteration_index
            manifest["stop_classification_decision_split"] = args.classification_decision_split
            manifest["stop_classification_decision_accuracy"] = selected_decision_accuracy
            break

        current_pair_dill = best_iteration_candidate.next_pair_dill
        current_simulated_root_dill = best_iteration_candidate.improved_root_dill
    else:
        if ensure_max_iteration_stop_fields(manifest, max_iterations=args.max_iterations):
            write_json(manifest_path, manifest)

    if start_iteration > args.max_iterations:
        if ensure_max_iteration_stop_fields(manifest, max_iterations=args.max_iterations):
            write_json(manifest_path, manifest)

    if chosen_candidate_payload is None:
        raise RuntimeError("Pipeline completed without a selected candidate.")

    final_dir = pipeline_root / "final"
    final_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(str(chosen_candidate_payload["checkpoint_path"]))
    require_existing_path(checkpoint_path, label="selected checkpoint")
    final_output_tag = f"trial_{int(chosen_candidate_payload['delta_trial_number']):04d}"
    final_output_dir = final_dir / "improved_simulated_v2"
    improved_simulated_v2_dill = existing_final_correction_output(
        summary_path=final_output_dir / "correction_summary.json",
        checkpoint_path=checkpoint_path,
        simulated_v2_dill=args.simulated_v2_dill,
        output_name_tag=final_output_tag,
    )
    if improved_simulated_v2_dill is None:
        correction_summary = apply_checkpoint_to_dills(
            checkpoint_path,
            [args.simulated_v2_dill],
            output_dir=final_output_dir,
            output_name_tag=final_output_tag,
        )
        improved_simulated_v2_dill = Path(str(correction_summary["outputs"][0]["output_dill"]))
    manifest["final_candidate"] = {
        "model_type": str(chosen_candidate_payload["model_type"]),
        "delta_trial_number": int(chosen_candidate_payload["delta_trial_number"]),
        "checkpoint_path": str(checkpoint_path),
        "classification_decision_split": args.classification_decision_split,
        "classification_decision_accuracy": classification_decision_accuracy_from_payload(
            chosen_candidate_payload,
            args.classification_decision_split,
        ),
        "classification_best_validation_accuracy": float(chosen_candidate_payload["classification_best_validation_accuracy"]),
        "classification_best_test_accuracy": float(chosen_candidate_payload["classification_best_test_accuracy"]),
        "improved_root_dill": str(chosen_candidate_payload["improved_root_dill"]),
        "improved_simulated_v2_dill": str(improved_simulated_v2_dill),
        "simulated_v2_origin": str(args.simulated_v2_dill),
        "simulated_v2_raw_directory_note": "data/dills/data_sim_v2.dill is treated as the dill representation of data/raw/simulated_spectra_v2.",
    }
    write_json(manifest_path, manifest)

    if not regression_exports_are_complete(manifest.get("regression_exports")):
        regression_exports = export_final_regression_datasets(
            real_dill=args.real_dill,
            simulated_v2_dill=args.simulated_v2_dill,
            improved_simulated_v2_dill=improved_simulated_v2_dill,
        )
        manifest["regression_exports"] = regression_exports
        write_json(manifest_path, manifest)

    if not args.skip_regression:
        manifest["regression_study_root"] = str(regression_study_root)
        manifest["regression_status"] = "in_progress"
        write_json(manifest_path, manifest)
        run_regression_study(
            studies_root=regression_study_root,
            n_trials=args.regression_trials,
            channel_start=args.channel_start,
            channel_stop=args.channel_stop,
        )
        manifest["regression_study_root"] = str(regression_study_root)
        manifest["regression_status"] = "completed"

    manifest["finished_at_utc"] = datetime.now(UTC).isoformat()
    write_json(manifest_path, manifest)
    print(f"Pipeline root: {pipeline_root}")
    print(f"Selected improvement model: {chosen_candidate_payload['model_type']}")
    print(
        f"Selected classification {args.classification_decision_split} accuracy: "
        f"{classification_decision_accuracy_from_payload(chosen_candidate_payload, args.classification_decision_split):.4f}"
    )
    print(
        "Selected classification best test accuracy for final reporting: "
        f"{float(chosen_candidate_payload['classification_best_test_accuracy']):.4f}"
    )
    print(f"Improved simulated_v2 dill: {improved_simulated_v2_dill}")


if __name__ == "__main__":
    main()
