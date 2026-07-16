#!/usr/bin/env python

from __future__ import annotations

import argparse
import contextlib
import csv
import json
import re
import shutil
import subprocess
import sys
import traceback
import zipfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from classification.data import (
    build_real_vs_simulated_dataset,
    build_real_vs_simulated_dataset_from_spectra,
    save_classification_data_dill,
    stratified_split_indices,
)
from classification.optuna_study import run_study as run_classification_study
from classification.training import write_fixed_split_manifest
from data_generation.apply_correction import apply_checkpoint_to_dills, correct_spectrum_collection
from data_generation.data import load_spectrum_collection
from data_generation.models import available_model_types
from paper_pipeline.run_paper_pipeline import (
    DeltaTrialCandidate,
    collect_top_delta_candidates,
    export_final_regression_datasets,
    extract_simulated_spectra_from_pair_dill,
    read_best_classification_metrics,
    rebuild_pair_mapping_with_improved_simulated,
    retrain_delta_candidate,
)
from regression.data.dataset_registry import DatasetRegistry
from regression.data.dataset_specs import DatasetSpec


DEFAULT_CHANNEL_START = 100
DEFAULT_CHANNEL_STOP = 12800
DEFAULT_CLASSIFICATION_END_CHANNEL = DEFAULT_CHANNEL_STOP + 1
DEFAULT_REAL_DILL = Path("data/dills/spectra_list.dill")
DEFAULT_PAIR_DILL = Path("data/dills/real_sim_pairs.dill")
DEFAULT_SIMULATED_ROOT_DILL = Path("data/dills/data_sim_root.dill")
DEFAULT_SIMULATED_V2_DILL = Path("data/dills/data_sim_v2.dill")
DEFAULT_RUNS_ROOT = Path("data/full_pipeline_runs")


class _TeeTextIO:
    def __init__(self, *streams: object):
        self.streams = streams
        primary = streams[0] if streams else None
        self.encoding = getattr(primary, "encoding", "utf-8")

    def write(self, text: str) -> int:
        for stream in self.streams:
            stream.write(text)
            flush = getattr(stream, "flush", None)
            if flush is not None:
                flush()
        return len(text)

    def flush(self) -> None:
        for stream in self.streams:
            flush = getattr(stream, "flush", None)
            if flush is not None:
                flush()

    def isatty(self) -> bool:
        return any(bool(getattr(stream, "isatty", lambda: False)()) for stream in self.streams)


@contextlib.contextmanager
def tee_console_output(log_path: Path) -> object:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    stdout = sys.stdout
    stderr = sys.stderr
    with log_path.open("a", encoding="utf-8") as log_handle:
        sys.stdout = _TeeTextIO(stdout, log_handle)
        sys.stderr = _TeeTextIO(stderr, log_handle)
        start_time = datetime.now(UTC).isoformat()
        print(f"[{start_time}] Starting {' '.join(sys.argv)}")
        try:
            yield
            finish_time = datetime.now(UTC).isoformat()
            print(f"[{finish_time}] Finished successfully")
        except Exception:
            error_time = datetime.now(UTC).isoformat()
            print(f"[{error_time}] Exiting with an exception", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)
            raise
        finally:
            sys.stdout.flush()
            sys.stderr.flush()
            sys.stdout = stdout
            sys.stderr = stderr


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a resumable end-to-end delta/classification/regression pipeline.")
    parser.add_argument("--version", type=str, default=None, help="Run version label. When omitted, the script prompts.")
    parser.add_argument("--runs-root", type=Path, default=DEFAULT_RUNS_ROOT)
    parser.add_argument("--real-dill", type=Path, default=DEFAULT_REAL_DILL)
    parser.add_argument("--pair-dill", type=Path, default=DEFAULT_PAIR_DILL)
    parser.add_argument("--simulated-root-dill", type=Path, default=DEFAULT_SIMULATED_ROOT_DILL)
    parser.add_argument("--simulated-v2-dill", type=Path, default=DEFAULT_SIMULATED_V2_DILL)
    parser.add_argument("--channel-start", type=int, default=DEFAULT_CHANNEL_START)
    parser.add_argument("--channel-stop", type=int, default=DEFAULT_CHANNEL_STOP)
    parser.add_argument("--delta-trials-per-architecture", type=int, default=5)
    parser.add_argument(
        "--model-types",
        nargs="+",
        choices=list(available_model_types()),
        default=None,
        help=(
            "Optional correction architecture whitelist. "
            "When omitted, all available correction architectures are evaluated."
        ),
    )
    parser.add_argument("--top-k-predictors", type=int, default=5)
    parser.add_argument("--classification-trials", type=int, default=5)
    parser.add_argument("--classification-threshold", type=float, default=0.80)
    parser.add_argument("--max-iterations", type=int, default=10)
    parser.add_argument("--regression-trials", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--keep-delta-study-checkpoints",
        action="store_true",
        help="Keep per-trial delta-study best_model.pt files after ranking. Default deletes them to save space.",
    )
    parser.add_argument(
        "--keep-nonselected-retrain-checkpoints",
        action="store_true",
        help="Keep retrained checkpoints for candidates that were not selected in their iteration.",
    )
    parser.add_argument(
        "--write-selected-classification-dill",
        action="store_true",
        help="Write selected-candidate classification_data.dill compatibility payloads. Default skips them.",
    )
    parser.add_argument(
        "--selected-dill-retention",
        type=int,
        default=0,
        help="Keep dill payload sets for only the latest N selected iterations. Use 0 to keep all selected dills.",
    )
    parser.add_argument(
        "--skip-regression",
        action="store_true",
        help="Stop after final correction/export metadata and skip regression dataset export plus regression studies.",
    )
    return parser.parse_args()


def prompt_for_version(version: str | None) -> str:
    if version is not None and version.strip():
        return version.strip()
    entered = input("Pipeline version number: ").strip()
    if not entered:
        raise ValueError("Version number is required.")
    return entered


def slugify_version(version: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", version.strip()).strip("._")
    if not slug:
        raise ValueError(f"Version '{version}' does not produce a usable directory name.")
    return slug


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")


def run_python(args: list[str]) -> None:
    subprocess.run([sys.executable, *args], cwd=PROJECT_ROOT, check=True)


def state_config(args: argparse.Namespace, *, version_label: str, version_slug: str) -> dict[str, Any]:
    config = {
        "version_label": version_label,
        "version_slug": version_slug,
        "channel_start": int(args.channel_start),
        "channel_stop": int(args.channel_stop),
        "delta_trials_per_architecture": int(args.delta_trials_per_architecture),
        "top_k_predictors": int(args.top_k_predictors),
        "classification_trials": int(args.classification_trials),
        "classification_threshold": float(args.classification_threshold),
        "max_iterations": int(args.max_iterations),
        "regression_trials": int(args.regression_trials),
        "seed": int(args.seed),
        "real_dill": str(args.real_dill),
        "pair_dill": str(args.pair_dill),
        "simulated_root_dill": str(args.simulated_root_dill),
        "simulated_v2_dill": str(args.simulated_v2_dill),
        "cleanup_delta_study_checkpoints": not bool(args.keep_delta_study_checkpoints),
        "cleanup_nonselected_retrain_checkpoints": not bool(args.keep_nonselected_retrain_checkpoints),
        "write_selected_classification_dill": bool(args.write_selected_classification_dill),
        "selected_dill_retention": int(args.selected_dill_retention),
        "skip_regression": bool(args.skip_regression),
    }
    if args.model_types is not None:
        config["model_types"] = list(args.model_types)
    return config


def load_or_initialize_state(state_path: Path, *, config: dict[str, Any], run_root: Path) -> dict[str, Any]:
    if state_path.exists():
        state = read_json(state_path)
        existing_config = state.get("config")
        if existing_config != config:
            raise ValueError(
                f"Existing run state at {state_path} was created with a different configuration.\n"
                f"existing={json.dumps(existing_config, sort_keys=True)}\n"
                f"current={json.dumps(config, sort_keys=True)}"
            )
        state.setdefault("iterations", [])
        state.setdefault("shared", {})
        state.setdefault("paths", {"run_root": str(run_root), "state_path": str(state_path)})
        return state

    state = {
        "version_label": config["version_label"],
        "version_slug": config["version_slug"],
        "started_at_utc": datetime.now(UTC).isoformat(),
        "status": "running",
        "config": config,
        "paths": {
            "run_root": str(run_root),
            "state_path": str(state_path),
        },
        "shared": {},
        "iterations": [],
    }
    write_json(state_path, state)
    return state


def save_state(state_path: Path, state: dict[str, Any]) -> None:
    write_json(state_path, state)


def ensure_iteration_record(
    state: dict[str, Any],
    *,
    iteration_index: int,
    iteration_dir: Path,
    input_pair_dill: Path,
    input_simulated_root_dill: Path,
) -> dict[str, Any]:
    for row in state["iterations"]:
        if int(row["iteration"]) == iteration_index:
            row["iteration_dir"] = str(iteration_dir)
            row["input_pair_dill"] = str(input_pair_dill)
            row["input_simulated_root_dill"] = str(input_simulated_root_dill)
            return row
    record = {
        "iteration": iteration_index,
        "iteration_dir": str(iteration_dir),
        "input_pair_dill": str(input_pair_dill),
        "input_simulated_root_dill": str(input_simulated_root_dill),
        "top_candidates": [],
        "candidate_evaluations": [],
    }
    state["iterations"].append(record)
    state["iterations"].sort(key=lambda item: int(item["iteration"]))
    return record


def ensure_fixed_classification_split_manifest(
    args: argparse.Namespace,
    state: dict[str, Any],
    *,
    run_root: Path,
    state_path: Path,
) -> Path:
    existing = state.get("shared", {}).get("classification_fixed_split_manifest")
    if isinstance(existing, str) and Path(existing).exists():
        return Path(existing)

    shared_dir = run_root / "shared"
    shared_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = shared_dir / "classification_fixed_splits.json"

    dataset = build_real_vs_simulated_dataset(
        real_dill=args.real_dill,
        simulated_dills=[args.simulated_root_dill],
        signal_mode="log_normalized",
        start_channel=args.channel_start,
        end_channel=args.channel_stop + 1,
        image_size=64,
        balance_mode="undersample",
        max_per_class=None,
        seed=args.seed,
    )
    train_indices, val_indices, test_indices = stratified_split_indices(
        dataset.labels,
        test_fraction=0.2,
        val_fraction=0.1,
        seed=args.seed,
    )
    write_fixed_split_manifest(
        manifest_path,
        dataset,
        train_indices,
        val_indices,
        test_indices,
        metadata={
            "source": "run_complete_pipeline",
            "real_dill": str(args.real_dill),
            "simulated_dill": str(args.simulated_root_dill),
            "seed": int(args.seed),
            "channel_start": int(args.channel_start),
            "channel_stop": int(args.channel_stop),
            "channel_stop_exclusive": int(args.channel_stop + 1),
        },
    )
    state["shared"]["classification_fixed_split_manifest"] = str(manifest_path)
    state["shared"]["classification_split_counts"] = {
        "dataset_size": int(dataset.labels.shape[0]),
        "train": int(train_indices.shape[0]),
        "val": int(val_indices.shape[0]),
        "test": int(test_indices.shape[0]),
    }
    save_state(state_path, state)
    return manifest_path


def run_delta_studies_for_iteration(
    args: argparse.Namespace,
    *,
    pair_dill: Path,
    iteration_dir: Path,
    seed: int,
) -> Path:
    studies_root = iteration_dir / "delta_studies"
    studies_root.mkdir(parents=True, exist_ok=True)
    model_types = tuple(args.model_types) if args.model_types is not None else available_model_types()
    for model_type in model_types:
        study_name = f"iter_{iteration_dir.name}__{model_type}"
        print(f"[iteration {iteration_dir.name}] delta study: {model_type}")
        run_python(
            [
                "data_generation/optuna_study.py",
                "--pair-dill",
                str(pair_dill),
                "--study-name",
                study_name,
                "--studies-root",
                str(studies_root),
                "--n-trials",
                str(args.delta_trials_per_architecture),
                "--target-total-trials",
                str(args.delta_trials_per_architecture),
                "--channel-start",
                str(args.channel_start),
                "--channel-stop",
                str(args.channel_stop),
                "--loss-name",
                "mse",
                "--fixed-model-type",
                model_type,
                "--seed",
                str(seed),
            ]
        )
    return studies_root


def candidate_dir_name(candidate_index: int, candidate: DeltaTrialCandidate) -> str:
    return f"candidate_{candidate_index:02d}__{candidate.model_type}__trial_{candidate.trial_number:04d}"


def delta_candidate_to_payload(candidate_index: int, candidate: DeltaTrialCandidate) -> dict[str, Any]:
    return {
        "candidate_rank": int(candidate_index),
        "model_type": candidate.model_type,
        "study_dir": str(candidate.study_dir),
        "trial_number": int(candidate.trial_number),
        "objective_value": float(candidate.objective_value),
        "trial_config_path": str(candidate.trial_config_path),
        "trial_summary_path": str(candidate.trial_summary_path),
    }


def existing_retrain_checkpoint(candidate_dir: Path) -> Path | None:
    retrain_dir = candidate_dir / "delta_retrain"
    summary_path = retrain_dir / "retrain_summary.json"
    if summary_path.exists():
        payload = read_json(summary_path)
        checkpoint_value = payload.get("checkpoint_path")
        if isinstance(checkpoint_value, str) and Path(checkpoint_value).exists():
            return Path(checkpoint_value)
    checkpoint_path = retrain_dir / "best_model.pt"
    if checkpoint_path.exists():
        return checkpoint_path
    return None


def ensure_retrained_checkpoint(candidate: DeltaTrialCandidate, *, candidate_dir: Path) -> Path:
    checkpoint_path = existing_retrain_checkpoint(candidate_dir)
    if checkpoint_path is not None:
        return checkpoint_path
    return retrain_delta_candidate(candidate, candidate_dir=candidate_dir)


def cleanup_manifest_path(run_root: Path) -> Path:
    return run_root / "cleanup_manifest.tsv"


def delete_paths_with_manifest(
    paths: list[Path],
    *,
    manifest_path: Path,
    reason: str,
) -> dict[str, Any]:
    rows: list[tuple[int, Path]] = []
    for path in paths:
        if path.exists() and path.is_file():
            rows.append((path.stat().st_size, path))
    if not rows:
        return {"deleted_count": 0, "deleted_bytes": 0, "manifest_path": str(manifest_path)}

    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    write_header = not manifest_path.exists()
    timestamp = datetime.now(UTC).isoformat()
    with manifest_path.open("a", encoding="utf-8") as handle:
        if write_header:
            handle.write("timestamp_utc\treason\tbytes\tpath\n")
        for size, path in rows:
            handle.write(f"{timestamp}\t{reason}\t{size}\t{path}\n")

    for _, path in rows:
        path.unlink()

    deleted_bytes = sum(size for size, _ in rows)
    return {
        "deleted_count": len(rows),
        "deleted_bytes": int(deleted_bytes),
        "deleted_gib": float(deleted_bytes / 1024**3),
        "manifest_path": str(manifest_path),
    }


def delete_delta_study_checkpoints(delta_studies_root: Path, *, run_root: Path) -> dict[str, Any]:
    checkpoint_paths = sorted(delta_studies_root.glob("*/trials/trial_*/best_model.pt"))
    return delete_paths_with_manifest(
        checkpoint_paths,
        manifest_path=cleanup_manifest_path(run_root),
        reason=f"delta_study_trial_checkpoints:{delta_studies_root}",
    )


def _payload_path_exists(payload: dict[str, Any], key: str) -> bool:
    value = payload.get(key)
    return isinstance(value, str) and Path(value).exists()


def candidate_summary_complete(payload: dict[str, Any]) -> bool:
    if not _payload_path_exists(payload, "checkpoint_path") and not bool(
        payload.get("checkpoint_deleted_after_screening", False)
    ):
        return False
    if not _payload_path_exists(payload, "classification_study_dir"):
        return False
    if not (Path(str(payload["classification_study_dir"])) / "best_trial.json").exists():
        return False
    required_metrics = [
        "classification_best_trial",
        "classification_best_validation_accuracy",
        "classification_best_test_accuracy",
    ]
    return all(key in payload for key in required_metrics)


def selected_candidate_payload_complete(payload: dict[str, Any]) -> bool:
    if not candidate_summary_complete(payload):
        return False
    if not _payload_path_exists(payload, "checkpoint_path"):
        return False
    required_paths = [
        "improved_root_dill",
        "improved_pair_simulated_dill",
        "next_pair_dill",
    ]
    if bool(payload.get("write_selected_classification_dill", True)):
        required_paths.append("classification_data_dill")
    return all(_payload_path_exists(payload, key) for key in required_paths)


def read_correction_output(summary_path: Path, input_dill: Path) -> Path | None:
    if not summary_path.exists():
        return None
    correction_summary = read_json(summary_path)
    for row in correction_summary.get("outputs", []):
        if str(row.get("input_dill")) == str(input_dill):
            output_dill = Path(str(row.get("output_dill")))
            if output_dill.exists():
                return output_dill
    return None


def ensure_selected_corrected_dills(
    checkpoint_path: Path,
    *,
    root_simulated_dill: Path,
    pair_simulated_dill: Path,
    output_dir: Path,
) -> tuple[Path, Path]:
    summary_path = output_dir / "correction_summary.json"
    existing_root = read_correction_output(summary_path, root_simulated_dill)
    existing_pair = read_correction_output(summary_path, pair_simulated_dill)
    if existing_root is not None and existing_pair is not None:
        return existing_root, existing_pair

    correction_summary = apply_checkpoint_to_dills(
        checkpoint_path,
        [root_simulated_dill, pair_simulated_dill],
        output_dir=output_dir,
    )
    correction_outputs = {
        str(row["input_dill"]): Path(str(row["output_dill"]))
        for row in correction_summary["outputs"]
    }
    return correction_outputs[str(root_simulated_dill)], correction_outputs[str(pair_simulated_dill)]


def _classification_cli_args(
    args: argparse.Namespace,
    *,
    study_name: str,
    studies_root: Path,
    simulated_source_dill: Path,
    split_manifest: Path,
    seed: int,
) -> argparse.Namespace:
    return argparse.Namespace(
        classification_dill=None,
        real_dill=args.real_dill,
        simulated_dill=[simulated_source_dill],
        study_name=study_name,
        studies_root=studies_root,
        storage=None,
        n_trials=args.classification_trials,
        target_total_trials=args.classification_trials,
        timeout=None,
        seed=seed,
        num_workers=0,
        signal_mode="log_normalized",
        representation_mode="gadf_gasf_mtf",
        start_channel=args.channel_start,
        end_channel=args.channel_stop + 1,
        balance_mode="undersample",
        max_per_class=None,
        val_fraction=0.1,
        test_fraction=0.2,
        fixed_split_manifest=split_manifest,
        backbone_space="mixed",
        smoke=False,
        retrain_best=False,
        disable_stop_on_perfect_test=False,
    )


def run_classification_study_from_corrected_spectra(
    args: argparse.Namespace,
    *,
    study_name: str,
    studies_root: Path,
    simulated_source_dill: Path,
    corrected_simulated_spectra: list[object],
    split_manifest: Path,
    seed: int,
) -> Path:
    real_spectra = load_spectrum_collection(args.real_dill)
    cli_args = _classification_cli_args(
        args,
        study_name=study_name,
        studies_root=studies_root,
        simulated_source_dill=simulated_source_dill,
        split_manifest=split_manifest,
        seed=seed,
    )

    def dataset_builder(config: Any) -> Any:
        dataset_balance_mode = config.balance_mode
        dataset_max_per_class = config.max_per_class
        if config.fixed_split_manifest is not None:
            dataset_balance_mode = "none"
            dataset_max_per_class = None
        return build_real_vs_simulated_dataset_from_spectra(
            real_spectra=real_spectra,
            simulated_spectra=corrected_simulated_spectra,
            real_source_name="real",
            simulated_source_name="improved_simulated",
            real_origin=str(args.real_dill),
            simulated_origin=f"in_memory_corrected:{simulated_source_dill}",
            extra_metadata={
                "classification_dataset_mode": "in_memory_corrected_spectra",
            },
            signal_mode=config.signal_mode,
            start_channel=config.start_channel,
            end_channel=config.end_channel,
            image_size=config.image_size,
            representation_mode=config.representation_mode,
            balance_mode=dataset_balance_mode,
            max_per_class=dataset_max_per_class,
            seed=config.seed,
        )

    run_classification_study(cli_args, dataset_builder=dataset_builder)
    return studies_root / study_name


def evaluate_delta_candidate(
    args: argparse.Namespace,
    *,
    candidate: DeltaTrialCandidate,
    candidate_index: int,
    iteration_index: int,
    iteration_dir: Path,
    current_pair_dill: Path,
    current_simulated_root_dill: Path,
    split_manifest: Path,
    seed: int,
) -> dict[str, Any]:
    candidate_dir = iteration_dir / candidate_dir_name(candidate_index, candidate)
    candidate_dir.mkdir(parents=True, exist_ok=True)
    summary_path = candidate_dir / "candidate_summary.json"
    if summary_path.exists():
        existing = read_json(summary_path)
        if candidate_summary_complete(existing):
            return existing

    checkpoint_path = ensure_retrained_checkpoint(candidate, candidate_dir=candidate_dir)

    classification_studies_root = candidate_dir / "classification_studies"
    classification_studies_root.mkdir(parents=True, exist_ok=True)
    classification_study_name = f"{candidate_dir.name}__classification"
    classification_study_dir = classification_studies_root / classification_study_name
    print(
        f"[iteration {iteration_index:02d}] classification study: "
        f"rank={candidate_index} model={candidate.model_type} trial={candidate.trial_number}"
    )
    corrected_root_spectra = correct_spectrum_collection(
        checkpoint_path,
        load_spectrum_collection(current_simulated_root_dill),
    )
    run_classification_study_from_corrected_spectra(
        args,
        study_name=classification_study_name,
        studies_root=classification_studies_root,
        simulated_source_dill=current_simulated_root_dill,
        corrected_simulated_spectra=corrected_root_spectra,
        split_manifest=split_manifest,
        seed=seed,
    )
    best_trial_number, best_validation_accuracy, best_test_accuracy = read_best_classification_metrics(classification_study_dir)

    payload = {
        "iteration": int(iteration_index),
        "candidate_rank": int(candidate_index),
        "candidate_dir": str(candidate_dir),
        "model_type": candidate.model_type,
        "delta_study_dir": str(candidate.study_dir),
        "delta_trial_number": int(candidate.trial_number),
        "delta_objective_value": float(candidate.objective_value),
        "checkpoint_path": str(checkpoint_path),
        "improved_root_dill": None,
        "improved_pair_simulated_dill": None,
        "next_pair_dill": None,
        "classification_data_dill": None,
        "classification_dataset_mode": "in_memory_corrected_spectra",
        "classification_real_dill": str(args.real_dill),
        "classification_simulated_source_dill": str(current_simulated_root_dill),
        "classification_study_dir": str(classification_study_dir),
        "classification_best_trial": int(best_trial_number),
        "classification_best_validation_accuracy": float(best_validation_accuracy),
        "classification_best_test_accuracy": float(best_test_accuracy),
        "classification_best_test_misclassification_rate": float(1.0 - best_test_accuracy),
        "classification_fixed_split_manifest": str(split_manifest),
        "candidate_artifacts_finalized": False,
        "write_selected_classification_dill": bool(args.write_selected_classification_dill),
    }
    write_json(summary_path, payload)
    return payload


def finalize_selected_candidate_payload(
    args: argparse.Namespace,
    *,
    payload: dict[str, Any],
    current_pair_dill: Path,
    current_simulated_root_dill: Path,
    split_manifest: Path,
) -> dict[str, Any]:
    if selected_candidate_payload_complete(payload):
        return payload

    candidate_dir = Path(str(payload["candidate_dir"]))
    checkpoint_path = Path(str(payload["checkpoint_path"]))
    iteration_index = int(payload["iteration"])
    candidate_index = int(payload["candidate_rank"])

    pair_simulated_input_dill = candidate_dir / "current_pair_simulated.dill"
    if not pair_simulated_input_dill.exists():
        extract_simulated_spectra_from_pair_dill(
            pair_dill=current_pair_dill,
            output_path=pair_simulated_input_dill,
        )

    improved_root_dill, improved_pair_simulated_dill = ensure_selected_corrected_dills(
        checkpoint_path,
        root_simulated_dill=current_simulated_root_dill,
        pair_simulated_dill=pair_simulated_input_dill,
        output_dir=candidate_dir / "corrected_selected",
    )

    next_pair_dill = candidate_dir / "improved_pairs.dill"
    if not next_pair_dill.exists():
        rebuild_pair_mapping_with_improved_simulated(
            base_pair_dill=current_pair_dill,
            improved_simulated_dill=improved_pair_simulated_dill,
            output_path=next_pair_dill,
        )

    classification_data_value: str | None = None
    if bool(args.write_selected_classification_dill):
        classification_data_dill = candidate_dir / "classification_data.dill"
        if not classification_data_dill.exists():
            save_classification_data_dill(
                classification_data_dill,
                real_spectra=load_spectrum_collection(args.real_dill),
                simulated_spectra=load_spectrum_collection(improved_root_dill),
                metadata={
                    "source": "run_complete_pipeline",
                    "iteration": iteration_index,
                    "candidate_rank": candidate_index,
                    "model_type": str(payload["model_type"]),
                    "trial_number": int(payload["delta_trial_number"]),
                    "base_simulated_dill": str(current_simulated_root_dill),
                    "improved_simulated_dill": str(improved_root_dill),
                    "classification_fixed_split_manifest": str(split_manifest),
                    "classification_dataset_mode": str(payload.get("classification_dataset_mode", "unknown")),
                    "channel_start": int(args.channel_start),
                    "channel_stop": int(args.channel_stop),
                },
            )
        classification_data_value = str(classification_data_dill)

    updated = dict(payload)
    updated.update(
        {
            "improved_root_dill": str(improved_root_dill),
            "improved_pair_simulated_dill": str(improved_pair_simulated_dill),
            "next_pair_dill": str(next_pair_dill),
            "classification_data_dill": classification_data_value,
            "candidate_artifacts_finalized": True,
            "write_selected_classification_dill": bool(args.write_selected_classification_dill),
        }
    )
    write_json(candidate_dir / "candidate_summary.json", updated)
    return updated


def _path_is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except ValueError:
        return False


def delete_non_selected_candidate_dill_payloads(
    candidate_evaluations: list[dict[str, Any]],
    *,
    selected_candidate_rank: int,
    run_root: Path,
    delete_checkpoints: bool,
) -> list[dict[str, Any]]:
    updated_rows: list[dict[str, Any]] = []
    dill_keys = [
        "improved_root_dill",
        "improved_pair_simulated_dill",
        "next_pair_dill",
        "classification_data_dill",
    ]
    for payload in candidate_evaluations:
        updated = dict(payload)
        deleted_payloads: list[str] = []
        if int(updated["candidate_rank"]) != int(selected_candidate_rank):
            candidate_dir = Path(str(updated["candidate_dir"]))
            deleted_checkpoint = {"deleted_count": 0, "deleted_bytes": 0, "manifest_path": str(cleanup_manifest_path(run_root))}
            if delete_checkpoints:
                checkpoint_paths: list[Path] = []
                if isinstance(updated.get("checkpoint_path"), str):
                    checkpoint_path = Path(str(updated["checkpoint_path"]))
                    if checkpoint_path.exists() and _path_is_within(checkpoint_path, candidate_dir):
                        checkpoint_paths.append(checkpoint_path)
                deleted_checkpoint = delete_paths_with_manifest(
                    checkpoint_paths,
                    manifest_path=cleanup_manifest_path(run_root),
                    reason=f"nonselected_candidate_retrain_checkpoint:{candidate_dir}",
                )
            if int(deleted_checkpoint["deleted_count"]) > 0:
                updated["checkpoint_deleted_after_screening"] = True
                updated["checkpoint_deleted_bytes"] = int(deleted_checkpoint["deleted_bytes"])
                updated["checkpoint_cleanup_manifest"] = str(deleted_checkpoint["manifest_path"])
            for key in dill_keys:
                value = updated.get(key)
                if not isinstance(value, str):
                    continue
                path = Path(value)
                if path.suffix != ".dill" or not path.exists() or not _path_is_within(path, candidate_dir):
                    continue
                delete_paths_with_manifest(
                    [path],
                    manifest_path=cleanup_manifest_path(run_root),
                    reason=f"nonselected_candidate_dill:{candidate_dir}:{key}",
                )
                deleted_payloads.append(str(path))
                updated[key] = None
            if deleted_payloads or int(deleted_checkpoint["deleted_count"]) > 0:
                updated["deleted_nonselected_dill_payloads"] = deleted_payloads
                write_json(candidate_dir / "candidate_summary.json", updated)
        updated_rows.append(updated)
    return updated_rows


def prune_selected_dill_payloads(
    state: dict[str, Any],
    *,
    run_root: Path,
    retention_count: int,
) -> None:
    if retention_count <= 0:
        return
    selected_records: list[tuple[int, dict[str, Any], dict[str, Any]]] = []
    for iteration in state.get("iterations", []):
        selected = iteration.get("selected_candidate")
        if isinstance(selected, dict):
            selected_records.append((int(iteration["iteration"]), iteration, selected))
    selected_records.sort(key=lambda item: item[0])
    prune_records = selected_records[: max(0, len(selected_records) - retention_count)]
    dill_keys = [
        "classification_data_dill",
        "improved_root_dill",
        "improved_pair_simulated_dill",
        "next_pair_dill",
    ]
    for _, iteration, selected in prune_records:
        candidate_dir = Path(str(selected["candidate_dir"]))
        paths: list[Path] = []
        pruned: list[str] = []
        for key in dill_keys:
            value = selected.get(key)
            if isinstance(value, str):
                path = Path(value)
                if path.suffix == ".dill" and path.exists() and _path_is_within(path, candidate_dir):
                    paths.append(path)
                    pruned.append(str(path))
                    selected[key] = None
        pair_input = candidate_dir / "current_pair_simulated.dill"
        if pair_input.exists():
            paths.append(pair_input)
            pruned.append(str(pair_input))
        cleanup = delete_paths_with_manifest(
            paths,
            manifest_path=cleanup_manifest_path(run_root),
            reason=f"selected_dill_retention:{candidate_dir}",
        )
        if int(cleanup["deleted_count"]) > 0:
            selected["selected_dill_payloads_pruned"] = pruned
            selected["selected_dill_retention"] = int(retention_count)
            selected["selected_dill_cleanup_manifest"] = str(cleanup["manifest_path"])
            for candidate in iteration.get("candidate_evaluations", []):
                if int(candidate.get("candidate_rank", -1)) == int(selected["candidate_rank"]):
                    candidate.update(selected)
            write_json(candidate_dir / "candidate_summary.json", selected)


def alias_improved_regression_dataset(dataset_name: str, alias_name: str) -> None:
    registry = DatasetRegistry()
    source_spec = registry.get(dataset_name)
    registry.register(
        DatasetSpec(
            name=alias_name,
            bundle_dir=source_spec.bundle_dir,
            source=source_spec.source,
            stage=source_spec.stage,
            pair_manifest=source_spec.pair_manifest,
        )
    )


def run_regression_round_robin(args: argparse.Namespace, *, run_root: Path) -> Path:
    studies_root = run_root / "regression_studies"
    studies_root.mkdir(parents=True, exist_ok=True)
    print("[regression] running round-robin studies")
    run_python(
        [
            "regression/optuna/round_robin_studies.py",
            "--studies-root",
            str(studies_root),
            "--n-trials",
            str(args.regression_trials),
            "--target-total-trials",
            str(args.regression_trials),
            "--seed",
            str(args.seed),
            "--channel-start",
            str(args.channel_start),
            "--channel-stop",
            str(args.channel_stop),
            "--no-smoke-first",
        ]
    )
    return studies_root


def classification_candidate_rows(state: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    selected_keys = {
        (int(iteration["iteration"]), str(iteration.get("selected_candidate_key", "")))
        for iteration in state.get("iterations", [])
        if iteration.get("selected_candidate_key")
    }
    for iteration in sorted(state.get("iterations", []), key=lambda item: int(item["iteration"])):
        for candidate in sorted(iteration.get("candidate_evaluations", []), key=lambda item: int(item["candidate_rank"])):
            row = dict(candidate)
            row["selected_in_iteration"] = (
                int(iteration["iteration"]),
                candidate_dir_name(int(candidate["candidate_rank"]), _delta_candidate_from_payload(candidate)),
            ) in selected_keys
            rows.append(row)
    return rows


def _delta_candidate_from_payload(payload: dict[str, Any]) -> DeltaTrialCandidate:
    return DeltaTrialCandidate(
        model_type=str(payload["model_type"]),
        study_dir=Path(str(payload["delta_study_dir"])),
        trial_number=int(payload["delta_trial_number"]),
        objective_value=float(payload["delta_objective_value"]),
        trial_config_path=Path(str(payload.get("trial_config_path", payload["delta_study_dir"]))),
        trial_summary_path=Path(str(payload.get("trial_summary_path", payload["delta_study_dir"]))),
    )


def selected_iteration_rows(state: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for iteration in sorted(state.get("iterations", []), key=lambda item: int(item["iteration"])):
        selected = iteration.get("selected_candidate")
        if isinstance(selected, dict):
            rows.append(dict(selected))
    return rows


def collect_regression_rows(studies_root: Path) -> list[dict[str, Any]]:
    if not studies_root.exists():
        return []

    rows: list[dict[str, Any]] = []
    for summary_path in sorted(studies_root.glob("*/*/*/*/best_trial.json")):
        payload = read_json(summary_path)
        metrics = payload.get("metrics", {})
        validation = metrics.get("validation", {}) if isinstance(metrics, dict) else {}
        test = metrics.get("test", {}) if isinstance(metrics, dict) else {}
        rows.append(
            {
                "scenario": str(payload.get("scenario", summary_path.parents[3].name)),
                "regression_type": str(payload.get("regression_type", summary_path.parents[2].name)),
                "algorithm": str(payload.get("algorithm", summary_path.parents[1].name)),
                "metric_name": str(payload.get("metric_name", summary_path.parent.name)),
                "trial_number": int(payload.get("trial_number", -1)),
                "objective": float(payload.get("objective", float("nan"))),
                "validation_composition_mse": validation.get("composition_mse"),
                "test_composition_mse": test.get("composition_mse"),
                "test_recon_global_mse": test.get("recon_global_mse"),
                "test_recon_peak_weighted_mse": test.get("recon_peak_weighted_mse"),
                "study_dir": str(summary_path.parent),
                "summary_path": str(summary_path),
            }
        )
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fieldnames: list[str] = []
    for row in rows:
        for key in row:
            if key not in fieldnames:
                fieldnames.append(key)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def plot_selected_accuracy(rows: list[dict[str, Any]], *, threshold: float, path: Path) -> None:
    if not rows:
        return
    ordered = sorted(rows, key=lambda item: int(item["iteration"]))
    iterations = [int(row["iteration"]) for row in ordered]
    accuracies = [100.0 * float(row["classification_best_test_accuracy"]) for row in ordered]
    labels = [str(row["model_type"]) for row in ordered]

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(iterations, accuracies, marker="o", linewidth=2.5, color="#1f77b4")
    ax.axhline(100.0 * threshold, color="#c44e52", linestyle="--", linewidth=1.5, label=f"Threshold ({threshold:.0%})")
    for x, y, label in zip(iterations, accuracies, labels):
        ax.text(x, y + 0.2, label, ha="center", va="bottom", fontsize=9)
    ax.set_title("Selected Candidate Classification Accuracy by Iteration")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Best Test Accuracy (%)")
    ax.set_xticks(iterations)
    ax.set_ylim(min(min(accuracies) - 2.0, 100.0 * threshold - 5.0), 101.0)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(loc="lower right")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_candidate_scatter(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    fig, ax = plt.subplots(figsize=(9, 6))
    cmap = plt.get_cmap("tab10")
    for row in rows:
        iteration = int(row["iteration"])
        objective = float(row["delta_objective_value"])
        accuracy = 100.0 * float(row["classification_best_test_accuracy"])
        selected = bool(row.get("selected_in_iteration", False))
        marker = "o" if selected else "s"
        ax.scatter(objective, accuracy, color=cmap((iteration - 1) % 10), marker=marker, s=90, alpha=0.9)
        ax.text(objective, accuracy + 0.12, f"it{iteration}:{row['model_type']}", fontsize=8, ha="center")
    ax.set_title("Delta Objective vs Classification Accuracy")
    ax.set_xlabel("Delta Validation Corrected MSE")
    ax.set_ylabel("Classification Best Test Accuracy (%)")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_candidate_bars(rows: list[dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    iterations = sorted({int(row["iteration"]) for row in rows})
    rank_count = max(int(row["candidate_rank"]) for row in rows)
    width = 0.75 / max(rank_count, 1)
    fig, ax = plt.subplots(figsize=(12, 6))
    colors = plt.get_cmap("tab20").colors

    for iteration in iterations:
        iteration_rows = sorted(
            (row for row in rows if int(row["iteration"]) == iteration),
            key=lambda item: int(item["candidate_rank"]),
        )
        for offset, row in enumerate(iteration_rows):
            x = iteration + (offset - (len(iteration_rows) - 1) / 2.0) * width
            accuracy = 100.0 * float(row["classification_best_test_accuracy"])
            color = colors[offset % len(colors)]
            edgecolor = "#111111" if bool(row.get("selected_in_iteration", False)) else color
            linewidth = 2.0 if bool(row.get("selected_in_iteration", False)) else 1.0
            ax.bar(x, accuracy, width=width, color=color, edgecolor=edgecolor, linewidth=linewidth)
            ax.text(x, accuracy + 0.2, str(row["model_type"]), ha="center", va="bottom", fontsize=8, rotation=25)

    ax.set_title("Top Delta Candidates by Iteration")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Classification Best Test Accuracy (%)")
    ax.set_xticks(iterations)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_regression_heatmap(rows: list[dict[str, Any]], path: Path) -> None:
    usable_rows = [row for row in rows if isinstance(row.get("test_composition_mse"), (int, float))]
    if not usable_rows:
        return
    scenario_order = [
        "real_only",
        "simulated_pretrain_real_finetune",
        "improved_simulated_pretrain_real_finetune",
        "improved_simulated_mixed_real_train",
    ]
    scenarios = [scenario for scenario in scenario_order if any(row["scenario"] == scenario for row in usable_rows)]
    algorithms = sorted({str(row["algorithm"]) for row in usable_rows})
    matrix = np.full((len(algorithms), len(scenarios)), np.nan, dtype=np.float64)

    for row in usable_rows:
        scenario_index = scenarios.index(str(row["scenario"]))
        algorithm_index = algorithms.index(str(row["algorithm"]))
        matrix[algorithm_index, scenario_index] = float(row["test_composition_mse"])

    fig, ax = plt.subplots(figsize=(max(8, len(scenarios) * 2), max(6, len(algorithms) * 0.45)))
    masked = np.ma.masked_invalid(matrix)
    image = ax.imshow(masked, aspect="auto", cmap="viridis_r")
    ax.set_xticks(range(len(scenarios)))
    ax.set_yticks(range(len(algorithms)))
    ax.set_xticklabels(scenarios, rotation=20, ha="right")
    ax.set_yticklabels(algorithms)
    ax.set_title("Regression Test Composition MSE")
    for row_index in range(matrix.shape[0]):
        for col_index in range(matrix.shape[1]):
            value = matrix[row_index, col_index]
            if np.isfinite(value):
                ax.text(col_index, row_index, f"{value:.3f}", ha="center", va="center", fontsize=8, color="white")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04, label="Test composition MSE")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def best_regression_rows_by_scenario(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    winners: list[dict[str, Any]] = []
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        if not isinstance(row.get("test_composition_mse"), (int, float)):
            continue
        grouped.setdefault(str(row["scenario"]), []).append(row)
    for scenario, candidates in sorted(grouped.items()):
        winners.append(min(candidates, key=lambda item: float(item["test_composition_mse"])))
    return winners


def write_results_markdown(
    path: Path,
    *,
    state: dict[str, Any],
    selected_rows: list[dict[str, Any]],
    regression_rows: list[dict[str, Any]],
) -> None:
    final_candidate = state.get("final_candidate", {})
    best_overall = state.get("best_overall_candidate", {})
    scenario_winners = best_regression_rows_by_scenario(regression_rows)

    lines: list[str] = []
    lines.append("# Complete Pipeline Results")
    lines.append("")
    lines.append(f"- Run version: `{state['version_label']}`")
    lines.append(f"- Started (UTC): `{state.get('started_at_utc')}`")
    lines.append(f"- Finished (UTC): `{state.get('finished_at_utc')}`")
    lines.append(
        f"- Channels: `{state['config']['channel_start']}`-`{state['config']['channel_stop']}` "
        "(inclusive)"
    )
    lines.append(
        f"- Stop reason: `{state.get('stop_reason')}` at iteration `{state.get('stop_iteration')}`"
    )
    lines.append("")
    lines.append("## Best Delta Predictor")
    lines.append("")
    if best_overall:
        lines.append(f"- Iteration: `{best_overall.get('iteration')}`")
        lines.append(f"- Model type: `{best_overall.get('model_type')}`")
        lines.append(f"- Delta trial: `{best_overall.get('delta_trial_number')}`")
        lines.append(
            f"- Classification best test accuracy: "
            f"`{100.0 * float(best_overall.get('classification_best_test_accuracy', 0.0)):.2f}%`"
        )
        lines.append(
            f"- Misclassification rate: "
            f"`{100.0 * float(best_overall.get('classification_best_test_misclassification_rate', 0.0)):.2f}%`"
        )
        lines.append(f"- Checkpoint: `{best_overall.get('checkpoint_path')}`")
    else:
        lines.append("- No delta candidate was selected.")
    lines.append("")
    lines.append("## Iteration Winners")
    lines.append("")
    if selected_rows:
        lines.append("| Iteration | Model | Delta Trial | Test Accuracy | Misclassification |")
        lines.append("| --- | --- | --- | --- | --- |")
        for row in selected_rows:
            lines.append(
                "| "
                f"{row['iteration']} | "
                f"{row['model_type']} | "
                f"{row['delta_trial_number']} | "
                f"{100.0 * float(row['classification_best_test_accuracy']):.2f}% | "
                f"{100.0 * float(row['classification_best_test_misclassification_rate']):.2f}% |"
            )
    else:
        lines.append("No iteration winners were recorded.")
    lines.append("")
    lines.append("## Final Export")
    lines.append("")
    if final_candidate:
        lines.append(f"- Improved `simulated_v2` dill: `{final_candidate.get('improved_simulated_v2_dill')}`")
        lines.append(f"- Source `simulated_v2` dill: `{final_candidate.get('simulated_v2_origin')}`")
    else:
        lines.append("- Final export was not created.")
    lines.append("")
    lines.append("## Regression Highlights")
    lines.append("")
    if scenario_winners:
        lines.append("| Scenario | Best Algorithm | Metric | Test Composition MSE |")
        lines.append("| --- | --- | --- | --- |")
        for row in scenario_winners:
            lines.append(
                "| "
                f"{row['scenario']} | "
                f"{row['algorithm']} | "
                f"{row['metric_name']} | "
                f"{float(row['test_composition_mse']):.6f} |"
            )
    else:
        lines.append("No regression best-trial summaries were available.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def copy_results_support_files(results_dir: Path, *, state_path: Path, split_manifest: Path, log_path: Path) -> None:
    shutil.copy2(state_path, results_dir / "run_state.json")
    if split_manifest.exists():
        shutil.copy2(split_manifest, results_dir / split_manifest.name)
    if log_path.exists():
        shutil.copy2(log_path, results_dir / "pipeline.log")
    cleanup_manifest = state_path.parent / "cleanup_manifest.tsv"
    if cleanup_manifest.exists():
        shutil.copy2(cleanup_manifest, results_dir / cleanup_manifest.name)


def write_results_bundle(
    state: dict[str, Any],
    *,
    run_root: Path,
    state_path: Path,
    split_manifest: Path,
    log_path: Path,
) -> dict[str, str]:
    results_dir = run_root / "results"
    figures_dir = results_dir / "figures"
    tables_dir = results_dir / "tables"
    results_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    classification_rows = classification_candidate_rows(state)
    selected_rows = selected_iteration_rows(state)
    regression_root = Path(str(state.get("regression_studies_root", run_root / "regression_studies")))
    regression_rows = collect_regression_rows(regression_root)

    write_csv(tables_dir / "classification_candidates.csv", classification_rows)
    write_csv(tables_dir / "selected_iteration_winners.csv", selected_rows)
    write_csv(tables_dir / "regression_best_trials.csv", regression_rows)
    write_json(
        tables_dir / "summary.json",
        {
            "version_label": state["version_label"],
            "stop_reason": state.get("stop_reason"),
            "stop_iteration": state.get("stop_iteration"),
            "best_overall_candidate": state.get("best_overall_candidate"),
            "final_candidate": state.get("final_candidate"),
            "regression_studies_root": str(regression_root),
        },
    )

    plot_selected_accuracy(
        selected_rows,
        threshold=float(state["config"]["classification_threshold"]),
        path=figures_dir / "selected_accuracy.png",
    )
    plot_candidate_bars(classification_rows, figures_dir / "candidate_bars.png")
    plot_candidate_scatter(classification_rows, figures_dir / "candidate_scatter.png")
    plot_regression_heatmap(regression_rows, figures_dir / "regression_test_mse_heatmap.png")

    write_results_markdown(
        results_dir / "results.md",
        state=state,
        selected_rows=selected_rows,
        regression_rows=regression_rows,
    )
    copy_results_support_files(results_dir, state_path=state_path, split_manifest=split_manifest, log_path=log_path)

    zip_path = results_dir / f"{run_root.name}_results.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for file_path in sorted(results_dir.rglob("*")):
            if file_path.is_dir() or file_path == zip_path:
                continue
            archive.write(file_path, file_path.relative_to(results_dir))

    return {
        "results_dir": str(results_dir),
        "results_zip": str(zip_path),
    }


def main() -> None:
    args = parse_args()
    for required_path in [args.real_dill, args.pair_dill, args.simulated_root_dill, args.simulated_v2_dill]:
        if not required_path.exists():
            raise FileNotFoundError(f"Required input path does not exist: {required_path}")
    version_label = prompt_for_version(args.version)
    version_slug = slugify_version(version_label)
    run_root = args.runs_root / version_slug
    run_root.mkdir(parents=True, exist_ok=True)
    state_path = run_root / "run_state.json"
    log_path = run_root / "pipeline.log"

    with tee_console_output(log_path):
        config = state_config(args, version_label=version_label, version_slug=version_slug)
        state = load_or_initialize_state(state_path, config=config, run_root=run_root)
        state["status"] = "running"
        save_state(state_path, state)

        split_manifest = ensure_fixed_classification_split_manifest(args, state, run_root=run_root, state_path=state_path)

        current_pair_dill = args.pair_dill
        current_simulated_root_dill = args.simulated_root_dill
        all_candidate_rows: list[dict[str, Any]] = []

        for iteration_index in range(1, args.max_iterations + 1):
            iteration_dir = run_root / f"iteration_{iteration_index:02d}"
            iteration_dir.mkdir(parents=True, exist_ok=True)
            iteration_record = ensure_iteration_record(
                state,
                iteration_index=iteration_index,
                iteration_dir=iteration_dir,
                input_pair_dill=current_pair_dill,
                input_simulated_root_dill=current_simulated_root_dill,
            )
            save_state(state_path, state)

            delta_studies_root = run_delta_studies_for_iteration(
                args,
                pair_dill=current_pair_dill,
                iteration_dir=iteration_dir,
                seed=args.seed + iteration_index - 1,
            )
            top_candidates = collect_top_delta_candidates(delta_studies_root, top_k=args.top_k_predictors)
            if not top_candidates:
                raise RuntimeError(f"No completed delta trials found in {delta_studies_root}.")
            if not bool(args.keep_delta_study_checkpoints):
                cleanup = delete_delta_study_checkpoints(delta_studies_root, run_root=run_root)
                iteration_record["delta_study_checkpoint_cleanup"] = cleanup

            iteration_record["delta_studies_root"] = str(delta_studies_root)
            iteration_record["top_candidates"] = [
                delta_candidate_to_payload(index, candidate)
                for index, candidate in enumerate(top_candidates, start=1)
            ]
            save_state(state_path, state)

            candidate_evaluations: list[dict[str, Any]] = []
            for candidate_index, candidate in enumerate(top_candidates, start=1):
                payload = evaluate_delta_candidate(
                    args,
                    candidate=candidate,
                    candidate_index=candidate_index,
                    iteration_index=iteration_index,
                    iteration_dir=iteration_dir,
                    current_pair_dill=current_pair_dill,
                    current_simulated_root_dill=current_simulated_root_dill,
                    split_manifest=split_manifest,
                    seed=args.seed + iteration_index - 1,
                )
                candidate_evaluations.append(payload)
                iteration_record["candidate_evaluations"] = list(candidate_evaluations)
                save_state(state_path, state)

            best_iteration_candidate = min(
                candidate_evaluations,
                key=lambda item: float(item["classification_best_test_accuracy"]),
            )
            best_iteration_candidate = finalize_selected_candidate_payload(
                args,
                payload=best_iteration_candidate,
                current_pair_dill=current_pair_dill,
                current_simulated_root_dill=current_simulated_root_dill,
                split_manifest=split_manifest,
            )
            candidate_evaluations = [
                best_iteration_candidate
                if int(row["candidate_rank"]) == int(best_iteration_candidate["candidate_rank"])
                else row
                for row in candidate_evaluations
            ]
            candidate_evaluations = delete_non_selected_candidate_dill_payloads(
                candidate_evaluations,
                selected_candidate_rank=int(best_iteration_candidate["candidate_rank"]),
                run_root=run_root,
                delete_checkpoints=not bool(args.keep_nonselected_retrain_checkpoints),
            )
            iteration_record["candidate_evaluations"] = candidate_evaluations
            iteration_record["selected_candidate"] = best_iteration_candidate
            iteration_record["selected_candidate_key"] = candidate_dir_name(
                int(best_iteration_candidate["candidate_rank"]),
                DeltaTrialCandidate(
                    model_type=str(best_iteration_candidate["model_type"]),
                    study_dir=Path(str(best_iteration_candidate["delta_study_dir"])),
                    trial_number=int(best_iteration_candidate["delta_trial_number"]),
                    objective_value=float(best_iteration_candidate["delta_objective_value"]),
                    trial_config_path=Path(str(best_iteration_candidate["delta_study_dir"])),
                    trial_summary_path=Path(str(best_iteration_candidate["delta_study_dir"])),
                ),
            )
            iteration_record["selected_candidate_model_type"] = best_iteration_candidate["model_type"]
            iteration_record["selected_candidate_trial_number"] = int(best_iteration_candidate["delta_trial_number"])
            iteration_record["selected_candidate_classification_best_test_accuracy"] = float(
                best_iteration_candidate["classification_best_test_accuracy"]
            )
            save_state(state_path, state)

            all_candidate_rows.extend(candidate_evaluations)
            best_overall_candidate = min(
                all_candidate_rows,
                key=lambda item: float(item["classification_best_test_accuracy"]),
            )
            state["best_overall_candidate"] = best_overall_candidate
            prune_selected_dill_payloads(
                state,
                run_root=run_root,
                retention_count=int(args.selected_dill_retention),
            )
            save_state(state_path, state)

            stop_here = float(best_iteration_candidate["classification_best_test_accuracy"]) < float(args.classification_threshold)
            iteration_record["continue_to_next_iteration"] = not stop_here
            save_state(state_path, state)

            if stop_here:
                state["stop_reason"] = "classification_threshold_reached"
                state["stop_iteration"] = iteration_index
                break

            current_pair_dill = Path(str(best_iteration_candidate["next_pair_dill"]))
            current_simulated_root_dill = Path(str(best_iteration_candidate["improved_root_dill"]))
        else:
            state["stop_reason"] = "max_iterations_reached"
            state["stop_iteration"] = args.max_iterations

        best_overall_candidate = state.get("best_overall_candidate")
        if not isinstance(best_overall_candidate, dict):
            raise RuntimeError("Pipeline finished without a valid best overall candidate.")

        final_dir = run_root / "final" / "improved_simulated_v2"
        correction_summary_path = final_dir / "correction_summary.json"
        if correction_summary_path.exists():
            correction_summary = read_json(correction_summary_path)
        else:
            correction_summary = apply_checkpoint_to_dills(
                Path(str(best_overall_candidate["checkpoint_path"])),
                [args.simulated_v2_dill],
                output_dir=final_dir,
            )
        improved_simulated_v2_dill = Path(str(correction_summary["outputs"][0]["output_dill"]))
        state["final_candidate"] = {
            "iteration": int(best_overall_candidate["iteration"]),
            "model_type": best_overall_candidate["model_type"],
            "delta_trial_number": int(best_overall_candidate["delta_trial_number"]),
            "checkpoint_path": str(best_overall_candidate["checkpoint_path"]),
            "classification_best_test_accuracy": float(best_overall_candidate["classification_best_test_accuracy"]),
            "classification_best_test_misclassification_rate": float(
                best_overall_candidate["classification_best_test_misclassification_rate"]
            ),
            "improved_simulated_v2_dill": str(improved_simulated_v2_dill),
            "simulated_v2_origin": str(args.simulated_v2_dill),
        }
        save_state(state_path, state)

        if bool(args.skip_regression):
            state["regression_exports"] = {}
            state["regression_studies_root"] = None
            state["regression_skipped"] = True
            save_state(state_path, state)
        else:
            regression_exports = export_final_regression_datasets(
                real_dill=args.real_dill,
                simulated_v2_dill=args.simulated_v2_dill,
                improved_simulated_v2_dill=improved_simulated_v2_dill,
            )
            alias_improved_regression_dataset("improved_simulated_v2", "improved_simulated_residual_vae_v2")
            regression_exports["improved_simulated_residual_vae_v2"] = regression_exports["improved_simulated_v2"]
            state["regression_exports"] = regression_exports
            save_state(state_path, state)

            regression_studies_root = run_regression_round_robin(args, run_root=run_root)
            state["regression_studies_root"] = str(regression_studies_root)
            save_state(state_path, state)

        state["status"] = "completed"
        state["finished_at_utc"] = datetime.now(UTC).isoformat()
        state["results_dir"] = str(run_root / "results")
        state["results_zip"] = str((run_root / "results" / f"{run_root.name}_results.zip"))
        save_state(state_path, state)

        results_payload = write_results_bundle(
            state,
            run_root=run_root,
            state_path=state_path,
            split_manifest=split_manifest,
            log_path=log_path,
        )
        state.update(results_payload)
        save_state(state_path, state)

        print(f"Run root: {run_root}")
        print(f"Best overall delta predictor: {best_overall_candidate['model_type']}")
        print(
            "Best overall classification test accuracy: "
            f"{100.0 * float(best_overall_candidate['classification_best_test_accuracy']):.2f}%"
        )
        print(f"Improved simulated_v2 dill: {improved_simulated_v2_dill}")
        print(f"Results directory: {results_payload['results_dir']}")


if __name__ == "__main__":
    main()
