from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pickle
import platform
import shutil
import subprocess
import sys
import zipfile
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from paper_pipeline.resource_checks import require_resource_preflight
from regression.data.dataset_registry import DatasetRegistry
from regression.data.manifests import read_manifest
from regression.data.scenarios import (
    REGRESSION_AND_RECONSTRUCTION_ALGORITHMS,
    REGRESSION_ONLY_ALGORITHMS,
    resolve_scenario,
)
from regression.data_pipeline.exports.writer import ExportBundle, load_export_bundle
from regression.evaluation.metrics import (
    summarize_composition_metrics,
    summarize_reconstruction_metrics,
)
from regression.models.neural import build_neural_regressor
from regression.models.reconstructive import build_reconstructive_model


DEFAULT_RUN_DIR = PROJECT_ROOT / "data" / "full_pipeline_runs" / "2"
DEFAULT_OUTPUT_DIRNAME = "workflow_completion"
REGRESSION_BEST_TRIALS = "results/tables/regression_best_trials.csv"
SELECTED_WINNERS = "results/tables/selected_iteration_winners.csv"
CLASSIFICATION_CANDIDATES = "results/tables/classification_candidates.csv"
PAPER_PIPELINE_DIR = PROJECT_ROOT.parent / "Paper" / "pipeline_paper"
PAPER_FIGURES_DIR = PAPER_PIPELINE_DIR / "figures"
WORKFLOW_MERMAID_PATH = (
    PROJECT_ROOT.parent
    / "obsidian"
    / "Research"
    / "Manuscripts"
    / "pipeline_paper"
    / "pipeline_paper_workflow_mermaid.md"
)


@dataclass(frozen=True)
class LoadedRegressionData:
    sample_ids: list[str]
    inputs: np.ndarray
    targets: np.ndarray
    counts: np.ndarray
    peak_regions: np.ndarray
    channel_start: int
    channel_stop: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Finalize reproducibility artifacts for the complete PGAA paper workflow."
    )
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output directory. Defaults to <run-dir>/results/workflow_completion.",
    )
    parser.add_argument("--min-seeds", type=int, default=5)
    parser.add_argument(
        "--prediction-scope",
        choices=["scenario-winners", "all-best-trials"],
        default="scenario-winners",
        help="Which regression best-trial rows should receive per-sample test prediction exports.",
    )
    parser.add_argument(
        "--artifact-retention",
        choices=["minimal", "full"],
        default="minimal",
        help="minimal omits process logs and duplicate zip packaging unless explicitly requested.",
    )
    parser.add_argument(
        "--skip-predictions",
        action="store_true",
        help="Write all finalization reports except regression prediction CSVs.",
    )
    parser.add_argument(
        "--write-archive-zip",
        action="store_true",
        help="Also write a compressed zip copy of the generated finalization artifacts.",
    )
    parser.add_argument(
        "--min-free-disk-gb",
        type=float,
        default=2.0,
        help="Fail before starting unless the output disk has at least this much free space in GiB.",
    )
    parser.add_argument(
        "--min-available-ram-gb",
        type=float,
        default=2.0,
        help="Fail before starting unless system RAM has at least this much available in GiB.",
    )
    return parser.parse_args()


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(payload), indent=2, sort_keys=True), encoding="utf-8")
    return path


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str] | None = None) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fieldnames is None:
        fieldnames = sorted({key for row in rows for key in row})
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _jsonable(row.get(key, "")) for key in fieldnames})
    return path


def write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    return path


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _repo_path(path: Path) -> Path:
    return path if path.is_absolute() else PROJECT_ROOT / path


def _relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def _run_command(command: list[str]) -> dict[str, Any]:
    try:
        completed = subprocess.run(
            command,
            cwd=PROJECT_ROOT,
            check=False,
            text=True,
            capture_output=True,
        )
    except OSError as error:
        return {
            "command": command,
            "returncode": None,
            "stdout": "",
            "stderr": str(error),
        }
    return {
        "command": command,
        "returncode": completed.returncode,
        "stdout": completed.stdout.strip(),
        "stderr": completed.stderr.strip(),
    }


def _markdown_table(rows: list[dict[str, Any]], columns: list[str]) -> str:
    if not rows:
        return ""
    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values = [str(row.get(column, "")).replace("\n", " ") for column in columns]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


def _numeric(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _mean_std(values: list[float]) -> tuple[float | None, float | None]:
    if not values:
        return None, None
    array = np.asarray(values, dtype=np.float64)
    return float(np.mean(array)), float(np.std(array, ddof=1)) if array.size > 1 else 0.0


def load_run_state(run_dir: Path) -> dict[str, Any]:
    candidates = [run_dir / "results" / "run_state.json", run_dir / "run_state.json"]
    for path in candidates:
        if path.exists():
            return read_json(path)
    raise FileNotFoundError(f"No run_state.json found under {run_dir}.")


def command_and_environment_files(output_dir: Path, run_dir: Path, *, include_work_log: bool) -> dict[str, str]:
    git_head = _run_command(["git", "rev-parse", "HEAD"])
    git_status = _run_command(["git", "status", "--short"])
    python_version = _run_command([sys.executable, "--version"])
    pip_freeze = _run_command([sys.executable, "-m", "pip", "freeze"])

    environment_payload = {
        "created_at_utc": datetime.now(tz=UTC).isoformat(),
        "platform": platform.platform(),
        "python_executable": sys.executable,
        "python_version": python_version["stdout"] or python_version["stderr"],
        "git_commit": git_head["stdout"],
        "git_status_short": git_status["stdout"].splitlines(),
        "pip_freeze_returncode": pip_freeze["returncode"],
    }
    environment_json = write_json(output_dir / "archive" / "environment.json", environment_payload)
    environment_txt = write_text(
        output_dir / "archive" / "environment.txt",
        "\n".join(
            [
                f"created_at_utc={environment_payload['created_at_utc']}",
                f"platform={environment_payload['platform']}",
                f"python_executable={environment_payload['python_executable']}",
                f"python_version={environment_payload['python_version']}",
                f"git_commit={environment_payload['git_commit']}",
                "",
                "git_status_short:",
                git_status["stdout"],
                "",
                "pip_freeze:",
                pip_freeze["stdout"],
                pip_freeze["stderr"],
            ]
        ).rstrip()
        + "\n",
    )

    logs = []
    log_paths = [
        run_dir / "pipeline.log",
        run_dir / "results" / "pipeline.log",
    ]
    if include_work_log:
        log_paths.append(PROJECT_ROOT / "codex_work_log.md")
    for path in log_paths:
        if path.exists():
            logs.append(f"## {_relative(path)}\n\n{path.read_text(encoding='utf-8', errors='replace')}")
    command_log = write_text(output_dir / "archive" / "exact_command_log.txt", "\n\n".join(logs) + "\n")
    return {
        "environment_json": _relative(environment_json),
        "environment_txt": _relative(environment_txt),
        "exact_command_log": _relative(command_log),
        "included_codex_work_log": include_work_log,
        "git_commit": str(environment_payload["git_commit"]),
    }


def _split_item_id(row: Any) -> str:
    if isinstance(row, str):
        return row
    if isinstance(row, dict):
        for key in ("key", "sample_id", "pair_id", "real_name", "simulated_name"):
            value = row.get(key)
            if isinstance(value, str) and value:
                if key == "sample_id" and row.get("source"):
                    return f"{row['source']}::{value}"
                return value
    return str(row)


def _base_sample_id(identifier: str) -> str:
    token = identifier.split("::", 1)[-1]
    if token.endswith("sim"):
        token = token[:-3]
    return token


def _check_splits(name: str, splits: dict[str, list[Any]]) -> dict[str, Any]:
    item_sets = {split: {_split_item_id(row) for row in rows} for split, rows in splits.items()}
    base_sets = {split: {_base_sample_id(item) for item in items} for split, items in item_sets.items()}
    overlaps = []
    base_overlaps = []
    split_names = sorted(item_sets)
    for index, left in enumerate(split_names):
        for right in split_names[index + 1 :]:
            overlap = sorted(item_sets[left] & item_sets[right])
            base_overlap = sorted(base_sets[left] & base_sets[right])
            if overlap:
                overlaps.append({"left": left, "right": right, "count": len(overlap), "examples": overlap[:10]})
            if base_overlap:
                base_overlaps.append(
                    {"left": left, "right": right, "count": len(base_overlap), "examples": base_overlap[:10]}
                )
    counts = {split: len(items) for split, items in item_sets.items()}
    duplicate_counts = {
        split: len(items) - len(set(items))
        for split, items in ((split, [_split_item_id(row) for row in rows]) for split, rows in splits.items())
    }
    return {
        "name": name,
        "counts": counts,
        "duplicate_counts": duplicate_counts,
        "identifier_overlaps": overlaps,
        "base_sample_overlaps": base_overlaps,
        "status": "pass" if not overlaps and not base_overlaps and not any(duplicate_counts.values()) else "fail",
    }


def build_leakage_report(run_dir: Path, output_dir: Path) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    final_candidate = read_json(run_dir / "results" / "tables" / "summary.json").get("final_candidate", {})
    checkpoint = final_candidate.get("checkpoint_path")
    if checkpoint:
        split_path = _repo_path(Path(checkpoint)).parent / "splits.json"
        if split_path.exists():
            checks.append(_check_splits(_relative(split_path), read_json(split_path)))

    class_split = run_dir / "shared" / "classification_fixed_splits.json"
    if class_split.exists():
        payload = read_json(class_split)
        checks.append(_check_splits(_relative(class_split), payload.get("splits", {})))

    split_dir = PROJECT_ROOT / "data" / "processed" / "split_manifests"
    for path in sorted(split_dir.glob("*.json")):
        payload = read_json(path)
        splits = payload.get("splits")
        if isinstance(splits, dict):
            checks.append(_check_splits(_relative(path), splits))

    rows = []
    for check in checks:
        rows.append(
            {
                "manifest": check["name"],
                "status": check["status"],
                "counts": json.dumps(check["counts"], sort_keys=True),
                "duplicate_counts": json.dumps(check["duplicate_counts"], sort_keys=True),
                "identifier_overlap_count": sum(item["count"] for item in check["identifier_overlaps"]),
                "base_sample_overlap_count": sum(item["count"] for item in check["base_sample_overlaps"]),
            }
        )
    csv_path = write_csv(
        output_dir / "qc" / "leakage_qc_report.csv",
        rows,
        [
            "manifest",
            "status",
            "counts",
            "duplicate_counts",
            "identifier_overlap_count",
            "base_sample_overlap_count",
        ],
    )
    json_path = write_json(output_dir / "qc" / "leakage_qc_report.json", {"checks": checks})
    md_rows = [
        {
            "Manifest": row["manifest"],
            "Status": row["status"],
            "Counts": row["counts"],
            "ID overlaps": row["identifier_overlap_count"],
            "Base overlaps": row["base_sample_overlap_count"],
        }
        for row in rows
    ]
    md_path = write_text(
        output_dir / "qc" / "leakage_qc_report.md",
        "# Leakage and Split QC\n\n"
        + _markdown_table(md_rows, ["Manifest", "Status", "Counts", "ID overlaps", "Base overlaps"])
        + "\n",
    )
    return {"json": _relative(json_path), "csv": _relative(csv_path), "markdown": _relative(md_path), "checks": checks}


def summarize_seed_file(
    path: Path,
    *,
    group_columns: list[str],
    metric_columns: list[str],
    min_seeds: int,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not path.exists():
        return [], [
            {
                "source_file": _relative(path),
                "status": "missing",
                "reason": "source file does not exist",
            }
        ]
    rows = read_csv(path)
    grouped: dict[tuple[str, ...], list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[tuple(row.get(column, "") for column in group_columns)].append(row)

    summary_rows: list[dict[str, Any]] = []
    contract_rows: list[dict[str, Any]] = []
    for key, items in sorted(grouped.items()):
        seed_values = sorted({row.get("training_seed") or row.get("seed") for row in items if row.get("training_seed") or row.get("seed")})
        payload: dict[str, Any] = {
            "source_file": _relative(path),
            **{column: value for column, value in zip(group_columns, key, strict=True)},
            "n_runs": len(items),
            "n_training_seeds": len(seed_values),
            "training_seeds": ",".join(seed_values),
        }
        for metric in metric_columns:
            values = [number for number in (_numeric(row.get(metric)) for row in items) if number is not None]
            mean, std = _mean_std(values)
            payload[f"mean_{metric}"] = mean
            payload[f"std_{metric}"] = std
        payload["seed_contract_status"] = "pass" if len(seed_values) >= min_seeds else "partial"
        summary_rows.append(payload)
        contract_rows.append(
            {
                "source_file": _relative(path),
                "group": " / ".join(str(value) for value in key),
                "n_training_seeds": len(seed_values),
                "required_training_seeds": min_seeds,
                "status": payload["seed_contract_status"],
            }
        )
    return summary_rows, contract_rows


def build_seed_reports(output_dir: Path, min_seeds: int) -> dict[str, Any]:
    specs = [
        {
            "name": "delta",
            "path": PROJECT_ROOT / "data_generation" / "studies" / "version_4_top3_stability" / "summary.csv",
            "group_columns": ["model_type"],
            "metric_columns": ["validation_corrected_mse", "test_corrected_mse", "validation_corrected_linf", "test_corrected_linf"],
        },
        {
            "name": "classifier",
            "path": PROJECT_ROOT / "classification" / "studies" / "pipeline_probe_robustness_apr27" / "seed_stability.csv",
            "group_columns": ["iteration", "model_type"],
            "metric_columns": ["validation_accuracy", "test_accuracy"],
        },
        {
            "name": "regression",
            "path": PROJECT_ROOT / "data" / "checkpoints" / "regression" / "studies_4" / "top3_stability_v4" / "summary.csv",
            "group_columns": ["scenario", "algorithm", "metric_name"],
            "metric_columns": ["validation_composition_mse", "test_composition_mse"],
        },
    ]
    summary_files: dict[str, str] = {}
    contract_rows: list[dict[str, Any]] = []
    for spec in specs:
        rows, contracts = summarize_seed_file(
            spec["path"],
            group_columns=spec["group_columns"],
            metric_columns=spec["metric_columns"],
            min_seeds=min_seeds,
        )
        contract_rows.extend({"stage": spec["name"], **row} for row in contracts)
        if rows:
            fields = list(rows[0])
            path = write_csv(output_dir / "seed_summaries" / f"{spec['name']}_seed_summary.csv", rows, fields)
            summary_files[spec["name"]] = _relative(path)

    contract_path = write_csv(
        output_dir / "seed_summaries" / "seed_contract_status.csv",
        contract_rows,
        ["stage", "source_file", "group", "n_training_seeds", "required_training_seeds", "status", "reason"],
    )
    markdown_rows = [
        {
            "Stage": row["stage"],
            "Group": row.get("group", ""),
            "Seeds": row.get("n_training_seeds", ""),
            "Required": row.get("required_training_seeds", ""),
            "Status": row.get("status", ""),
        }
        for row in contract_rows
    ]
    md_path = write_text(
        output_dir / "seed_summaries" / "seed_contract_status.md",
        "# Seed Repeat Contract\n\n"
        + _markdown_table(markdown_rows, ["Stage", "Group", "Seeds", "Required", "Status"])
        + "\n",
    )
    return {
        "summary_files": summary_files,
        "contract_csv": _relative(contract_path),
        "contract_markdown": _relative(md_path),
        "contract_rows": contract_rows,
    }


def _build_feature_matrix(
    bundle: ExportBundle,
    indices: np.ndarray,
    *,
    feature_mode: str,
    channel_start: int,
    channel_stop: int,
) -> np.ndarray:
    counts = np.asarray(bundle.arrays["counts_log1p"][indices, channel_start : channel_stop + 1], dtype=np.float32)
    peaks = np.asarray(bundle.arrays["peak_features"][indices], dtype=np.float32)
    if feature_mode == "counts_only":
        return counts
    if feature_mode == "peak_only":
        return peaks
    if feature_mode == "counts_peak_fused":
        return np.concatenate([counts, peaks], axis=1).astype(np.float32)
    raise ValueError(f"Unsupported feature_mode '{feature_mode}'.")


def load_regression_test_data(row: dict[str, str]) -> LoadedRegressionData:
    study_config = read_json(_repo_path(Path(row["summary_path"])).parent / "study_config.json")
    scenario_name = row["scenario"]
    registry = DatasetRegistry()
    resolved = resolve_scenario(scenario_name, registry=registry)
    real_bundle = load_export_bundle(resolved.test_dataset.bundle_dir)
    manifest_path = Path(study_config["split_manifest_path"])
    manifest = read_manifest(manifest_path)
    sample_ids = list(manifest["splits"]["test"])
    index_by_id = {str(metadata["sample_id"]): index for index, metadata in enumerate(real_bundle.metadata_rows)}
    missing = [sample_id for sample_id in sample_ids if sample_id not in index_by_id]
    if missing:
        raise ValueError(f"{manifest_path} references samples absent from {real_bundle.bundle_dir}: {missing[:5]}")
    indices = np.asarray([index_by_id[sample_id] for sample_id in sample_ids], dtype=np.int64)
    channel_start = int(study_config.get("channel_start", 0))
    channel_stop = int(study_config.get("channel_stop", int(real_bundle.arrays["counts_log1p"].shape[1]) - 1))
    feature_mode = str(study_config.get("feature_mode", "counts_only"))
    return LoadedRegressionData(
        sample_ids=sample_ids,
        inputs=_build_feature_matrix(
            real_bundle,
            indices,
            feature_mode=feature_mode,
            channel_start=channel_start,
            channel_stop=channel_stop,
        ),
        targets=np.asarray(real_bundle.arrays["composition"][indices], dtype=np.float32),
        counts=np.asarray(real_bundle.arrays["counts_log1p"][indices, channel_start : channel_stop + 1], dtype=np.float32),
        peak_regions=np.asarray(real_bundle.arrays["peak_regions"][indices, channel_start : channel_stop + 1], dtype=np.float32),
        channel_start=channel_start,
        channel_stop=channel_stop,
    )


def _load_checkpoint_path(row: dict[str, str]) -> Path:
    payload = read_json(_repo_path(Path(row["summary_path"])))
    checkpoint_value = payload.get("metrics", {}).get("checkpoint_path")
    if checkpoint_value:
        checkpoint_path = _repo_path(Path(checkpoint_value))
        if checkpoint_path.exists():
            return checkpoint_path
    summary_path = _repo_path(Path(row["summary_path"]))
    for name in ("best_model.pt", "best_model.pkl"):
        candidate = summary_path.parent / name
        if candidate.exists():
            return candidate
    raise FileNotFoundError(f"No checkpoint found for {row['summary_path']}")


def _predict_classical(checkpoint_path: Path, data: LoadedRegressionData) -> tuple[np.ndarray, np.ndarray | None]:
    with checkpoint_path.open("rb") as handle:
        checkpoint = pickle.load(handle)
    inputs = np.asarray(data.inputs, dtype=np.float32)
    scaler = checkpoint.get("scaler")
    if scaler is not None:
        inputs = (inputs - scaler["mean"]) / scaler["std"]
    predictions = np.asarray(checkpoint["estimator"].predict(inputs), dtype=np.float32)
    return predictions, None


def _predict_direct_torch(checkpoint_path: Path, data: LoadedRegressionData) -> tuple[np.ndarray, np.ndarray | None]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    inputs = np.asarray(data.inputs, dtype=np.float32)
    scaler = checkpoint.get("input_scaler")
    if scaler is not None:
        inputs = (inputs - scaler["mean"]) / scaler["std"]
    model = build_neural_regressor(
        str(checkpoint["algorithm"]),
        input_dim=int(inputs.shape[1]),
        target_dim=int(data.targets.shape[1]),
        params=checkpoint["params"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    with torch.no_grad():
        raw = model(torch.as_tensor(inputs, dtype=torch.float32)).cpu().numpy().astype(np.float32)
    predictions = raw * checkpoint["target_std"] + checkpoint["target_mean"]
    return np.asarray(predictions, dtype=np.float32), None


def _predict_reconstructive(checkpoint_path: Path, data: LoadedRegressionData) -> tuple[np.ndarray, np.ndarray | None]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    model = build_reconstructive_model(
        str(checkpoint["algorithm"]),
        input_dim=int(data.counts.shape[1]),
        target_dim=int(data.targets.shape[1]),
        params=checkpoint["params"],
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    counts = torch.as_tensor(data.counts, dtype=torch.float32)
    peaks = torch.as_tensor(data.peak_regions, dtype=torch.float32)
    with torch.no_grad():
        if getattr(model, "expects_peak_regions", False):
            output = model(counts, peak_regions=peaks)
        else:
            output = model(counts)
    predictions = output["composition"].cpu().numpy().astype(np.float32)
    predictions = predictions * checkpoint["target_std"] + checkpoint["target_mean"]
    reconstruction = output["reconstruction"].cpu().numpy().astype(np.float32)
    return np.asarray(predictions, dtype=np.float32), reconstruction


def predict_regression_row(row: dict[str, str]) -> tuple[LoadedRegressionData, np.ndarray, np.ndarray | None, Path]:
    checkpoint_path = _load_checkpoint_path(row)
    data = load_regression_test_data(row)
    algorithm = row["algorithm"]
    if algorithm in {"ridge", "random_forest", "svm", "xgboost"}:
        predictions, reconstruction = _predict_classical(checkpoint_path, data)
    elif algorithm in REGRESSION_ONLY_ALGORITHMS:
        predictions, reconstruction = _predict_direct_torch(checkpoint_path, data)
    elif algorithm in REGRESSION_AND_RECONSTRUCTION_ALGORITHMS:
        predictions, reconstruction = _predict_reconstructive(checkpoint_path, data)
    else:
        raise ValueError(f"Unknown regression algorithm '{algorithm}'.")
    return data, predictions, reconstruction, checkpoint_path


def _scenario_winners(rows: list[dict[str, str]]) -> list[dict[str, str]]:
    best: dict[str, dict[str, str]] = {}
    for row in rows:
        value = _numeric(row.get("test_composition_mse"))
        if value is None:
            continue
        current = best.get(row["scenario"])
        current_value = _numeric(current.get("test_composition_mse")) if current else None
        if current is None or current_value is None or value < current_value:
            best[row["scenario"]] = row
    return [best[key] for key in sorted(best)]


def build_prediction_exports(run_dir: Path, output_dir: Path, *, scope: str) -> dict[str, Any]:
    source_rows = read_csv(run_dir / REGRESSION_BEST_TRIALS)
    selected_rows = _scenario_winners(source_rows) if scope == "scenario-winners" else source_rows
    prediction_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    for row in selected_rows:
        try:
            data, predictions, reconstruction, checkpoint_path = predict_regression_row(row)
        except Exception as error:
            failures.append(
                {
                    "scenario": row.get("scenario"),
                    "algorithm": row.get("algorithm"),
                    "metric_name": row.get("metric_name"),
                    "summary_path": row.get("summary_path"),
                    "error": str(error),
                }
            )
            continue

        metrics = summarize_composition_metrics(data.targets, predictions)
        recon_metrics = (
            summarize_reconstruction_metrics(data.counts, reconstruction, data.peak_regions)
            if reconstruction is not None
            else {}
        )
        summary_rows.append(
            {
                "scenario": row["scenario"],
                "algorithm": row["algorithm"],
                "metric_name": row["metric_name"],
                "trial_number": row["trial_number"],
                "n_test_samples": len(data.sample_ids),
                "composition_mse": metrics["composition_mse"],
                "composition_mae": metrics["composition_mae"],
                "recon_global_mse": recon_metrics.get("recon_global_mse"),
                "recon_peak_weighted_mse": recon_metrics.get("recon_peak_weighted_mse"),
                "recon_background_mse": recon_metrics.get("recon_background_mse"),
                "recon_huber": recon_metrics.get("recon_huber"),
                "checkpoint_path": _relative(checkpoint_path),
            }
        )

        squared = (predictions - data.targets) ** 2
        absolute = np.abs(predictions - data.targets)
        recon_mse = None
        if reconstruction is not None:
            recon_mse = np.mean((reconstruction - data.counts) ** 2, axis=1)
        for index, sample_id in enumerate(data.sample_ids):
            prediction_rows.append(
                {
                    "scenario": row["scenario"],
                    "algorithm": row["algorithm"],
                    "metric_name": row["metric_name"],
                    "trial_number": row["trial_number"],
                    "sample_id": sample_id,
                    "target_0": float(data.targets[index, 0]),
                    "target_1": float(data.targets[index, 1]),
                    "prediction_0": float(predictions[index, 0]),
                    "prediction_1": float(predictions[index, 1]),
                    "absolute_error_0": float(absolute[index, 0]),
                    "absolute_error_1": float(absolute[index, 1]),
                    "squared_error_0": float(squared[index, 0]),
                    "squared_error_1": float(squared[index, 1]),
                    "sample_composition_mse": float(np.mean(squared[index])),
                    "sample_composition_mae": float(np.mean(absolute[index])),
                    "sample_reconstruction_mse": "" if recon_mse is None else float(recon_mse[index]),
                }
            )

    pred_path = write_csv(
        output_dir / "predictions" / "regression_test_predictions.csv",
        prediction_rows,
        [
            "scenario",
            "algorithm",
            "metric_name",
            "trial_number",
            "sample_id",
            "target_0",
            "target_1",
            "prediction_0",
            "prediction_1",
            "absolute_error_0",
            "absolute_error_1",
            "squared_error_0",
            "squared_error_1",
            "sample_composition_mse",
            "sample_composition_mae",
            "sample_reconstruction_mse",
        ],
    )
    summary_path = write_csv(
        output_dir / "predictions" / "regression_prediction_summary.csv",
        summary_rows,
        [
            "scenario",
            "algorithm",
            "metric_name",
            "trial_number",
            "n_test_samples",
            "composition_mse",
            "composition_mae",
            "recon_global_mse",
            "recon_peak_weighted_mse",
            "recon_background_mse",
            "recon_huber",
            "checkpoint_path",
        ],
    )
    failure_path = write_json(output_dir / "predictions" / "regression_prediction_failures.json", failures)
    return {
        "scope": scope,
        "source_rows": len(source_rows),
        "attempted_rows": len(selected_rows),
        "successful_rows": len(summary_rows),
        "failed_rows": len(failures),
        "predictions_csv": _relative(pred_path),
        "summary_csv": _relative(summary_path),
        "failures_json": _relative(failure_path),
    }


def build_paper_output_artifacts(output_dir: Path) -> dict[str, Any]:
    output_root = output_dir / "paper_outputs"
    if output_root.exists():
        shutil.rmtree(output_root)
    figure_output_dir = output_root / "figures"
    figure_rows: list[dict[str, Any]] = []

    if PAPER_FIGURES_DIR.exists():
        for source in sorted(PAPER_FIGURES_DIR.iterdir()):
            if not source.is_file() or source.suffix.lower() not in {".png", ".jpg", ".jpeg", ".json"}:
                continue
            destination = figure_output_dir / source.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)
            figure_rows.append(
                {
                    "artifact_type": "paper_figure",
                    "filename": source.name,
                    "source_path": _relative(source),
                    "archived_path": _relative(destination),
                    "size_bytes": destination.stat().st_size,
                    "sha256": _sha256(destination),
                }
            )

    workflow_rows: list[dict[str, Any]] = []
    if WORKFLOW_MERMAID_PATH.exists():
        destination = output_root / WORKFLOW_MERMAID_PATH.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(WORKFLOW_MERMAID_PATH, destination)
        workflow_rows.append(
            {
                "artifact_type": "workflow_graph_mermaid",
                "filename": WORKFLOW_MERMAID_PATH.name,
                "source_path": _relative(WORKFLOW_MERMAID_PATH),
                "archived_path": _relative(destination),
                "size_bytes": destination.stat().st_size,
                "sha256": _sha256(destination),
            }
        )

    manifest_rows = figure_rows + workflow_rows
    manifest_path = write_csv(
        output_root / "paper_outputs_manifest.csv",
        manifest_rows,
        ["artifact_type", "filename", "source_path", "archived_path", "size_bytes", "sha256"],
    )
    markdown_rows = [
        {
            "Type": row["artifact_type"],
            "File": row["filename"],
            "Archived path": row["archived_path"],
            "SHA256": row["sha256"],
        }
        for row in manifest_rows
    ]
    markdown_path = write_text(
        output_root / "paper_outputs_manifest.md",
        "# Paper Outputs Manifest\n\n"
        + _markdown_table(markdown_rows, ["Type", "File", "Archived path", "SHA256"])
        + "\n",
    )
    return {
        "manifest_csv": _relative(manifest_path),
        "manifest_markdown": _relative(markdown_path),
        "figure_count": len(figure_rows),
        "workflow_graph_count": len(workflow_rows),
        "source_figures_dir": _relative(PAPER_FIGURES_DIR),
        "source_workflow_mermaid": _relative(WORKFLOW_MERMAID_PATH),
    }


def build_paper_tables(
    run_dir: Path,
    output_dir: Path,
    seed_report: dict[str, Any],
    leakage_qc: dict[str, Any],
    prediction_exports: dict[str, Any],
    paper_outputs: dict[str, Any],
) -> dict[str, str]:
    table_dir = output_dir / "paper_tables"
    paths: dict[str, str] = {}

    winners = read_csv(run_dir / SELECTED_WINNERS)
    winners_out = write_csv(table_dir / "selected_iteration_winners.csv", winners)
    write_text(
        table_dir / "selected_iteration_winners.md",
        "# Selected Iteration Winners\n\n"
        + _markdown_table(
            [
                {
                    "Iteration": row["iteration"],
                    "Model": row["model_type"],
                    "Delta trial": row["delta_trial_number"],
                    "Classifier accuracy": row["classification_best_test_accuracy"],
                    "Delta objective": row["delta_objective_value"],
                }
                for row in winners
            ],
            ["Iteration", "Model", "Delta trial", "Classifier accuracy", "Delta objective"],
        )
        + "\n",
    )
    paths["selected_iteration_winners_csv"] = _relative(winners_out)

    regression_rows = read_csv(run_dir / REGRESSION_BEST_TRIALS)
    best_by_scenario = _scenario_winners(regression_rows)
    regression_out = write_csv(
        table_dir / "regression_best_by_scenario.csv",
        best_by_scenario,
        [
            "scenario",
            "regression_type",
            "algorithm",
            "metric_name",
            "trial_number",
            "validation_composition_mse",
            "test_composition_mse",
            "test_recon_global_mse",
            "test_recon_peak_weighted_mse",
            "study_dir",
            "summary_path",
        ],
    )
    write_text(
        table_dir / "regression_best_by_scenario.md",
        "# Regression Best By Scenario\n\n"
        + _markdown_table(
            [
                {
                    "Scenario": row["scenario"],
                    "Algorithm": row["algorithm"],
                    "Metric": row["metric_name"],
                    "Test composition MSE": row["test_composition_mse"],
                }
                for row in best_by_scenario
            ],
            ["Scenario", "Algorithm", "Metric", "Test composition MSE"],
        )
        + "\n",
    )
    paths["regression_best_by_scenario_csv"] = _relative(regression_out)

    stage_rows = workflow_stage_status(run_dir, seed_report, leakage_qc, prediction_exports, paper_outputs)
    stage_csv = write_csv(table_dir / "workflow_stage_status.csv", stage_rows)
    write_text(
        table_dir / "workflow_stage_status.md",
        "# Workflow Stage Status\n\n"
        + _markdown_table(stage_rows, ["stage", "status", "evidence", "note"])
        + "\n",
    )
    paths["workflow_stage_status_csv"] = _relative(stage_csv)
    return paths


def _seed_stage_status(seed_report: dict[str, Any], stage: str) -> str:
    rows = [row for row in seed_report.get("contract_rows", []) if row.get("stage") == stage]
    if not rows:
        return "missing"
    return "done" if all(row.get("status") == "pass" for row in rows) else "partial"


def _leakage_stage_status(leakage_qc: dict[str, Any]) -> str:
    checks = leakage_qc.get("checks", [])
    if not checks:
        return "missing"
    return "done" if all(check.get("status") == "pass" for check in checks) else "fail"


def _prediction_stage_status(prediction_exports: dict[str, Any]) -> str:
    if prediction_exports.get("skipped"):
        return "missing"
    successful = int(prediction_exports.get("successful_rows") or 0)
    failed = int(prediction_exports.get("failed_rows") or 0)
    if successful and not failed:
        return "done"
    if successful:
        return "partial"
    return "missing"


def _paper_outputs_stage_status(paper_outputs: dict[str, Any]) -> str:
    figure_count = int(paper_outputs.get("figure_count") or 0)
    workflow_graph_count = int(paper_outputs.get("workflow_graph_count") or 0)
    if figure_count and workflow_graph_count:
        return "done"
    if figure_count or workflow_graph_count:
        return "partial"
    return "missing"


def workflow_stage_status(
    run_dir: Path,
    seed_report: dict[str, Any],
    leakage_qc: dict[str, Any],
    prediction_exports: dict[str, Any],
    paper_outputs: dict[str, Any],
) -> list[dict[str, Any]]:
    summary_path = run_dir / "results" / "tables" / "summary.json"
    final_summary = read_json(summary_path)
    final_candidate = final_summary.get("final_candidate", {})
    delta_seed_status = _seed_stage_status(seed_report, "delta")
    classifier_seed_status = _seed_stage_status(seed_report, "classifier")
    regression_seed_status = _seed_stage_status(seed_report, "regression")
    prediction_status = _prediction_stage_status(prediction_exports)
    leakage_status = _leakage_stage_status(leakage_qc)
    paper_outputs_status = _paper_outputs_stage_status(paper_outputs)
    return [
        {
            "stage": "configs/seeds/run folders/results registry",
            "status": "done",
            "evidence": _relative(run_dir / "results" / "run_state.json"),
            "note": "Run config and result tables exist.",
        },
        {
            "stage": "pairing/preprocessing/split/leakage QC",
            "status": leakage_status,
            "evidence": "qc/leakage_qc_report.*",
            "note": "Finalizer generated split-overlap checks.",
        },
        {
            "stage": "delta Optuna and best selection",
            "status": "done",
            "evidence": str(final_candidate.get("checkpoint_path", "")),
            "note": f"Final candidate: {final_candidate.get('model_type')} trial {final_candidate.get('delta_trial_number')}.",
        },
        {
            "stage": "delta >=5 seed mean/std",
            "status": delta_seed_status,
            "evidence": "seed_summaries/delta_seed_summary.csv",
            "note": "Existing stability files are summarized; five distinct training seeds are required for full pass.",
        },
        {
            "stage": "discriminator/domain-gap Optuna and screening",
            "status": "done",
            "evidence": _relative(run_dir / CLASSIFICATION_CANDIDATES),
            "note": "Classifier candidate summaries and fixed split exist.",
        },
        {
            "stage": "discriminator >=5 seed mean/std",
            "status": classifier_seed_status,
            "evidence": "seed_summaries/classifier_seed_summary.csv",
            "note": "Existing classifier seed stability uses fewer than five training seeds.",
        },
        {
            "stage": "corrected large simulated export",
            "status": "done" if final_candidate.get("improved_simulated_v2_dill") else "partial",
            "evidence": str(final_candidate.get("improved_simulated_v2_dill", "")),
            "note": "Final corrected simulated_v2 dill exists in run final folder.",
        },
        {
            "stage": "regression Optuna and set comparison",
            "status": "done",
            "evidence": _relative(run_dir / REGRESSION_BEST_TRIALS),
            "note": "Regression study summaries exist for real, raw simulated pretrain, improved pretrain, and mixed train scenarios.",
        },
        {
            "stage": "regression >=5 seed mean/std",
            "status": regression_seed_status,
            "evidence": "seed_summaries/regression_seed_summary.csv",
            "note": "Existing regression seed stability uses fewer than five training seeds.",
        },
        {
            "stage": "regression predictions per sample",
            "status": prediction_status,
            "evidence": "predictions/regression_test_predictions.csv",
            "note": (
                "Finalizer exports test predictions from saved checkpoints; "
                f"{prediction_exports.get('successful_rows', 0)} rows succeeded and "
                f"{prediction_exports.get('failed_rows', 0)} rows failed."
            ),
        },
        {
            "stage": "figures and workflow graph",
            "status": paper_outputs_status,
            "evidence": "paper_outputs/paper_outputs_manifest.csv",
            "note": (
                f"Packaged {paper_outputs.get('figure_count', 0)} figure files and "
                f"{paper_outputs.get('workflow_graph_count', 0)} workflow graph source files."
            ),
        },
        {
            "stage": "archive/configs/commands/commit/environment",
            "status": "done",
            "evidence": "archive/final_workflow_archive_manifest.json",
            "note": "Finalizer writes archive manifest, environment, command log, and an optional zip package.",
        },
    ]


def build_archive(output_dir: Path, generated: dict[str, Any], *, write_zip: bool) -> dict[str, Any]:
    manifest_path = output_dir / "archive" / "final_workflow_archive_manifest.json"
    zip_path = output_dir / "archive" / "final_workflow_artifacts.zip"
    archive_paths = {
        "archive_manifest": _relative(manifest_path),
        "archive_zip": _relative(zip_path) if write_zip else None,
        "archive_zip_written": write_zip,
    }
    if generated.get("archive") != archive_paths:
        generated = {**generated, "archive": archive_paths}
    write_json(manifest_path, generated)
    if write_zip:
        zip_path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(output_dir.rglob("*")):
                if path.is_file() and path != zip_path:
                    archive.write(path, path.relative_to(output_dir))
    return archive_paths


def build_audit_markdown(output_dir: Path, generated: dict[str, Any]) -> Path:
    stage_rows = read_csv(output_dir / "paper_tables" / "workflow_stage_status.csv")
    text = (
        "# Workflow Completion Audit\n\n"
        f"Generated at `{generated['created_at_utc']}` from `{generated['run_dir']}`.\n\n"
        "## Stage Status\n\n"
        + _markdown_table(stage_rows, ["stage", "status", "evidence", "note"])
        + "\n\n"
        "## Key Outputs\n\n"
        f"- Leakage QC: `{generated['leakage_qc']['markdown']}`\n"
        f"- Seed contract: `{generated['seed_reports']['contract_markdown']}`\n"
        f"- Regression predictions: `{generated.get('prediction_exports', {}).get('predictions_csv', 'not generated')}`\n"
        f"- Paper outputs: `{generated['paper_outputs']['manifest_markdown']}`\n"
        f"- Archive zip: `{generated['archive'].get('archive_zip') or 'not written'}`\n"
    )
    return write_text(output_dir / "workflow_completion_audit.md", text)


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve()
    output_dir = args.output_dir or run_dir / "results" / DEFAULT_OUTPUT_DIRNAME
    resource_preflight = require_resource_preflight(
        output_paths={"workflow_completion_output": output_dir},
        min_free_disk_gb=args.min_free_disk_gb,
        min_available_ram_gb=args.min_available_ram_gb,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    write_json(output_dir / "resource_preflight.json", resource_preflight)

    run_state = load_run_state(run_dir)
    env_files = command_and_environment_files(
        output_dir,
        run_dir,
        include_work_log=args.artifact_retention == "full",
    )
    leakage_qc = build_leakage_report(run_dir, output_dir)
    seed_reports = build_seed_reports(output_dir, min_seeds=args.min_seeds)
    prediction_exports: dict[str, Any] = {"skipped": True}
    if not args.skip_predictions:
        prediction_exports = build_prediction_exports(run_dir, output_dir, scope=args.prediction_scope)

    generated: dict[str, Any] = {
        "created_at_utc": datetime.now(tz=UTC).isoformat(),
        "run_dir": _relative(run_dir),
        "artifact_retention": args.artifact_retention,
        "resource_preflight": resource_preflight,
        "run_state": {
            "started_at_utc": run_state.get("started_at_utc"),
            "finished_at_utc": run_state.get("finished_at_utc"),
            "stop_reason": run_state.get("stop_reason"),
            "stop_iteration": run_state.get("stop_iteration"),
            "config": run_state.get("config", {}),
        },
        "environment": env_files,
        "leakage_qc": leakage_qc,
        "seed_reports": seed_reports,
        "prediction_exports": prediction_exports,
    }
    paper_outputs = build_paper_output_artifacts(output_dir)
    generated["paper_outputs"] = paper_outputs
    paper_tables = build_paper_tables(run_dir, output_dir, seed_reports, leakage_qc, prediction_exports, paper_outputs)
    generated["paper_tables"] = paper_tables
    archive_manifest = output_dir / "archive" / "final_workflow_archive_manifest.json"
    archive_zip = output_dir / "archive" / "final_workflow_artifacts.zip"
    generated["archive"] = {
        "archive_manifest": _relative(archive_manifest),
        "archive_zip": _relative(archive_zip) if args.write_archive_zip else None,
        "archive_zip_written": args.write_archive_zip,
    }
    audit_markdown = build_audit_markdown(output_dir, generated)
    generated["audit_markdown"] = _relative(audit_markdown)
    audit_json = output_dir / "workflow_completion_audit.json"
    generated["audit_json"] = _relative(audit_json)
    write_json(audit_json, generated)
    build_archive(output_dir, generated, write_zip=args.write_archive_zip)
    print(_relative(output_dir))


if __name__ == "__main__":
    main()
