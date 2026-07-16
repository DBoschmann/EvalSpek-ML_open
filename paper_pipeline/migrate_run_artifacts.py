from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.training import DETAILED_DELTA_ARTIFACT_FILENAMES, compact_delta_metrics_payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Migrate an existing paper-pipeline run to minimal artifact retention.")
    parser.add_argument("--run-dir", type=Path, default=None, help="Pipeline run directory. Defaults to latest data/full_pipeline_runs manifest run.")
    parser.add_argument("--apply", action="store_true", help="Apply deletions and JSON compaction. Without this, only reports the plan.")
    parser.add_argument("--write-dry-run-report", action="store_true", help="Write artifact_migration_dry_run.json during dry runs.")
    parser.add_argument(
        "--keep-unmanifested-candidates",
        action="store_true",
        help="Keep candidate directories that are not recorded in pipeline_manifest.json.",
    )
    return parser.parse_args()


def latest_manifest_run_dir() -> Path:
    roots = sorted(
        (PROJECT_ROOT / "data" / "full_pipeline_runs").glob("*/pipeline_manifest.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not roots:
        raise FileNotFoundError("No pipeline_manifest.json found under data/full_pipeline_runs.")
    return roots[0].parent


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def path_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        return path.stat().st_size
    return sum(child.stat().st_size for child in path.rglob("*") if child.is_file())


def remove_path(path: Path, *, reason: str, apply: bool, records: list[dict[str, Any]], protected: set[Path]) -> None:
    if not path.exists():
        return
    resolved = path.resolve()
    if resolved in protected:
        return
    size_bytes = path_size_bytes(path)
    artifact_type = "directory" if path.is_dir() else "file"
    if apply:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    records.append(
        {
            "action": "removed" if apply else "would_remove",
            "path": relative(path),
            "artifact_type": artifact_type,
            "size_bytes": size_bytes,
            "reason": reason,
        }
    )


def compact_json_file(path: Path, *, apply: bool, records: list[dict[str, Any]]) -> None:
    if not path.exists():
        return
    payload = read_json(path)
    compacted = compact_delta_metrics_payload(payload)
    if compacted == payload:
        return
    before_bytes = path.stat().st_size
    encoded = json.dumps(compacted, indent=2, sort_keys=True).encode("utf-8")
    if apply:
        path.write_bytes(encoded)
    records.append(
        {
            "action": "compacted" if apply else "would_compact",
            "path": relative(path),
            "artifact_type": "file",
            "size_bytes_before": before_bytes,
            "size_bytes_after": len(encoded),
            "size_bytes": max(0, before_bytes - len(encoded)),
            "reason": "drop detailed sample_metrics from summary JSON",
        }
    )


def compact_delta_run_dir(run_dir: Path, *, apply: bool, records: list[dict[str, Any]], protected: set[Path]) -> None:
    for name in ("metrics.json", "trial_summary.json", "retrain_summary.json"):
        compact_json_file(run_dir / name, apply=apply, records=records)
    for name in DETAILED_DELTA_ARTIFACT_FILENAMES:
        remove_path(
            run_dir / name,
            reason="detailed per-sample/channel delta diagnostics are regenerable from the checkpoint and input dills",
            apply=apply,
            records=records,
            protected=protected,
        )
    remove_path(
        run_dir / "figures",
        reason="diagnostic delta figures are regenerable and omitted by minimal retention",
        apply=apply,
        records=records,
        protected=protected,
    )


def candidate_dir_from_payload(payload: dict[str, Any]) -> Path:
    checkpoint = payload.get("checkpoint_path")
    if isinstance(checkpoint, str) and checkpoint:
        path = repo_path(checkpoint)
        if path.name:
            return path.parent.parent
    for key in ("improved_root_dill", "next_pair_dill", "improved_pair_simulated_dill"):
        value = payload.get(key)
        if isinstance(value, str) and value:
            path = repo_path(value)
            return path.parent if path.parent.name.startswith("candidate_") else path.parent.parent
    raise ValueError(f"Cannot infer candidate directory from payload: {payload}")


def selected_candidate_payload(iteration: dict[str, Any]) -> dict[str, Any] | None:
    model_type = iteration.get("selected_candidate_model_type")
    trial_number = iteration.get("selected_candidate_trial_number")
    for candidate in iteration.get("candidates", []):
        if not isinstance(candidate, dict):
            continue
        if candidate.get("model_type") == model_type and candidate.get("delta_trial_number") == trial_number:
            return candidate
    return None


def manifest_candidates(manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], set[Path], set[Path]]:
    candidates: list[dict[str, Any]] = []
    selected_dirs: set[Path] = set()
    protected_paths: set[Path] = set()
    for iteration in manifest.get("iterations", []):
        if not isinstance(iteration, dict):
            continue
        selected = selected_candidate_payload(iteration)
        for candidate in iteration.get("candidates", []):
            if isinstance(candidate, dict):
                candidates.append(candidate)
        if selected is None:
            continue
        selected_dirs.add(candidate_dir_from_payload(selected).resolve())
        for key in ("checkpoint_path", "improved_root_dill", "next_pair_dill"):
            value = selected.get(key)
            if isinstance(value, str) and value:
                protected_paths.add(repo_path(value).resolve())
    final_candidate = manifest.get("final_candidate")
    if isinstance(final_candidate, dict):
        for key in ("checkpoint_path", "improved_root_dill", "improved_simulated_v2_dill"):
            value = final_candidate.get(key)
            if isinstance(value, str) and value:
                protected_paths.add(repo_path(value).resolve())
    return candidates, selected_dirs, protected_paths


def migrate_run_artifacts(
    run_dir: Path,
    *,
    apply: bool,
    write_dry_run_report: bool = False,
    keep_unmanifested_candidates: bool = False,
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    manifest_path = run_dir / "pipeline_manifest.json"
    manifest = read_json(manifest_path)
    candidates, selected_dirs, protected = manifest_candidates(manifest)
    manifest_candidate_dirs = {candidate_dir_from_payload(candidate).resolve() for candidate in candidates}
    records: list[dict[str, Any]] = []

    for trial_dir in sorted(run_dir.glob("iteration_*/delta_studies/*/trials/trial_*")):
        if not trial_dir.is_dir():
            continue
        compact_delta_run_dir(trial_dir, apply=apply, records=records, protected=protected)
        remove_path(
            trial_dir / "best_model.pt",
            reason="Optuna trial checkpoint is not required; trial_config, trial_summary, study.db, and selected retrain checkpoint reproduce results",
            apply=apply,
            records=records,
            protected=protected,
        )
    for figures_dir in sorted(run_dir.glob("iteration_*/delta_studies/*/figures")):
        remove_path(
            figures_dir,
            reason="study-level diagnostic figures are regenerable and omitted by minimal retention",
            apply=apply,
            records=records,
            protected=protected,
        )

    for candidate in candidates:
        candidate_dir = candidate_dir_from_payload(candidate)
        is_selected = candidate_dir.resolve() in selected_dirs
        compact_delta_run_dir(candidate_dir / "delta_retrain", apply=apply, records=records, protected=protected)
        remove_path(
            candidate_dir / "classification_data.dill",
            reason="classification input dill is derived from real dill plus improved simulated root dill",
            apply=apply,
            records=records,
            protected=protected,
        )
        remove_path(
            candidate_dir / "current_pair_simulated.dill",
            reason="transient pair-simulated correction input is derived from the current pair dill",
            apply=apply,
            records=records,
            protected=protected,
        )
        improved_pair = candidate.get("improved_pair_simulated_dill")
        if isinstance(improved_pair, str) and improved_pair:
            remove_path(
                repo_path(improved_pair),
                reason="pair-simulated corrected dill is represented by next_pair_dill under minimal retention",
                apply=apply,
                records=records,
                protected=protected,
            )
        if not is_selected:
            for key in ("checkpoint_path", "improved_root_dill", "next_pair_dill"):
                value = candidate.get(key)
                if isinstance(value, str) and value:
                    remove_path(
                        repo_path(value),
                        reason="non-selected candidate artifact is not required after iteration selection",
                        apply=apply,
                        records=records,
                        protected=protected,
                    )

    if not keep_unmanifested_candidates:
        for candidate_dir in sorted(run_dir.glob("iteration_*/candidate_*")):
            if candidate_dir.resolve() not in manifest_candidate_dirs:
                remove_path(
                    candidate_dir,
                    reason="candidate directory is not recorded in pipeline_manifest.json and is treated as partial run state",
                    apply=apply,
                    records=records,
                    protected=protected,
                )

    summary = {
        "created_at_utc": datetime.now(UTC).isoformat(),
        "run_dir": relative(run_dir),
        "mode": "applied" if apply else "dry_run",
        "artifact_retention": "minimal",
        "manifest_iterations": len(manifest.get("iterations", [])),
        "manifest_candidate_count": len(candidates),
        "selected_candidate_count": len(selected_dirs),
        "protected_paths": sorted(relative(path) for path in protected),
        "record_count": len(records),
        "bytes_reclaimed_or_planned": sum(int(row.get("size_bytes", 0)) for row in records),
        "records": records,
    }
    report_path = run_dir / ("artifact_migration_summary.json" if apply else "artifact_migration_dry_run.json")
    if apply or write_dry_run_report:
        write_json(report_path, summary)

    if apply:
        event = {
            "created_at_utc": summary["created_at_utc"],
            "artifact_retention": "minimal",
            "report_path": relative(report_path),
            "record_count": summary["record_count"],
            "bytes_reclaimed": summary["bytes_reclaimed_or_planned"],
        }
        manifest["artifact_retention"] = "minimal"
        migrations = manifest.setdefault("artifact_migrations", [])
        if not isinstance(migrations, list):
            raise ValueError("pipeline_manifest.json field 'artifact_migrations' must be a list when present.")
        migrations.append(event)
        write_json(manifest_path, manifest)

    return summary


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve() if args.run_dir is not None else latest_manifest_run_dir()
    summary = migrate_run_artifacts(
        run_dir,
        apply=args.apply,
        write_dry_run_report=args.write_dry_run_report,
        keep_unmanifested_candidates=args.keep_unmanifested_candidates,
    )
    gib = float(summary["bytes_reclaimed_or_planned"]) / (1024.0**3)
    print(
        f"{summary['mode']}: {summary['record_count']} records, "
        f"{gib:.2f} GiB {'reclaimed' if args.apply else 'planned'}"
    )
    if args.apply or args.write_dry_run_report:
        print(run_dir / ("artifact_migration_summary.json" if args.apply else "artifact_migration_dry_run.json"))


if __name__ == "__main__":
    main()
