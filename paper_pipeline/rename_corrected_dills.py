from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from data_generation.apply_correction import corrected_dill_output_path
from paper_pipeline.migrate_run_artifacts import candidate_dir_from_payload, latest_manifest_run_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Rename existing paper-pipeline corrected dill outputs from repeated improved_ prefixes "
            "to trial-tagged names and update run-local JSON references."
        )
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help="Pipeline run directory. Defaults to latest data/full_pipeline_runs manifest run.",
    )
    parser.add_argument("--apply", action="store_true", help="Apply renames and JSON reference updates.")
    parser.add_argument(
        "--allow-active-run",
        action="store_true",
        help="Allow mutation even if a matching pipeline process appears active.",
    )
    parser.add_argument(
        "--write-dry-run-report",
        action="store_true",
        help="Write corrected_dill_rename_dry_run.json during dry runs.",
    )
    return parser.parse_args()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


def relative(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(PROJECT_ROOT.resolve()))
    except ValueError:
        return str(path)


def repo_path(path_value: str | Path) -> Path:
    path = Path(path_value)
    return path if path.is_absolute() else PROJECT_ROOT / path


def selected_candidate_payload(iteration: dict[str, Any]) -> dict[str, Any] | None:
    model_type = iteration.get("selected_candidate_model_type")
    trial_number = iteration.get("selected_candidate_trial_number")
    for candidate in iteration.get("candidates", []):
        if not isinstance(candidate, dict):
            continue
        if candidate.get("model_type") == model_type and candidate.get("delta_trial_number") == trial_number:
            return candidate
    return None


def active_run_processes(run_dir: Path, manifest: dict[str, Any]) -> list[dict[str, str]]:
    pipeline_name = str(manifest.get("pipeline_name") or run_dir.name)
    needles = {pipeline_name, str(run_dir), relative(run_dir)}
    try:
        output = subprocess.check_output(["ps", "-eo", "pid=,cmd="], text=True, cwd=PROJECT_ROOT)
    except (OSError, subprocess.SubprocessError):
        return []

    matches: list[dict[str, str]] = []
    for line in output.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        pid, _, command = stripped.partition(" ")
        if "rename_corrected_dills.py" in command:
            continue
        if "run_paper_pipeline.py" not in command and "data_generation/optuna_study.py" not in command:
            continue
        if any(needle and needle in command for needle in needles):
            matches.append({"pid": pid, "command": command})
    return matches


def _manifest_candidates(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for iteration in manifest.get("iterations", []):
        if not isinstance(iteration, dict):
            continue
        for candidate in iteration.get("candidates", []):
            if isinstance(candidate, dict):
                candidates.append(candidate)
    final_candidate = manifest.get("final_candidate")
    if isinstance(final_candidate, dict):
        candidates.append(final_candidate)
    return candidates


def _trial_tag(candidate: dict[str, Any]) -> str:
    trial_number = candidate.get("delta_trial_number")
    if trial_number is None:
        trial_number = candidate.get("selected_candidate_trial_number")
    if trial_number is None:
        raise ValueError(f"Cannot infer trial number for candidate: {candidate}")
    return f"trial_{int(trial_number):04d}"


def _candidate_corrected_dirs(candidate: dict[str, Any]) -> set[Path]:
    dirs: set[Path] = set()
    for key in ("improved_root_dill", "improved_pair_simulated_dill", "improved_simulated_v2_dill"):
        value = candidate.get(key)
        if isinstance(value, str) and value:
            dirs.add(repo_path(value).parent)
    try:
        candidate_dir = candidate_dir_from_payload(candidate)
    except (KeyError, ValueError):
        candidate_dir = None
    if candidate_dir is not None:
        dirs.add(candidate_dir / "corrected_root")
    return dirs


def planned_renames(manifest: dict[str, Any]) -> list[dict[str, Any]]:
    seen: set[Path] = set()
    plans: list[dict[str, Any]] = []
    for candidate in _manifest_candidates(manifest):
        tag = _trial_tag(candidate)
        for corrected_dir in sorted(_candidate_corrected_dirs(candidate)):
            if not corrected_dir.exists():
                continue
            for old_path in sorted(corrected_dir.glob("*.dill")):
                resolved = old_path.resolve()
                if resolved in seen:
                    continue
                seen.add(resolved)
                new_path = corrected_dill_output_path(old_path, old_path.parent, output_name_tag=tag)
                if new_path.resolve() == resolved:
                    continue
                plans.append(
                    {
                        "old_path": old_path,
                        "new_path": new_path,
                        "trial_tag": tag,
                        "size_bytes": old_path.stat().st_size,
                    }
                )
    return plans


def _replacement_strings(old_path: Path, new_path: Path) -> dict[str, str]:
    old_abs = str(old_path.resolve())
    new_abs = str(new_path.resolve())
    old_rel = relative(old_path)
    new_rel = relative(new_path)
    replacements = {
        old_abs: new_abs,
        old_rel: new_rel,
        f"./{old_rel}": f"./{new_rel}",
    }
    return {old: new for old, new in replacements.items() if old != new}


def _replace_json_paths(payload: Any, replacements: dict[str, str]) -> tuple[Any, int]:
    if isinstance(payload, str):
        replacement = replacements.get(payload)
        return (replacement, 1) if replacement is not None else (payload, 0)
    if isinstance(payload, list):
        changed = 0
        items = []
        for item in payload:
            updated, count = _replace_json_paths(item, replacements)
            items.append(updated)
            changed += count
        return items, changed
    if isinstance(payload, dict):
        changed = 0
        updated_dict: dict[str, Any] = {}
        for key, value in payload.items():
            updated, count = _replace_json_paths(value, replacements)
            updated_dict[str(key)] = updated
            changed += count
        return updated_dict, changed
    return payload, 0


def update_json_references(run_dir: Path, replacements: dict[str, str], *, apply: bool) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    if not replacements:
        return records
    for path in sorted(run_dir.rglob("*.json")):
        try:
            payload = read_json(path)
        except json.JSONDecodeError:
            continue
        updated, count = _replace_json_paths(payload, replacements)
        if count == 0:
            continue
        if apply:
            write_json(path, updated)
        records.append(
            {
                "action": "updated_json_references" if apply else "would_update_json_references",
                "path": relative(path),
                "replacement_count": count,
            }
        )
    return records


def rename_corrected_dills(
    run_dir: Path,
    *,
    apply: bool,
    allow_active_run: bool = False,
    write_dry_run_report: bool = False,
) -> dict[str, Any]:
    run_dir = run_dir.resolve()
    manifest_path = run_dir / "pipeline_manifest.json"
    manifest = read_json(manifest_path)
    active_processes = active_run_processes(run_dir, manifest)
    if apply and active_processes and not allow_active_run:
        raise RuntimeError(
            "Refusing to rename manifest-referenced dills while the pipeline appears active. "
            "Wait for the run to finish, or pass --allow-active-run if you have stopped all consumers."
        )

    plans = planned_renames(manifest)
    for plan in plans:
        new_path = Path(plan["new_path"])
        old_path = Path(plan["old_path"])
        if new_path.exists() and new_path.resolve() != old_path.resolve():
            raise FileExistsError(f"Refusing to overwrite existing corrected dill: {new_path}")

    replacements: dict[str, str] = {}
    rename_records: list[dict[str, Any]] = []
    for plan in plans:
        old_path = Path(plan["old_path"])
        new_path = Path(plan["new_path"])
        replacements.update(_replacement_strings(old_path, new_path))
        if apply:
            new_path.parent.mkdir(parents=True, exist_ok=True)
            old_path.rename(new_path)
        rename_records.append(
            {
                "action": "renamed" if apply else "would_rename",
                "old_path": relative(old_path),
                "new_path": relative(new_path),
                "trial_tag": str(plan["trial_tag"]),
                "size_bytes": int(plan["size_bytes"]),
            }
        )

    json_records = update_json_references(run_dir, replacements, apply=apply)
    created_at_utc = datetime.now(UTC).isoformat()
    summary = {
        "created_at_utc": created_at_utc,
        "run_dir": relative(run_dir),
        "mode": "applied" if apply else "dry_run",
        "active_processes": active_processes,
        "rename_count": len(rename_records),
        "json_file_update_count": len(json_records),
        "bytes_renamed_or_planned": sum(int(record["size_bytes"]) for record in rename_records),
        "records": rename_records + json_records,
    }
    report_path = run_dir / ("corrected_dill_rename_summary.json" if apply else "corrected_dill_rename_dry_run.json")
    if apply:
        event = {
            "created_at_utc": created_at_utc,
            "report_path": relative(report_path),
            "rename_count": len(rename_records),
            "json_file_update_count": len(json_records),
        }
        manifest = read_json(manifest_path)
        renames = manifest.setdefault("corrected_dill_renames", [])
        if not isinstance(renames, list):
            raise ValueError("pipeline_manifest.json field 'corrected_dill_renames' must be a list when present.")
        renames.append(event)
        write_json(manifest_path, manifest)
        write_json(report_path, summary)
    elif write_dry_run_report:
        write_json(report_path, summary)
    return summary


def main() -> None:
    args = parse_args()
    run_dir = args.run_dir.resolve() if args.run_dir is not None else latest_manifest_run_dir()
    summary = rename_corrected_dills(
        run_dir,
        apply=args.apply,
        allow_active_run=args.allow_active_run,
        write_dry_run_report=args.write_dry_run_report,
    )
    gib = float(summary["bytes_renamed_or_planned"]) / (1024.0**3)
    print(
        f"{summary['mode']}: {summary['rename_count']} dill renames, "
        f"{summary['json_file_update_count']} JSON files, {gib:.2f} GiB touched"
    )
    if summary["active_processes"]:
        print(f"active_processes={len(summary['active_processes'])}")
    if args.apply or args.write_dry_run_report:
        print(run_dir / ("corrected_dill_rename_summary.json" if args.apply else "corrected_dill_rename_dry_run.json"))


if __name__ == "__main__":
    main()
