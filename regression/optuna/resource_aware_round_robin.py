from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TextIO

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from regression.data.scenarios import REGRESSION_AND_RECONSTRUCTION_ALGORITHMS, REGRESSION_ONLY_ALGORITHMS
from regression.utils.paths import LOGS_DIR, REGRESSION_V2_CHECKPOINTS_DIR, ensure_dir


DEFAULT_SCENARIOS = (
    "real_only",
    "simulated_pretrain_real_finetune",
    "improved_simulated_pretrain_real_finetune",
    "improved_simulated_mixed_real_train",
)


@dataclass(frozen=True)
class ResourceProfile:
    kind: str
    host_ram_gb: float
    gpu_vram_gb: float


@dataclass(frozen=True)
class ResourceSnapshot:
    available_ram_gb: float
    gpu_free_gb: dict[int, float]


@dataclass(frozen=True)
class JobSpec:
    scenario: str
    algorithm: str
    resource_profile: ResourceProfile

    @property
    def job_name(self) -> str:
        return f"{self.scenario}__{self.algorithm}"


@dataclass
class RunningJob:
    job: JobSpec
    process: subprocess.Popen[str]
    log_handle: TextIO
    log_path: Path
    gpu_index: int | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch disjoint regression round-robin workers while respecting RAM and GPU headroom.")
    parser.add_argument("--version", type=str, default=None)
    parser.add_argument("--studies-root", type=Path, default=REGRESSION_V2_CHECKPOINTS_DIR / "studies_resource_aware")
    parser.add_argument("--warmstart-studies-root", type=Path, default=REGRESSION_V2_CHECKPOINTS_DIR / "studies_full")
    parser.add_argument("--scenarios", nargs="*", default=list(DEFAULT_SCENARIOS))
    parser.add_argument("--algorithms", nargs="*", default=[*REGRESSION_ONLY_ALGORITHMS, *REGRESSION_AND_RECONSTRUCTION_ALGORITHMS])
    parser.add_argument("--reconstruction-metrics", nargs="*", default=None)
    parser.add_argument("--feature-mode", choices=["counts_only", "peak_only", "counts_peak_fused"], default="counts_only")
    parser.add_argument("--n-trials", type=int, default=10)
    parser.add_argument("--target-total-trials", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-first", dest="smoke_first", action="store_true")
    parser.add_argument("--no-smoke-first", dest="smoke_first", action="store_false")
    parser.add_argument("--smoke-only", action="store_true", default=False)
    parser.add_argument("--smoke-max-real", type=int, default=64)
    parser.add_argument("--smoke-max-pretrain", type=int, default=128)
    parser.add_argument("--pretrain-epochs", type=int, default=50)
    parser.add_argument("--finetune-epochs", type=int, default=200)
    parser.add_argument("--patience", type=int, default=50)
    parser.add_argument("--max-trial-minutes", type=float, default=30.0)
    parser.add_argument("--min-finetune-epochs-before-prune", type=int, default=0)
    parser.add_argument("--min-finetune-epochs-before-early-stop", type=int, default=0)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--validation-fraction", type=float, default=0.1)
    parser.add_argument("--channel-start", type=int, default=100)
    parser.add_argument("--channel-stop", type=int, default=12800)
    parser.add_argument("--poll-seconds", type=float, default=15.0)
    parser.add_argument("--system-ram-headroom-gb", type=float, default=8.0)
    parser.add_argument("--gpu-vram-headroom-gb", type=float, default=2.0)
    parser.add_argument("--max-cpu-workers", type=int, default=2)
    parser.add_argument("--max-gpu-workers-per-gpu", type=int, default=1)
    parser.add_argument("--classical-host-ram-gb", type=float, default=3.0)
    parser.add_argument("--direct-neural-host-ram-gb", type=float, default=6.0)
    parser.add_argument("--reconstructive-host-ram-gb", type=float, default=8.0)
    parser.add_argument("--cpu-torch-host-ram-gb", type=float, default=10.0)
    parser.add_argument("--direct-neural-gpu-vram-gb", type=float, default=4.0)
    parser.add_argument("--reconstructive-gpu-vram-gb", type=float, default=8.0)
    parser.add_argument("--log-dir", type=Path, default=LOGS_DIR / "resource_aware_round_robin")
    parser.set_defaults(smoke_first=True)
    return parser.parse_args()


def _available_ram_gb_from_proc_meminfo() -> float:
    mem_available_kb = None
    with Path("/proc/meminfo").open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.startswith("MemAvailable:"):
                mem_available_kb = float(line.split()[1])
                break
    if mem_available_kb is None:
        raise RuntimeError("Could not read MemAvailable from /proc/meminfo.")
    return mem_available_kb / (1024.0 * 1024.0)


def _parse_nvidia_smi_memory_csv(output: str) -> dict[int, tuple[float, float]]:
    rows: dict[int, tuple[float, float]] = {}
    for index, raw_line in enumerate(output.splitlines()):
        line = raw_line.strip()
        if not line:
            continue
        total_text, used_text = [part.strip() for part in line.split(",", maxsplit=1)]
        total_gb = float(total_text) / 1024.0
        used_gb = float(used_text) / 1024.0
        rows[index] = (total_gb, used_gb)
    return rows


def _query_gpu_memory() -> dict[int, float]:
    try:
        completed = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=memory.total,memory.used",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
        )
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {}
    parsed = _parse_nvidia_smi_memory_csv(completed.stdout)
    return {index: max(0.0, total_gb - used_gb) for index, (total_gb, used_gb) in parsed.items()}


def _resource_snapshot() -> ResourceSnapshot:
    return ResourceSnapshot(
        available_ram_gb=_available_ram_gb_from_proc_meminfo(),
        gpu_free_gb=_query_gpu_memory(),
    )


def _algorithm_resource_profile(algorithm: str, *, gpu_available: bool, args: argparse.Namespace) -> ResourceProfile:
    if algorithm in REGRESSION_ONLY_ALGORITHMS:
        if algorithm in {"ridge", "random_forest", "svm", "xgboost"}:
            return ResourceProfile(kind="cpu_classical", host_ram_gb=float(args.classical_host_ram_gb), gpu_vram_gb=0.0)
        if gpu_available:
            return ResourceProfile(kind="gpu_direct", host_ram_gb=float(args.direct_neural_host_ram_gb), gpu_vram_gb=float(args.direct_neural_gpu_vram_gb))
        return ResourceProfile(kind="cpu_torch", host_ram_gb=float(args.cpu_torch_host_ram_gb), gpu_vram_gb=0.0)
    if algorithm in REGRESSION_AND_RECONSTRUCTION_ALGORITHMS:
        if gpu_available:
            return ResourceProfile(
                kind="gpu_reconstructive",
                host_ram_gb=float(args.reconstructive_host_ram_gb),
                gpu_vram_gb=float(args.reconstructive_gpu_vram_gb),
            )
        return ResourceProfile(kind="cpu_torch", host_ram_gb=float(args.cpu_torch_host_ram_gb), gpu_vram_gb=0.0)
    raise KeyError(f"Unknown algorithm '{algorithm}'.")


def build_job_specs(args: argparse.Namespace, *, gpu_available: bool) -> list[JobSpec]:
    jobs: list[JobSpec] = []
    for scenario in args.scenarios:
        for algorithm in args.algorithms:
            jobs.append(
                JobSpec(
                    scenario=scenario,
                    algorithm=algorithm,
                    resource_profile=_algorithm_resource_profile(algorithm, gpu_available=gpu_available, args=args),
                )
            )
    return jobs


def _gpu_worker_counts(running_jobs: list[RunningJob]) -> dict[int, int]:
    counts: dict[int, int] = {}
    for job in running_jobs:
        if job.gpu_index is not None:
            counts[job.gpu_index] = counts.get(job.gpu_index, 0) + 1
    return counts


def _cpu_worker_count(running_jobs: list[RunningJob]) -> int:
    return sum(1 for job in running_jobs if job.gpu_index is None)


def _available_ram_after_reservations(
    snapshot: ResourceSnapshot,
    *,
    reserved_ram_gb: float,
    args: argparse.Namespace,
) -> float:
    return snapshot.available_ram_gb - reserved_ram_gb - float(args.system_ram_headroom_gb)


def _effective_gpu_free_gb(
    snapshot: ResourceSnapshot,
    *,
    gpu_index: int,
    reserved_gpu_gb: dict[int, float],
    args: argparse.Namespace,
) -> float:
    return snapshot.gpu_free_gb[gpu_index] - reserved_gpu_gb.get(gpu_index, 0.0) - float(args.gpu_vram_headroom_gb)


def _describe_job_blockers(
    job: JobSpec,
    snapshot: ResourceSnapshot,
    running_jobs: list[RunningJob],
    *,
    reserved_ram_gb: float,
    reserved_gpu_gb: dict[int, float],
    reserved_gpu_workers: dict[int, int],
    reserved_cpu_workers: int,
    args: argparse.Namespace,
) -> str:
    blockers: list[str] = []
    available_ram_after_reservations = _available_ram_after_reservations(
        snapshot,
        reserved_ram_gb=reserved_ram_gb,
        args=args,
    )
    if job.resource_profile.host_ram_gb > available_ram_after_reservations:
        blockers.append(
            "host RAM "
            f"{job.resource_profile.host_ram_gb:.1f} GB required > "
            f"{max(0.0, available_ram_after_reservations):.1f} GB available after "
            f"{float(args.system_ram_headroom_gb):.1f} GB headroom"
        )

    if job.resource_profile.kind in {"cpu_classical", "cpu_torch"}:
        cpu_workers_in_use = _cpu_worker_count(running_jobs) + reserved_cpu_workers
        if cpu_workers_in_use >= int(args.max_cpu_workers):
            blockers.append(f"CPU worker limit reached ({cpu_workers_in_use}/{int(args.max_cpu_workers)})")
        return "; ".join(blockers) if blockers else "CPU job is schedulable"

    if not snapshot.gpu_free_gb:
        blockers.append("no GPUs visible to scheduler")
        return "; ".join(blockers)

    worker_counts = _gpu_worker_counts(running_jobs)
    gpu_notes: list[str] = []
    for gpu_index, free_gb in sorted(snapshot.gpu_free_gb.items()):
        workers_in_use = worker_counts.get(gpu_index, 0) + reserved_gpu_workers.get(gpu_index, 0)
        effective_free_gb = _effective_gpu_free_gb(
            snapshot,
            gpu_index=gpu_index,
            reserved_gpu_gb=reserved_gpu_gb,
            args=args,
        )
        note_parts = [f"gpu{gpu_index}"]
        if workers_in_use >= int(args.max_gpu_workers_per_gpu):
            note_parts.append(f"workers {workers_in_use}/{int(args.max_gpu_workers_per_gpu)}")
        if effective_free_gb < job.resource_profile.gpu_vram_gb:
            note_parts.append(
                f"effective VRAM {max(0.0, effective_free_gb):.1f}/{job.resource_profile.gpu_vram_gb:.1f} GB"
            )
        if len(note_parts) > 1:
            gpu_notes.append(" ".join(note_parts))
        else:
            gpu_notes.append(f"gpu{gpu_index} free {free_gb:.1f} GB")

    if all(
        worker_counts.get(gpu_index, 0) + reserved_gpu_workers.get(gpu_index, 0) >= int(args.max_gpu_workers_per_gpu)
        for gpu_index in snapshot.gpu_free_gb
    ):
        blockers.append(
            "GPU worker limit reached on all visible GPUs ("
            + ", ".join(
                f"gpu{gpu_index}="
                f"{worker_counts.get(gpu_index, 0) + reserved_gpu_workers.get(gpu_index, 0)}/{int(args.max_gpu_workers_per_gpu)}"
                for gpu_index in sorted(snapshot.gpu_free_gb)
            )
            + ")"
        )
    elif all(
        _effective_gpu_free_gb(
            snapshot,
            gpu_index=gpu_index,
            reserved_gpu_gb=reserved_gpu_gb,
            args=args,
        ) < job.resource_profile.gpu_vram_gb
        for gpu_index in snapshot.gpu_free_gb
    ):
        blockers.append(
            f"insufficient effective VRAM on all visible GPUs ({', '.join(gpu_notes)})"
        )
    else:
        blockers.append(f"GPU constraints not met ({', '.join(gpu_notes)})")
    return "; ".join(blockers)


def _select_gpu_for_job(
    job: JobSpec,
    snapshot: ResourceSnapshot,
    running_jobs: list[RunningJob],
    reserved_ram_gb: float,
    reserved_gpu_gb: dict[int, float],
    reserved_gpu_workers: dict[int, int],
    args: argparse.Namespace,
) -> int | None:
    available_ram_after_reservations = _available_ram_after_reservations(
        snapshot,
        reserved_ram_gb=reserved_ram_gb,
        args=args,
    )
    if job.resource_profile.host_ram_gb > available_ram_after_reservations:
        return None

    if job.resource_profile.kind in {"cpu_classical", "cpu_torch"}:
        if _cpu_worker_count(running_jobs) >= int(args.max_cpu_workers):
            return None
        return None

    worker_counts = _gpu_worker_counts(running_jobs)
    candidates = sorted(snapshot.gpu_free_gb.items(), key=lambda item: item[1], reverse=True)
    for gpu_index, _free_gb in candidates:
        effective_free_gb = _effective_gpu_free_gb(
            snapshot,
            gpu_index=gpu_index,
            reserved_gpu_gb=reserved_gpu_gb,
            args=args,
        )
        if worker_counts.get(gpu_index, 0) + reserved_gpu_workers.get(gpu_index, 0) >= int(args.max_gpu_workers_per_gpu):
            continue
        if effective_free_gb >= job.resource_profile.gpu_vram_gb:
            return gpu_index
    return None


def _base_round_robin_command(args: argparse.Namespace) -> list[str]:
    command = [
        sys.executable,
        str(PROJECT_ROOT / "regression" / "optuna" / "round_robin_studies.py"),
        "--studies-root",
        str(args.studies_root),
        "--warmstart-studies-root",
        str(args.warmstart_studies_root),
        "--feature-mode",
        args.feature_mode,
        "--n-trials",
        str(args.n_trials),
        "--seed",
        str(args.seed),
        "--smoke-max-real",
        str(args.smoke_max_real),
        "--smoke-max-pretrain",
        str(args.smoke_max_pretrain),
        "--pretrain-epochs",
        str(args.pretrain_epochs),
        "--finetune-epochs",
        str(args.finetune_epochs),
        "--patience",
        str(args.patience),
        "--max-trial-minutes",
        str(args.max_trial_minutes),
        "--min-finetune-epochs-before-prune",
        str(args.min_finetune_epochs_before_prune),
        "--min-finetune-epochs-before-early-stop",
        str(args.min_finetune_epochs_before_early_stop),
        "--test-fraction",
        str(args.test_fraction),
        "--validation-fraction",
        str(args.validation_fraction),
        "--channel-start",
        str(args.channel_start),
        "--channel-stop",
        str(args.channel_stop),
    ]
    if args.version is not None:
        command.extend(["--version", args.version])
    if args.target_total_trials is not None:
        command.extend(["--target-total-trials", str(args.target_total_trials)])
    if args.reconstruction_metrics:
        command.extend(["--reconstruction-metrics", *args.reconstruction_metrics])
    command.append("--smoke-first" if args.smoke_first else "--no-smoke-first")
    if args.smoke_only:
        command.append("--smoke-only")
    return command


def _launch_job(job: JobSpec, *, gpu_index: int | None, args: argparse.Namespace) -> RunningJob:
    ensure_dir(args.log_dir)
    log_path = args.log_dir / f"{job.job_name}.log"
    log_handle = log_path.open("a", encoding="utf-8")
    command = _base_round_robin_command(args)
    command.extend(["--scenarios", job.scenario, "--algorithms", job.algorithm])
    if gpu_index is None:
        command.extend(["--device", "cpu"])
    else:
        command.extend(["--device", "cuda"])

    env = dict(os.environ)
    if gpu_index is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(gpu_index)

    print(f"Launching {job.job_name}: {' '.join(shlex.quote(part) for part in command)}")
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        env=env,
        stdout=log_handle,
        stderr=subprocess.STDOUT,
        text=True,
    )
    return RunningJob(job=job, process=process, log_handle=log_handle, log_path=log_path, gpu_index=gpu_index)


def _close_finished_jobs(running_jobs: list[RunningJob]) -> list[RunningJob]:
    still_running: list[RunningJob] = []
    for running in running_jobs:
        return_code = running.process.poll()
        if return_code is None:
            still_running.append(running)
            continue
        running.log_handle.close()
        if return_code != 0:
            raise RuntimeError(f"Worker {running.job.job_name} failed with exit code {return_code}. See {running.log_path}.")
        print(f"Finished {running.job.job_name}. Log: {running.log_path}")
    return still_running


def schedule_jobs(args: argparse.Namespace) -> None:
    initial_snapshot = _resource_snapshot()
    gpu_available = bool(initial_snapshot.gpu_free_gb)
    pending_jobs = build_job_specs(args, gpu_available=gpu_available)
    running_jobs: list[RunningJob] = []

    while pending_jobs or running_jobs:
        running_jobs = _close_finished_jobs(running_jobs)
        snapshot = _resource_snapshot()
        reserved_ram_gb = 0.0
        reserved_gpu_gb: dict[int, float] = {}
        reserved_gpu_workers: dict[int, int] = {}
        reserved_cpu_workers = 0
        launched_this_cycle = False
        next_pending: list[JobSpec] = []

        for job in pending_jobs:
            selected_gpu = _select_gpu_for_job(
                job,
                snapshot,
                running_jobs,
                reserved_ram_gb=reserved_ram_gb,
                reserved_gpu_gb=reserved_gpu_gb,
                reserved_gpu_workers=reserved_gpu_workers,
                args=args,
            )
            should_launch = False
            if job.resource_profile.kind in {"cpu_classical", "cpu_torch"}:
                should_launch = (
                    _cpu_worker_count(running_jobs) + reserved_cpu_workers
                ) < int(args.max_cpu_workers)
                available_ram_after_reservations = _available_ram_after_reservations(
                    snapshot,
                    reserved_ram_gb=reserved_ram_gb,
                    args=args,
                )
                should_launch = should_launch and job.resource_profile.host_ram_gb <= available_ram_after_reservations
            else:
                should_launch = selected_gpu is not None

            if not should_launch:
                next_pending.append(job)
                continue

            launched = _launch_job(job, gpu_index=selected_gpu, args=args)
            running_jobs.append(launched)
            launched_this_cycle = True
            reserved_ram_gb += job.resource_profile.host_ram_gb
            if selected_gpu is not None:
                reserved_gpu_gb[selected_gpu] = reserved_gpu_gb.get(selected_gpu, 0.0) + job.resource_profile.gpu_vram_gb
                reserved_gpu_workers[selected_gpu] = reserved_gpu_workers.get(selected_gpu, 0) + 1
            else:
                reserved_cpu_workers += 1

        pending_jobs = next_pending
        if pending_jobs and not launched_this_cycle:
            if not running_jobs:
                next_job = pending_jobs[0]
                raise RuntimeError(
                    "No jobs could be scheduled with the current resource limits. "
                    f"Next job={next_job.job_name} kind={next_job.resource_profile.kind} "
                    f"available_ram_gb={snapshot.available_ram_gb:.2f} gpu_free_gb={snapshot.gpu_free_gb}"
                )
            next_job = pending_jobs[0]
            blocker_summary = _describe_job_blockers(
                next_job,
                snapshot,
                running_jobs,
                reserved_ram_gb=reserved_ram_gb,
                reserved_gpu_gb=reserved_gpu_gb,
                reserved_gpu_workers=reserved_gpu_workers,
                reserved_cpu_workers=reserved_cpu_workers,
                args=args,
            )
            print(
                "Waiting for resources: "
                f"pending={len(pending_jobs)} running={len(running_jobs)} "
                f"available_ram_gb={snapshot.available_ram_gb:.2f} "
                f"gpu_free_gb={snapshot.gpu_free_gb} "
                f"next_job={next_job.job_name} reason={blocker_summary}"
            )
            time.sleep(max(1.0, float(args.poll_seconds)))


def main() -> None:
    args = parse_args()
    if int(args.max_cpu_workers) < 0:
        raise ValueError("--max-cpu-workers must be non-negative.")
    if int(args.max_gpu_workers_per_gpu) < 0:
        raise ValueError("--max-gpu-workers-per-gpu must be non-negative.")
    schedule_jobs(args)


if __name__ == "__main__":
    main()
