from __future__ import annotations

import unittest
from argparse import Namespace

from regression.optuna.resource_aware_round_robin import (
    JobSpec,
    ResourceProfile,
    ResourceSnapshot,
    _algorithm_resource_profile,
    _describe_job_blockers,
    _parse_nvidia_smi_memory_csv,
    _select_gpu_for_job,
    build_job_specs,
)


def _scheduler_args() -> Namespace:
    return Namespace(
        scenarios=["real_only", "improved_simulated_mixed_real_train"],
        algorithms=["ridge", "dual_head_split_latent_v2_peak_routing"],
        classical_host_ram_gb=3.0,
        direct_neural_host_ram_gb=6.0,
        reconstructive_host_ram_gb=8.0,
        cpu_torch_host_ram_gb=10.0,
        direct_neural_gpu_vram_gb=4.0,
        reconstructive_gpu_vram_gb=8.0,
        system_ram_headroom_gb=2.0,
        gpu_vram_headroom_gb=1.0,
        max_cpu_workers=2,
        max_gpu_workers_per_gpu=1,
    )


class ResourceAwareRoundRobinTests(unittest.TestCase):
    def test_parse_nvidia_smi_memory_csv(self) -> None:
        parsed = _parse_nvidia_smi_memory_csv("24576, 8192\n16384, 4096\n")
        self.assertEqual(parsed, {0: (24.0, 8.0), 1: (16.0, 4.0)})

    def test_build_job_specs_creates_one_job_per_scenario_algorithm(self) -> None:
        args = _scheduler_args()
        jobs = build_job_specs(args, gpu_available=True)
        self.assertEqual(len(jobs), 4)
        self.assertEqual(jobs[0].job_name, "real_only__ridge")
        self.assertEqual(jobs[-1].job_name, "improved_simulated_mixed_real_train__dual_head_split_latent_v2_peak_routing")

    def test_algorithm_resource_profile_uses_gpu_class_when_available(self) -> None:
        args = _scheduler_args()
        profile = _algorithm_resource_profile("dual_head_split_latent_v2_peak_routing", gpu_available=True, args=args)
        self.assertEqual(profile.kind, "gpu_reconstructive")
        self.assertEqual(profile.gpu_vram_gb, 8.0)

    def test_algorithm_resource_profile_falls_back_to_cpu_when_no_gpu(self) -> None:
        args = _scheduler_args()
        profile = _algorithm_resource_profile("dual_head_split_latent_v2_peak_routing", gpu_available=False, args=args)
        self.assertEqual(profile.kind, "cpu_torch")
        self.assertEqual(profile.gpu_vram_gb, 0.0)

    def test_select_gpu_for_job_picks_gpu_with_sufficient_headroom(self) -> None:
        args = _scheduler_args()
        job = JobSpec(
            scenario="real_only",
            algorithm="dual_head_split_latent_v2_peak_routing",
            resource_profile=ResourceProfile(kind="gpu_reconstructive", host_ram_gb=8.0, gpu_vram_gb=8.0),
        )
        snapshot = ResourceSnapshot(available_ram_gb=32.0, gpu_free_gb={0: 12.0, 1: 20.0})
        selected = _select_gpu_for_job(
            job,
            snapshot,
            running_jobs=[],
            reserved_ram_gb=0.0,
            reserved_gpu_gb={},
            reserved_gpu_workers={},
            args=args,
        )
        self.assertEqual(selected, 1)

    def test_select_gpu_for_job_returns_none_when_host_ram_is_too_low(self) -> None:
        args = _scheduler_args()
        job = JobSpec(
            scenario="real_only",
            algorithm="dual_head_split_latent_v2_peak_routing",
            resource_profile=ResourceProfile(kind="gpu_reconstructive", host_ram_gb=8.0, gpu_vram_gb=8.0),
        )
        snapshot = ResourceSnapshot(available_ram_gb=9.0, gpu_free_gb={0: 20.0})
        selected = _select_gpu_for_job(
            job,
            snapshot,
            running_jobs=[],
            reserved_ram_gb=0.0,
            reserved_gpu_gb={},
            reserved_gpu_workers={},
            args=args,
        )
        self.assertIsNone(selected)

    def test_describe_job_blockers_reports_gpu_worker_limit(self) -> None:
        args = _scheduler_args()
        job = JobSpec(
            scenario="real_only",
            algorithm="dual_head_split_latent_v2_peak_routing",
            resource_profile=ResourceProfile(kind="gpu_reconstructive", host_ram_gb=8.0, gpu_vram_gb=8.0),
        )
        running_job = RunningJobStub(gpu_index=0)
        snapshot = ResourceSnapshot(available_ram_gb=32.0, gpu_free_gb={0: 20.0})

        description = _describe_job_blockers(
            job,
            snapshot,
            running_jobs=[running_job],
            reserved_ram_gb=0.0,
            reserved_gpu_gb={},
            reserved_gpu_workers={},
            reserved_cpu_workers=0,
            args=args,
        )

        self.assertIn("GPU worker limit reached on all visible GPUs", description)
        self.assertIn("gpu0=1/1", description)

    def test_describe_job_blockers_reports_effective_vram_shortfall(self) -> None:
        args = _scheduler_args()
        job = JobSpec(
            scenario="real_only",
            algorithm="dual_head_split_latent_v2_peak_routing",
            resource_profile=ResourceProfile(kind="gpu_reconstructive", host_ram_gb=8.0, gpu_vram_gb=8.0),
        )
        snapshot = ResourceSnapshot(available_ram_gb=32.0, gpu_free_gb={0: 8.5})

        description = _describe_job_blockers(
            job,
            snapshot,
            running_jobs=[],
            reserved_ram_gb=0.0,
            reserved_gpu_gb={},
            reserved_gpu_workers={},
            reserved_cpu_workers=0,
            args=args,
        )

        self.assertIn("insufficient effective VRAM on all visible GPUs", description)
        self.assertIn("effective VRAM 7.5/8.0 GB", description)


class RunningJobStub:
    def __init__(self, *, gpu_index: int | None) -> None:
        self.gpu_index = gpu_index


if __name__ == "__main__":
    unittest.main()
