from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

from regression.data_pipeline.exports.writer import load_export_bundle
from regression.utils.paths import FIGURES_DIR, ensure_dir


matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_mean_std_overlays(bundle_paths: dict[str, Path], *, output_name: str = "mean_std_overlay") -> Path:
    ensure_dir(FIGURES_DIR)
    plt.figure(figsize=(12, 6))
    for label, bundle_path in bundle_paths.items():
        bundle = load_export_bundle(bundle_path)
        values = bundle.arrays["counts_log1p"]
        mean = values.mean(axis=0)
        std = values.std(axis=0)
        x_axis = np.arange(values.shape[1])
        plt.plot(x_axis, mean, linewidth=1.0, label=f"{label} mean")
        plt.fill_between(x_axis, mean - std, mean + std, alpha=0.15)
    plt.xlabel("Channel")
    plt.ylabel("log1p(counts)")
    plt.legend()
    out_path = FIGURES_DIR / f"{output_name}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    return out_path


def plot_random_sample_overlays(bundle_path: Path, *, output_name: str, n_samples: int = 8, seed: int = 42) -> Path:
    ensure_dir(FIGURES_DIR)
    bundle = load_export_bundle(bundle_path)
    generator = np.random.default_rng(seed)
    sample_count = min(n_samples, bundle.arrays["counts_log1p"].shape[0])
    indices = generator.choice(bundle.arrays["counts_log1p"].shape[0], size=sample_count, replace=False)

    plt.figure(figsize=(12, 6))
    for index in indices.tolist():
        plt.plot(bundle.arrays["counts_log1p"][index], linewidth=0.8, alpha=0.7)
    plt.xlabel("Channel")
    plt.ylabel("log1p(counts)")
    out_path = FIGURES_DIR / f"{output_name}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    return out_path
