from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

from regression.data.paired import load_paired_arrays
from regression.utils.paths import FIGURES_DIR, ensure_dir


matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_paired_residuals(
    real_bundle_dir: Path,
    simulated_bundle_dir: Path,
    pair_manifest_path: Path,
    *,
    output_name: str = "paired_residuals",
    max_pairs: int = 24,
) -> Path:
    ensure_dir(FIGURES_DIR)
    paired = load_paired_arrays(real_bundle_dir, simulated_bundle_dir, pair_manifest_path)
    n_pairs = min(max_pairs, paired.real_counts_log1p.shape[0])
    residuals = paired.real_counts_log1p[:n_pairs] - paired.simulated_counts_log1p[:n_pairs]

    plt.figure(figsize=(12, 6))
    for index in range(n_pairs):
        plt.plot(residuals[index], linewidth=0.8, alpha=0.6)
    plt.xlabel("Channel")
    plt.ylabel("real - simulated (log1p)")
    out_path = FIGURES_DIR / f"{output_name}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    return out_path
