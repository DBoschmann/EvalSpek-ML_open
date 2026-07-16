from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

from regression.data_pipeline.exports.writer import load_export_bundle
from regression.utils.paths import FIGURES_DIR, ensure_dir


matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot_composition_heatmap(bundle_path: Path, *, output_name: str = "composition_heatmap", bins: int = 40) -> Path:
    ensure_dir(FIGURES_DIR)
    bundle = load_export_bundle(bundle_path)
    compositions = bundle.arrays["composition"]
    plt.figure(figsize=(7, 6))
    plt.hist2d(compositions[:, 0], compositions[:, 1], bins=bins, cmap="viridis")
    plt.xlabel("Cl")
    plt.ylabel("Fe")
    plt.colorbar(label="count")
    out_path = FIGURES_DIR / f"{output_name}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    return out_path
