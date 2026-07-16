from __future__ import annotations

from pathlib import Path

import matplotlib
import numpy as np

from regression.data_pipeline.exports.writer import load_export_bundle
from regression.utils.paths import FIGURES_DIR, ensure_dir


matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
except ImportError:  # pragma: no cover
    PCA = None
    TSNE = None


def _labels_from_bundle(bundle) -> np.ndarray:
    return np.asarray([row["source"] for row in bundle.metadata_rows], dtype=object)


def plot_pca_embedding(bundle_path: Path, *, feature_key: str = "counts_log1p", output_name: str = "pca_embedding") -> Path:
    if PCA is None:
        raise ImportError("scikit-learn is required for PCA embedding plots.")
    ensure_dir(FIGURES_DIR)
    bundle = load_export_bundle(bundle_path)
    features = bundle.arrays[feature_key]
    coords = PCA(n_components=2, random_state=42).fit_transform(features)
    labels = _labels_from_bundle(bundle)

    plt.figure(figsize=(8, 6))
    for label in np.unique(labels):
        mask = labels == label
        plt.scatter(coords[mask, 0], coords[mask, 1], s=12, alpha=0.7, label=str(label))
    plt.legend()
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    out_path = FIGURES_DIR / f"{output_name}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    return out_path


def plot_tsne_embedding(bundle_path: Path, *, feature_key: str = "counts_log1p", output_name: str = "tsne_embedding") -> Path:
    if TSNE is None:
        raise ImportError("scikit-learn is required for t-SNE embedding plots.")
    ensure_dir(FIGURES_DIR)
    bundle = load_export_bundle(bundle_path)
    features = bundle.arrays[feature_key]
    coords = TSNE(n_components=2, init="pca", learning_rate="auto", random_state=42).fit_transform(features)
    labels = _labels_from_bundle(bundle)

    plt.figure(figsize=(8, 6))
    for label in np.unique(labels):
        mask = labels == label
        plt.scatter(coords[mask, 0], coords[mask, 1], s=12, alpha=0.7, label=str(label))
    plt.legend()
    plt.xlabel("t-SNE 1")
    plt.ylabel("t-SNE 2")
    out_path = FIGURES_DIR / f"{output_name}.png"
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()
    return out_path
