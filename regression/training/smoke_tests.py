from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from regression.data_pipeline.exports.writer import write_export_bundle
from regression.data_pipeline.pairing import build_real_simulated_pairs
from regression.domain.classifiers import build_domain_classification_problem, train_cnn_classifier, train_sklearn_classifier
from regression.domain.residual_models import ResidualAutoencoder, residual_target
from regression.utils.io import write_json


def _toy_record(sample_id: str, source: str, shift: float, pair_id: str | None = None) -> dict[str, object]:
    import numpy as np

    counts = np.linspace(0.0, 1.0, 64, dtype=np.float64) + shift
    return {
        "sample_id": sample_id,
        "pair_id": pair_id,
        "source": source,
        "stage": None,
        "counts": counts,
        "counts_log1p": np.log1p(counts),
        "peak_features": np.full(12, shift, dtype=np.float64),
        "peak_regions": np.zeros(64, dtype=np.int8),
        "composition": np.array([shift, 100.0 - shift], dtype=np.float64),
        "composition_sigma": np.array([0.1, 0.1], dtype=np.float64),
        "metadata": {"live_time": 1.0, "flux": 1.0},
    }


def run_batch1_smoke_test(output_path: Path) -> Path:
    with tempfile.TemporaryDirectory() as tmp_dir_name:
        tmp_dir = Path(tmp_dir_name)
        real_records = [_toy_record(f"real::{idx}", "real", float(idx) / 10.0) for idx in range(8)]
        sim_records = [_toy_record(f"sim::{idx}", "simulated", float(idx) / 10.0 + 0.01) for idx in range(8)]
        real_bundle = write_export_bundle(tmp_dir / "real", real_records, dataset_name="real_smoke")
        sim_bundle = write_export_bundle(tmp_dir / "sim", sim_records, dataset_name="sim_smoke")

        pairs = build_real_simulated_pairs(real_bundle, sim_bundle, composition_distance_threshold=1.0)
        x, y = build_domain_classification_problem(real_bundle.arrays["counts_log1p"], sim_bundle.arrays["counts_log1p"])
        try:
            domain_result = train_sklearn_classifier("logistic_regression", x, y)
        except ImportError:
            domain_result = train_cnn_classifier(x, y, epochs=1)

        paired_sim = torch.as_tensor(sim_bundle.arrays["counts_log1p"][:4], dtype=torch.float32)
        paired_real = torch.as_tensor(real_bundle.arrays["counts_log1p"][:4], dtype=torch.float32)
        model = ResidualAutoencoder(input_dim=paired_sim.shape[1], latent_dim=16)
        delta_hat = model(paired_sim)
        delta = residual_target(paired_real, paired_sim)

        payload = {
            "num_real_records": len(real_records),
            "num_simulated_records": len(sim_records),
            "num_pairs": len(pairs),
            "domain_metrics": domain_result.metrics,
            "residual_forward_shape": list(delta_hat.shape),
            "residual_target_shape": list(delta.shape),
        }
        write_json(output_path, payload)
    return output_path
