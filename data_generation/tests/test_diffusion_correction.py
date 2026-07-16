from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import torch

from data_generation.models import available_model_types, build_model
from data_generation.training import TrainingConfig, fit_diffusion_target_scale, load_model_from_checkpoint
from paper_pipeline.compare_diffusion_to_iteration_winners import build_iteration_contexts


def test_conditional_diffusion_model_registered_and_samples_delta() -> None:
    assert "conditional_diffusion_1d" in available_model_types()
    model = build_model(
        model_type="conditional_diffusion_1d",
        input_dim=17,
        hidden_dim=32,
        conditioning_dim=2,
        diffusion_steps=4,
        diffusion_beta_schedule="cosine",
        diffusion_target_scale=2.0,
    )
    simulated = torch.randn(3, 17)
    delta = torch.randn(3, 17)
    conditioning = torch.randn(3, 2)

    loss_payload = model.diffusion_loss(simulated, delta, conditioning)
    assert loss_payload["loss"].shape == ()
    assert torch.isfinite(loss_payload["loss"])
    assert float(loss_payload["diffusion_target_scale"]) == 2.0

    sampled = model.sample_delta(simulated, conditioning)
    assert sampled.shape == delta.shape
    assert torch.isfinite(sampled).all()

    predicted = model.predict_delta(simulated.numpy(), conditioning.numpy())
    assert predicted.shape == (3, 17)
    assert np.isfinite(predicted).all()


def test_diffusion_schedule_reaches_noise_prior() -> None:
    cosine = build_model(
        model_type="conditional_diffusion_1d",
        input_dim=17,
        hidden_dim=32,
        diffusion_steps=8,
        diffusion_beta_schedule="cosine",
    )
    linear = build_model(
        model_type="conditional_diffusion_1d",
        input_dim=17,
        hidden_dim=32,
        diffusion_steps=8,
        diffusion_beta_schedule="linear",
    )

    assert float(cosine.alphas_cumprod[-1]) < 1e-3
    assert float(cosine.alphas_cumprod[-1]) < float(linear.alphas_cumprod[-1])


def test_diffusion_target_scale_uses_training_rms() -> None:
    delta = np.array([[3.0, 4.0], [0.0, 0.0]], dtype=np.float32)
    expected = float(np.sqrt(np.mean(np.square(delta))))

    assert np.isclose(fit_diffusion_target_scale(delta, "train_rms"), expected)
    assert fit_diffusion_target_scale(delta, "none") == 1.0


def test_legacy_diffusion_checkpoint_without_target_scale_loads(tmp_path: Path) -> None:
    model = build_model(
        model_type="conditional_diffusion_1d",
        input_dim=17,
        hidden_dim=32,
        diffusion_steps=4,
        diffusion_beta_schedule="linear",
    )
    state_dict = dict(model.state_dict())
    state_dict.pop("diffusion_target_scale")
    checkpoint_path = tmp_path / "legacy_diffusion.pt"
    torch.save(
        {
            "model_state_dict": state_dict,
            "config": {
                "pair_dill": "data/dills/real_sim_pairs.dill",
                "counts_length": 17,
                "channel_start": 0,
                "channel_stop": 16,
                "max_pairs": None,
                "model_type": "conditional_diffusion_1d",
                "hidden_dim": 32,
                "latent_dim": 16,
                "conditioning_mode": "none",
                "input_scaling_mode": "log1p",
                "diffusion_steps": 4,
                "batch_size": 4,
                "epochs": 1,
                "lr": 1e-3,
                "weight_decay": 1e-5,
                "val_fraction": 0.1,
                "test_fraction": 0.2,
                "seed": 42,
                "num_workers": 0,
                "patience": 1,
                "run_name": "legacy",
                "output_root": "data_generation/runs",
                "save_checkpoints": True,
                "smoke": False,
            },
        },
        checkpoint_path,
    )

    _, loaded_model = load_model_from_checkpoint(checkpoint_path)

    assert float(loaded_model.diffusion_target_scale) == 1.0


def test_diffusion_training_config_smoke_caps_diffusion_steps() -> None:
    config = TrainingConfig(
        model_type="conditional_diffusion_1d",
        channel_start=0,
        channel_stop=16,
        diffusion_steps=16,
        diffusion_beta_schedule="cosine",
        diffusion_target_scale_mode="train_rms",
        smoke=True,
    ).normalized()
    assert config.counts_length == 17
    assert config.diffusion_steps == 4
    assert config.diffusion_beta_schedule == "cosine"
    assert config.diffusion_target_scale_mode == "train_rms"


def test_iteration_contexts_replay_previous_winner_outputs(tmp_path: Path) -> None:
    csv_path = tmp_path / "winners.csv"
    rows = [
        {
            "iteration": "1",
            "candidate_rank": "1",
            "model_type": "gbm_pca_delta",
            "delta_trial_number": "0",
            "delta_objective_value": "0.2",
            "classification_best_test_accuracy": "0.85",
            "classification_best_validation_accuracy": "0.9",
            "candidate_dir": "run/it1/candidate",
            "next_pair_dill": "run/it1/next_pairs.dill",
            "improved_root_dill": "run/it1/improved_root.dill",
            "classification_fixed_split_manifest": "run/shared/splits.json",
        },
        {
            "iteration": "2",
            "candidate_rank": "1",
            "model_type": "residual_cnn_1d",
            "delta_trial_number": "1",
            "delta_objective_value": "0.1",
            "classification_best_test_accuracy": "0.8",
            "classification_best_validation_accuracy": "0.88",
            "candidate_dir": "run/it2/candidate",
            "next_pair_dill": "run/it2/next_pairs.dill",
            "improved_root_dill": "run/it2/improved_root.dill",
            "classification_fixed_split_manifest": "run/shared/splits.json",
        },
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    contexts = build_iteration_contexts(
        rows,
        initial_pair_dill=Path("initial_pairs.dill"),
        initial_simulated_root_dill=Path("initial_root.dill"),
        fixed_split_manifest=None,
    )

    assert contexts[0].input_pair_dill.name == "initial_pairs.dill"
    assert contexts[0].input_simulated_root_dill.name == "initial_root.dill"
    assert contexts[1].input_pair_dill.as_posix().endswith("run/it1/next_pairs.dill")
    assert contexts[1].input_simulated_root_dill.as_posix().endswith("run/it1/improved_root.dill")
