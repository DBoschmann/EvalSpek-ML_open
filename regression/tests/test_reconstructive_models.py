from __future__ import annotations

import unittest

import torch

from regression.models.reconstructive import build_reconstructive_model


class ReconstructiveModelTests(unittest.TestCase):
    def test_dual_head_split_latent_v2_peak_routing_outputs_expected_tensors(self) -> None:
        model = build_reconstructive_model(
            "dual_head_split_latent_v2_peak_routing",
            input_dim=64,
            target_dim=2,
            params={
                "cnn_channels": 16,
                "cnn_depth": 2,
                "patch_size": 32,
                "embed_dim": 64,
                "num_heads": 4,
                "num_layers": 2,
                "latent_free_dim": 16,
                "latent_comp_dim": 8,
                "decoder_hidden_dim": 64,
                "decoder_depth": 2,
                "comp_head_hidden_dim": 32,
                "dropout": 0.1,
                "use_layer_norm": True,
                "peak_gate_strength": 1.0,
                "high_freq_kernel_size": 33,
            },
        )

        batch = torch.randn(5, 64)
        peak_regions = torch.sigmoid(torch.randn(5, 64))
        output = model(batch, peak_regions=peak_regions)

        self.assertEqual(output["composition"].shape, (5, 2))
        self.assertEqual(output["reconstruction"].shape, (5, 64))
        self.assertEqual(output["z_free"].shape, (5, 16))
        self.assertEqual(output["z_comp"].shape, (5, 8))
        self.assertEqual(output["background_inputs"].shape, (5, 64))
        self.assertEqual(output["composition_inputs"].shape, (5, 64))

    def test_dual_head_split_latent_v2_adaptive_weight_exposes_task_scales(self) -> None:
        model = build_reconstructive_model(
            "dual_head_split_latent_v2_adaptive_weight",
            input_dim=64,
            target_dim=2,
            params={
                "cnn_channels": 16,
                "cnn_depth": 2,
                "patch_size": 32,
                "embed_dim": 64,
                "num_heads": 4,
                "num_layers": 2,
                "latent_free_dim": 16,
                "latent_comp_dim": 8,
                "decoder_hidden_dim": 64,
                "decoder_depth": 2,
                "comp_head_hidden_dim": 32,
                "dropout": 0.1,
                "use_layer_norm": True,
                "peak_gate_strength": 1.0,
                "high_freq_kernel_size": 33,
            },
        )

        batch = torch.randn(5, 64)
        peak_regions = torch.sigmoid(torch.randn(5, 64))
        output = model(batch, peak_regions=peak_regions)

        self.assertEqual(output["composition"].shape, (5, 2))
        self.assertEqual(output["reconstruction"].shape, (5, 64))
        self.assertIn("log_comp_var", output)
        self.assertIn("log_recon_var", output)
        self.assertEqual(output["log_comp_var"].shape, (1,))
        self.assertEqual(output["log_recon_var"].shape, (1,))

    def test_dual_head_constrained_additive_outputs_expected_tensors(self) -> None:
        model = build_reconstructive_model(
            "dual_head_constrained_additive",
            input_dim=64,
            target_dim=2,
            params={
                "cnn_channels": 16,
                "cnn_depth": 2,
                "patch_size": 32,
                "embed_dim": 64,
                "num_heads": 4,
                "num_layers": 2,
                "latent_free_dim": 16,
                "latent_comp_dim": 4,
                "decoder_hidden_dim": 64,
                "decoder_depth": 2,
                "comp_head_hidden_dim": 32,
                "dropout": 0.1,
                "use_layer_norm": True,
            },
        )

        batch = torch.randn(5, 64)
        output = model(batch)

        self.assertEqual(output["composition"].shape, (5, 2))
        self.assertEqual(output["reconstruction"].shape, (5, 64))
        self.assertEqual(output["z_free"].shape, (5, 16))
        self.assertEqual(output["z_comp"].shape, (5, 4))
        self.assertTrue(torch.allclose(output["z_comp"].sum(dim=1), torch.ones(5), atol=1e-5))

    def test_dual_head_mlp_free_ae_outputs_expected_tensors(self) -> None:
        model = build_reconstructive_model(
            "dual_head_mlp_free_ae",
            input_dim=64,
            target_dim=2,
            params={
                "free_hidden_dim": 64,
                "free_depth": 2,
                "patch_size": 32,
                "embed_dim": 64,
                "num_heads": 4,
                "num_layers": 2,
                "latent_free_dim": 16,
                "latent_comp_dim": 4,
                "decoder_hidden_dim": 64,
                "decoder_depth": 2,
                "comp_head_hidden_dim": 32,
                "dropout": 0.1,
                "use_layer_norm": True,
            },
        )

        batch = torch.randn(5, 64)
        output = model(batch)

        self.assertEqual(output["composition"].shape, (5, 2))
        self.assertEqual(output["reconstruction"].shape, (5, 64))
        self.assertEqual(output["z_free"].shape, (5, 16))
        self.assertEqual(output["z_comp"].shape, (5, 4))
        self.assertNotIn("mu", output)
        self.assertNotIn("logvar", output)
        self.assertTrue(torch.allclose(output["z_comp"].sum(dim=1), torch.ones(5), atol=1e-5))

    def test_dual_head_mlp_free_vae_outputs_expected_tensors(self) -> None:
        model = build_reconstructive_model(
            "dual_head_mlp_free_vae",
            input_dim=64,
            target_dim=2,
            params={
                "free_hidden_dim": 64,
                "free_depth": 2,
                "patch_size": 32,
                "embed_dim": 64,
                "num_heads": 4,
                "num_layers": 2,
                "latent_free_dim": 16,
                "latent_comp_dim": 4,
                "decoder_hidden_dim": 64,
                "decoder_depth": 2,
                "comp_head_hidden_dim": 32,
                "dropout": 0.1,
                "use_layer_norm": True,
            },
        )

        batch = torch.randn(5, 64)
        output = model(batch)

        self.assertEqual(output["composition"].shape, (5, 2))
        self.assertEqual(output["reconstruction"].shape, (5, 64))
        self.assertEqual(output["z_free"].shape, (5, 16))
        self.assertEqual(output["z_comp"].shape, (5, 4))
        self.assertEqual(output["mu"].shape, (5, 16))
        self.assertEqual(output["logvar"].shape, (5, 16))
        self.assertTrue(torch.allclose(output["z_comp"].sum(dim=1), torch.ones(5), atol=1e-5))


if __name__ == "__main__":
    unittest.main()
