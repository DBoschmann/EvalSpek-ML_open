from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from regression.models.neural import PositionalEncoding


class ReconstructionOutput(dict):
    composition: torch.Tensor
    reconstruction: torch.Tensor


class _BaseReconstructiveModel(nn.Module):
    def __init__(self, input_dim: int, target_dim: int):
        super().__init__()
        self.input_dim = input_dim
        self.target_dim = target_dim

    def _pack(
        self,
        composition: torch.Tensor,
        reconstruction: torch.Tensor,
        *,
        mu: torch.Tensor | None = None,
        logvar: torch.Tensor | None = None,
        **extra: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        payload = {
            "composition": composition,
            "reconstruction": reconstruction,
        }
        if mu is not None:
            payload["mu"] = mu
        if logvar is not None:
            payload["logvar"] = logvar
        payload.update(extra)
        return payload


def _stacked_mlp(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    *,
    depth: int,
    dropout: float = 0.0,
    activation: str = "relu",
) -> nn.Sequential:
    if activation == "relu":
        activation_factory = lambda: nn.ReLU(inplace=True)
    elif activation == "gelu":
        activation_factory = nn.GELU
    else:
        raise ValueError(f"Unsupported activation '{activation}'.")

    layers: list[nn.Module] = []
    current_dim = input_dim
    for _ in range(max(1, depth) - 1):
        layers.append(nn.Linear(current_dim, hidden_dim))
        layers.append(activation_factory())
        if dropout > 0:
            layers.append(nn.Dropout(dropout))
        current_dim = hidden_dim
    layers.append(nn.Linear(current_dim, output_dim))
    return nn.Sequential(*layers)


class MLPAERegressor(_BaseReconstructiveModel):
    def __init__(self, input_dim: int, target_dim: int, hidden_dim: int = 256, latent_dim: int = 64, depth: int = 3):
        super().__init__(input_dim, target_dim)
        layers: list[nn.Module] = []
        current = input_dim
        for _ in range(max(1, depth)):
            layers.extend([nn.Linear(current, hidden_dim), nn.ReLU(inplace=True)])
            current = hidden_dim
        self.encoder = nn.Sequential(*layers)
        self.to_latent = nn.Linear(current, latent_dim)
        self.comp_head = nn.Linear(latent_dim, target_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        flat = inputs.view(inputs.size(0), -1)
        latent = self.to_latent(self.encoder(flat))
        return self._pack(self.comp_head(latent), self.decoder(latent))


class MLPVAERegressor(_BaseReconstructiveModel):
    def __init__(self, input_dim: int, target_dim: int, hidden_dim: int = 256, latent_dim: int = 64, depth: int = 3):
        super().__init__(input_dim, target_dim)
        layers: list[nn.Module] = []
        current = input_dim
        for _ in range(max(1, depth)):
            layers.extend([nn.Linear(current, hidden_dim), nn.ReLU(inplace=True)])
            current = hidden_dim
        self.encoder = nn.Sequential(*layers)
        self.to_mu = nn.Linear(current, latent_dim)
        self.to_logvar = nn.Linear(current, latent_dim)
        self.comp_head = nn.Linear(latent_dim, target_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        flat = inputs.view(inputs.size(0), -1)
        hidden = self.encoder(flat)
        mu = self.to_mu(hidden)
        logvar = self.to_logvar(hidden)
        std = torch.exp(0.5 * logvar)
        latent = mu + torch.randn_like(std) * std
        return self._pack(self.comp_head(latent), self.decoder(latent), mu=mu, logvar=logvar)


class _CNNEncoder(nn.Module):
    def __init__(self, base_channels: int = 32, depth: int = 3):
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = 1
        channels = base_channels
        for _ in range(max(1, depth)):
            layers.extend(
                [
                    nn.Conv1d(in_channels, channels, kernel_size=7, stride=1, padding=3, bias=False),
                    nn.BatchNorm1d(channels),
                    nn.ReLU(inplace=True),
                    nn.MaxPool1d(kernel_size=2),
                ]
            )
            in_channels = channels
            channels = min(channels * 2, 256)
        self.network = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.output_channels = in_channels

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.network(inputs.unsqueeze(1))
        return self.pool(x).squeeze(-1)


class CNNAERegressor(_BaseReconstructiveModel):
    def __init__(self, input_dim: int, target_dim: int, base_channels: int = 32, depth: int = 3, latent_dim: int = 64):
        super().__init__(input_dim, target_dim)
        self.encoder = _CNNEncoder(base_channels=base_channels, depth=depth)
        self.to_latent = nn.Linear(self.encoder.output_channels, latent_dim)
        self.comp_head = nn.Linear(latent_dim, target_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, input_dim),
        )

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.encoder(inputs)
        latent = self.to_latent(hidden)
        return self._pack(self.comp_head(latent), self.decoder(latent))


class CNNVAERegressor(_BaseReconstructiveModel):
    def __init__(self, input_dim: int, target_dim: int, base_channels: int = 32, depth: int = 3, latent_dim: int = 64):
        super().__init__(input_dim, target_dim)
        self.encoder = _CNNEncoder(base_channels=base_channels, depth=depth)
        self.to_mu = nn.Linear(self.encoder.output_channels, latent_dim)
        self.to_logvar = nn.Linear(self.encoder.output_channels, latent_dim)
        self.comp_head = nn.Linear(latent_dim, target_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, input_dim),
        )

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.encoder(inputs)
        mu = self.to_mu(hidden)
        logvar = self.to_logvar(hidden)
        std = torch.exp(0.5 * logvar)
        latent = mu + torch.randn_like(std) * std
        return self._pack(self.comp_head(latent), self.decoder(latent), mu=mu, logvar=logvar)


class _TransformerEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        patch_size: int = 64,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = math.ceil(input_dim / patch_size)
        self.patch_proj = nn.Linear(patch_size, embed_dim)
        self.position = PositionalEncoding(embed_dim=embed_dim, max_len=self.num_patches + 1)
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.norm = nn.LayerNorm(embed_dim)
        self.output_dim = embed_dim

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, input_dim = inputs.shape
        pad = self.num_patches * self.patch_size - input_dim
        if pad > 0:
            inputs = torch.nn.functional.pad(inputs, (0, pad))
        patches = inputs.view(batch_size, self.num_patches, self.patch_size)
        x = self.patch_proj(patches)
        cls = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.position(x)
        x = self.encoder(x)
        return self.norm(x[:, 0])


class TransformerAERegressor(_BaseReconstructiveModel):
    def __init__(self, input_dim: int, target_dim: int, patch_size: int = 64, embed_dim: int = 128, num_heads: int = 4, num_layers: int = 2, latent_dim: int = 64):
        super().__init__(input_dim, target_dim)
        self.encoder = _TransformerEncoder(input_dim, patch_size=patch_size, embed_dim=embed_dim, num_heads=num_heads, num_layers=num_layers)
        self.to_latent = nn.Linear(self.encoder.output_dim, latent_dim)
        self.comp_head = nn.Linear(latent_dim, target_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, input_dim),
        )

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.encoder(inputs)
        latent = self.to_latent(hidden)
        return self._pack(self.comp_head(latent), self.decoder(latent))


class TransformerVAERegressor(_BaseReconstructiveModel):
    def __init__(self, input_dim: int, target_dim: int, patch_size: int = 64, embed_dim: int = 128, num_heads: int = 4, num_layers: int = 2, latent_dim: int = 64):
        super().__init__(input_dim, target_dim)
        self.encoder = _TransformerEncoder(input_dim, patch_size=patch_size, embed_dim=embed_dim, num_heads=num_heads, num_layers=num_layers)
        self.to_mu = nn.Linear(self.encoder.output_dim, latent_dim)
        self.to_logvar = nn.Linear(self.encoder.output_dim, latent_dim)
        self.comp_head = nn.Linear(latent_dim, target_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, embed_dim),
            nn.GELU(),
            nn.Linear(embed_dim, input_dim),
        )

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        hidden = self.encoder(inputs)
        mu = self.to_mu(hidden)
        logvar = self.to_logvar(hidden)
        std = torch.exp(0.5 * logvar)
        latent = mu + torch.randn_like(std) * std
        return self._pack(self.comp_head(latent), self.decoder(latent), mu=mu, logvar=logvar)


class DualHeadSplitLatentRegressor(_BaseReconstructiveModel):
    def __init__(
        self,
        input_dim: int,
        target_dim: int,
        cnn_channels: int = 32,
        transformer_embed_dim: int = 128,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        latent_free_dim: int = 64,
        latent_comp_dim: int = 16,
    ):
        super().__init__(input_dim, target_dim)
        self.bg_encoder = _CNNEncoder(base_channels=cnn_channels, depth=3)
        self.comp_encoder = _TransformerEncoder(
            input_dim=input_dim,
            patch_size=64,
            embed_dim=transformer_embed_dim,
            num_heads=transformer_heads,
            num_layers=transformer_layers,
        )
        self.to_z_free = nn.Linear(self.bg_encoder.output_channels, latent_free_dim)
        self.to_z_comp = nn.Linear(self.comp_encoder.output_dim, latent_comp_dim)
        self.comp_head = nn.Sequential(
            nn.Linear(latent_comp_dim, 64),
            nn.ReLU(inplace=True),
            nn.Linear(64, target_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_free_dim + latent_comp_dim, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, input_dim),
        )

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        z_free = self.to_z_free(self.bg_encoder(inputs))
        z_comp = self.to_z_comp(self.comp_encoder(inputs))
        composition = self.comp_head(z_comp)
        reconstruction = self.decoder(torch.cat([z_free, z_comp], dim=1))
        return self._pack(composition, reconstruction)


def _dual_head_split_latent_v2_flags(algorithm: str) -> dict[str, bool]:
    variants = {
        "dual_head_split_latent_v2_base": {
            "enable_independence": False,
            "allow_warmstart": False,
            "enable_peak_routing": False,
            "learn_task_uncertainty": False,
        },
        "dual_head_split_latent_v2_independence": {
            "enable_independence": True,
            "allow_warmstart": False,
            "enable_peak_routing": False,
            "learn_task_uncertainty": False,
        },
        "dual_head_split_latent_v2_warmstart": {
            "enable_independence": True,
            "allow_warmstart": True,
            "enable_peak_routing": False,
            "learn_task_uncertainty": False,
        },
        "dual_head_split_latent_v2_peak_routing": {
            "enable_independence": True,
            "allow_warmstart": True,
            "enable_peak_routing": True,
            "learn_task_uncertainty": False,
        },
        "dual_head_split_latent_v2_adaptive_weight": {
            "enable_independence": True,
            "allow_warmstart": True,
            "enable_peak_routing": True,
            "learn_task_uncertainty": True,
        },
    }
    if algorithm not in variants:
        raise ValueError(f"Unsupported dual-head split-latent v2 variant '{algorithm}'.")
    return variants[algorithm]


class DualHeadSplitLatentV2Regressor(_BaseReconstructiveModel):
    expects_peak_regions = True

    def __init__(
        self,
        input_dim: int,
        target_dim: int,
        *,
        cnn_channels: int = 32,
        cnn_depth: int = 3,
        patch_size: int = 64,
        transformer_embed_dim: int = 128,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        latent_free_dim: int = 64,
        latent_comp_dim: int = 16,
        decoder_hidden_dim: int = 256,
        decoder_depth: int = 2,
        comp_head_hidden_dim: int = 128,
        dropout: float = 0.1,
        use_layer_norm: bool = True,
        peak_gate_strength: float = 1.0,
        high_freq_kernel_size: int = 65,
        enable_peak_routing: bool = False,
        learn_task_uncertainty: bool = False,
    ):
        super().__init__(input_dim, target_dim)
        if high_freq_kernel_size <= 1 or high_freq_kernel_size % 2 == 0:
            raise ValueError("high_freq_kernel_size must be an odd integer greater than 1.")
        self.enable_peak_routing = enable_peak_routing
        self.learn_task_uncertainty = learn_task_uncertainty
        self.peak_gate_strength = float(peak_gate_strength)
        self.high_freq_kernel_size = int(high_freq_kernel_size)

        self.bg_encoder = _CNNEncoder(base_channels=cnn_channels, depth=cnn_depth)
        self.comp_encoder = _TransformerEncoder(
            input_dim=input_dim,
            patch_size=patch_size,
            embed_dim=transformer_embed_dim,
            num_heads=transformer_heads,
            num_layers=transformer_layers,
            dropout=dropout,
        )
        self.bg_projection_norm = nn.LayerNorm(self.bg_encoder.output_channels) if use_layer_norm else nn.Identity()
        self.comp_projection_norm = nn.LayerNorm(self.comp_encoder.output_dim) if use_layer_norm else nn.Identity()
        self.to_z_free = nn.Linear(self.bg_encoder.output_channels, latent_free_dim)
        self.to_z_comp = nn.Linear(self.comp_encoder.output_dim, latent_comp_dim)
        self.comp_direct_head = nn.Linear(self.comp_encoder.output_dim, target_dim)
        self.comp_latent_head = _stacked_mlp(
            latent_comp_dim,
            comp_head_hidden_dim,
            target_dim,
            depth=2,
            dropout=dropout,
            activation="gelu",
        )
        self.decoder = _stacked_mlp(
            latent_free_dim + latent_comp_dim,
            decoder_hidden_dim,
            input_dim,
            depth=decoder_depth,
            dropout=dropout,
            activation="gelu",
        )
        if self.learn_task_uncertainty:
            self.log_comp_var = nn.Parameter(torch.zeros(()))
            self.log_recon_var = nn.Parameter(torch.zeros(()))

    def _branch_inputs(
        self,
        inputs: torch.Tensor,
        peak_regions: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        if not self.enable_peak_routing:
            return inputs, inputs, {}

        signal = inputs.unsqueeze(1)
        smooth = F.avg_pool1d(
            signal,
            kernel_size=self.high_freq_kernel_size,
            stride=1,
            padding=self.high_freq_kernel_size // 2,
        ).squeeze(1)
        high_frequency = inputs - smooth

        bg_inputs = smooth
        comp_inputs = high_frequency
        if peak_regions is not None:
            gate = peak_regions.clamp(0.0, 1.0)
            bg_inputs = bg_inputs * (1.0 + self.peak_gate_strength * (1.0 - gate))
            comp_inputs = comp_inputs * (1.0 + self.peak_gate_strength * gate)
        return bg_inputs, comp_inputs, {
            "background_inputs": bg_inputs,
            "composition_inputs": comp_inputs,
        }

    def forward(
        self,
        inputs: torch.Tensor,
        peak_regions: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        bg_inputs, comp_inputs, routing_payload = self._branch_inputs(inputs, peak_regions)
        bg_hidden = self.bg_projection_norm(self.bg_encoder(bg_inputs))
        comp_features = self.comp_projection_norm(self.comp_encoder(comp_inputs))
        z_free = self.to_z_free(bg_hidden)
        z_comp = self.to_z_comp(comp_features)
        composition = self.comp_direct_head(comp_features) + self.comp_latent_head(z_comp)
        reconstruction = self.decoder(torch.cat([z_free, z_comp], dim=1))
        if self.learn_task_uncertainty:
            routing_payload["log_comp_var"] = self.log_comp_var.unsqueeze(0)
            routing_payload["log_recon_var"] = self.log_recon_var.unsqueeze(0)
        return self._pack(
            composition,
            reconstruction,
            z_free=z_free,
            z_comp=z_comp,
            **routing_payload,
        )


class DualHeadConstrainedAdditiveRegressor(_BaseReconstructiveModel):
    def __init__(
        self,
        input_dim: int,
        target_dim: int,
        cnn_channels: int = 32,
        cnn_depth: int = 3,
        patch_size: int = 64,
        transformer_embed_dim: int = 128,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        latent_free_dim: int = 64,
        latent_comp_dim: int = 16,
        decoder_hidden_dim: int = 256,
        decoder_depth: int = 2,
        comp_head_hidden_dim: int = 128,
        dropout: float = 0.1,
        use_layer_norm: bool = True,
    ):
        super().__init__(input_dim, target_dim)
        self.bg_encoder = _CNNEncoder(base_channels=cnn_channels, depth=cnn_depth)
        self.comp_encoder = _TransformerEncoder(
            input_dim=input_dim,
            patch_size=patch_size,
            embed_dim=transformer_embed_dim,
            num_heads=transformer_heads,
            num_layers=transformer_layers,
            dropout=dropout,
        )
        self.bg_projection_norm = nn.LayerNorm(self.bg_encoder.output_channels) if use_layer_norm else nn.Identity()
        self.comp_projection_norm = nn.LayerNorm(self.comp_encoder.output_dim) if use_layer_norm else nn.Identity()
        self.to_z_free = nn.Linear(self.bg_encoder.output_channels, latent_free_dim)
        self.to_z_comp_logits = nn.Linear(self.comp_encoder.output_dim, latent_comp_dim)
        self.comp_direct_head = nn.Linear(self.comp_encoder.output_dim, target_dim)
        self.comp_latent_head = _stacked_mlp(
            latent_comp_dim,
            comp_head_hidden_dim,
            target_dim,
            depth=2,
            dropout=dropout,
            activation="gelu",
        )
        self.free_decoder = _stacked_mlp(
            latent_free_dim,
            decoder_hidden_dim,
            input_dim,
            depth=decoder_depth,
            dropout=dropout,
            activation="gelu",
        )
        self.comp_decoder = nn.Linear(latent_comp_dim, input_dim, bias=False)

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        bg_hidden = self.bg_projection_norm(self.bg_encoder(inputs))
        comp_features = self.comp_projection_norm(self.comp_encoder(inputs))
        z_free = self.to_z_free(bg_hidden)
        z_comp_logits = self.to_z_comp_logits(comp_features)
        z_comp = torch.softmax(z_comp_logits, dim=1)
        free_reconstruction = self.free_decoder(z_free)
        comp_reconstruction = self.comp_decoder(z_comp)
        composition = self.comp_direct_head(comp_features) + self.comp_latent_head(z_comp)
        return self._pack(
            composition,
            free_reconstruction + comp_reconstruction,
            z_free=z_free,
            z_comp=z_comp,
            z_comp_logits=z_comp_logits,
            free_reconstruction=free_reconstruction,
            comp_reconstruction=comp_reconstruction,
        )


class DualHeadMLPFreeAdditiveRegressor(_BaseReconstructiveModel):
    def __init__(
        self,
        input_dim: int,
        target_dim: int,
        *,
        free_branch_kind: str,
        free_hidden_dim: int = 256,
        free_depth: int = 3,
        patch_size: int = 64,
        transformer_embed_dim: int = 128,
        transformer_heads: int = 4,
        transformer_layers: int = 2,
        latent_free_dim: int = 64,
        latent_comp_dim: int = 16,
        decoder_hidden_dim: int = 256,
        decoder_depth: int = 2,
        comp_head_hidden_dim: int = 128,
        dropout: float = 0.1,
        use_layer_norm: bool = True,
    ):
        super().__init__(input_dim, target_dim)
        if free_branch_kind not in {"ae", "vae"}:
            raise ValueError(f"Unsupported free branch kind '{free_branch_kind}'.")
        self.free_branch_kind = free_branch_kind
        self.free_input_norm = nn.LayerNorm(input_dim) if use_layer_norm else nn.Identity()
        self.free_encoder = _stacked_mlp(
            input_dim,
            free_hidden_dim,
            free_hidden_dim,
            depth=free_depth,
            dropout=dropout,
            activation="gelu",
        )
        self.comp_encoder = _TransformerEncoder(
            input_dim=input_dim,
            patch_size=patch_size,
            embed_dim=transformer_embed_dim,
            num_heads=transformer_heads,
            num_layers=transformer_layers,
            dropout=dropout,
        )
        self.comp_projection_norm = nn.LayerNorm(self.comp_encoder.output_dim) if use_layer_norm else nn.Identity()
        if free_branch_kind == "vae":
            self.to_z_free_mu = nn.Linear(free_hidden_dim, latent_free_dim)
            self.to_z_free_logvar = nn.Linear(free_hidden_dim, latent_free_dim)
        else:
            self.to_z_free = nn.Linear(free_hidden_dim, latent_free_dim)
        self.to_z_comp_logits = nn.Linear(self.comp_encoder.output_dim, latent_comp_dim)
        self.comp_direct_head = nn.Linear(self.comp_encoder.output_dim, target_dim)
        self.comp_latent_head = _stacked_mlp(
            latent_comp_dim,
            comp_head_hidden_dim,
            target_dim,
            depth=2,
            dropout=dropout,
            activation="gelu",
        )
        self.free_decoder = _stacked_mlp(
            latent_free_dim,
            decoder_hidden_dim,
            input_dim,
            depth=decoder_depth,
            dropout=dropout,
            activation="gelu",
        )
        self.comp_decoder = nn.Linear(latent_comp_dim, input_dim, bias=False)

    def forward(self, inputs: torch.Tensor) -> dict[str, torch.Tensor]:
        free_hidden = self.free_encoder(self.free_input_norm(inputs))
        if self.free_branch_kind == "vae":
            mu = self.to_z_free_mu(free_hidden)
            logvar = self.to_z_free_logvar(free_hidden)
            std = torch.exp(0.5 * logvar)
            z_free = mu + torch.randn_like(std) * std
        else:
            mu = None
            logvar = None
            z_free = self.to_z_free(free_hidden)

        comp_features = self.comp_projection_norm(self.comp_encoder(inputs))
        z_comp_logits = self.to_z_comp_logits(comp_features)
        z_comp = torch.softmax(z_comp_logits, dim=1)
        free_reconstruction = self.free_decoder(z_free)
        comp_reconstruction = self.comp_decoder(z_comp)
        composition = self.comp_direct_head(comp_features) + self.comp_latent_head(z_comp)
        return self._pack(
            composition,
            free_reconstruction + comp_reconstruction,
            mu=mu,
            logvar=logvar,
            z_free=z_free,
            z_comp=z_comp,
            z_comp_logits=z_comp_logits,
            free_reconstruction=free_reconstruction,
            comp_reconstruction=comp_reconstruction,
        )


def build_reconstructive_model(algorithm: str, *, input_dim: int, target_dim: int, params: dict[str, float | int]) -> nn.Module:
    if algorithm == "mlp_ae":
        return MLPAERegressor(
            input_dim=input_dim,
            target_dim=target_dim,
            hidden_dim=int(params["hidden_dim"]),
            latent_dim=int(params["latent_dim"]),
            depth=int(params["depth"]),
        )
    if algorithm == "mlp_vae":
        return MLPVAERegressor(
            input_dim=input_dim,
            target_dim=target_dim,
            hidden_dim=int(params["hidden_dim"]),
            latent_dim=int(params["latent_dim"]),
            depth=int(params["depth"]),
        )
    if algorithm == "cnn_ae":
        return CNNAERegressor(
            input_dim=input_dim,
            target_dim=target_dim,
            base_channels=int(params["base_channels"]),
            depth=int(params["depth"]),
            latent_dim=int(params["latent_dim"]),
        )
    if algorithm == "cnn_vae":
        return CNNVAERegressor(
            input_dim=input_dim,
            target_dim=target_dim,
            base_channels=int(params["base_channels"]),
            depth=int(params["depth"]),
            latent_dim=int(params["latent_dim"]),
        )
    if algorithm == "transformer_ae":
        return TransformerAERegressor(
            input_dim=input_dim,
            target_dim=target_dim,
            patch_size=int(params["patch_size"]),
            embed_dim=int(params["embed_dim"]),
            num_heads=int(params["num_heads"]),
            num_layers=int(params["num_layers"]),
            latent_dim=int(params["latent_dim"]),
        )
    if algorithm == "transformer_vae":
        return TransformerVAERegressor(
            input_dim=input_dim,
            target_dim=target_dim,
            patch_size=int(params["patch_size"]),
            embed_dim=int(params["embed_dim"]),
            num_heads=int(params["num_heads"]),
            num_layers=int(params["num_layers"]),
            latent_dim=int(params["latent_dim"]),
        )
    if algorithm == "dual_head_split_latent":
        return DualHeadSplitLatentRegressor(
            input_dim=input_dim,
            target_dim=target_dim,
            cnn_channels=int(params["cnn_channels"]),
            transformer_embed_dim=int(params["embed_dim"]),
            transformer_heads=int(params["num_heads"]),
            transformer_layers=int(params["num_layers"]),
            latent_free_dim=int(params["latent_free_dim"]),
            latent_comp_dim=int(params["latent_comp_dim"]),
        )
    if algorithm.startswith("dual_head_split_latent_v2_"):
        return DualHeadSplitLatentV2Regressor(
            input_dim=input_dim,
            target_dim=target_dim,
            cnn_channels=int(params["cnn_channels"]),
            cnn_depth=int(params["cnn_depth"]),
            patch_size=int(params["patch_size"]),
            transformer_embed_dim=int(params["embed_dim"]),
            transformer_heads=int(params["num_heads"]),
            transformer_layers=int(params["num_layers"]),
            latent_free_dim=int(params["latent_free_dim"]),
            latent_comp_dim=int(params["latent_comp_dim"]),
            decoder_hidden_dim=int(params["decoder_hidden_dim"]),
            decoder_depth=int(params["decoder_depth"]),
            comp_head_hidden_dim=int(params["comp_head_hidden_dim"]),
            dropout=float(params.get("dropout", 0.1)),
            use_layer_norm=bool(params.get("use_layer_norm", 1)),
            peak_gate_strength=float(params.get("peak_gate_strength", 1.0)),
            high_freq_kernel_size=int(params.get("high_freq_kernel_size", 65)),
            enable_peak_routing=_dual_head_split_latent_v2_flags(algorithm)["enable_peak_routing"],
            learn_task_uncertainty=_dual_head_split_latent_v2_flags(algorithm)["learn_task_uncertainty"],
        )
    if algorithm == "dual_head_constrained_additive":
        return DualHeadConstrainedAdditiveRegressor(
            input_dim=input_dim,
            target_dim=target_dim,
            cnn_channels=int(params["cnn_channels"]),
            cnn_depth=int(params["cnn_depth"]),
            patch_size=int(params["patch_size"]),
            transformer_embed_dim=int(params["embed_dim"]),
            transformer_heads=int(params["num_heads"]),
            transformer_layers=int(params["num_layers"]),
            latent_free_dim=int(params["latent_free_dim"]),
            latent_comp_dim=int(params["latent_comp_dim"]),
            decoder_hidden_dim=int(params["decoder_hidden_dim"]),
            decoder_depth=int(params["decoder_depth"]),
            comp_head_hidden_dim=int(params["comp_head_hidden_dim"]),
            dropout=float(params.get("dropout", 0.1)),
            use_layer_norm=bool(params.get("use_layer_norm", 1)),
        )
    if algorithm == "dual_head_mlp_free_ae":
        return DualHeadMLPFreeAdditiveRegressor(
            input_dim=input_dim,
            target_dim=target_dim,
            free_branch_kind="ae",
            free_hidden_dim=int(params["free_hidden_dim"]),
            free_depth=int(params["free_depth"]),
            patch_size=int(params["patch_size"]),
            transformer_embed_dim=int(params["embed_dim"]),
            transformer_heads=int(params["num_heads"]),
            transformer_layers=int(params["num_layers"]),
            latent_free_dim=int(params["latent_free_dim"]),
            latent_comp_dim=int(params["latent_comp_dim"]),
            decoder_hidden_dim=int(params["decoder_hidden_dim"]),
            decoder_depth=int(params["decoder_depth"]),
            comp_head_hidden_dim=int(params["comp_head_hidden_dim"]),
            dropout=float(params.get("dropout", 0.1)),
            use_layer_norm=bool(params.get("use_layer_norm", 1)),
        )
    if algorithm == "dual_head_mlp_free_vae":
        return DualHeadMLPFreeAdditiveRegressor(
            input_dim=input_dim,
            target_dim=target_dim,
            free_branch_kind="vae",
            free_hidden_dim=int(params["free_hidden_dim"]),
            free_depth=int(params["free_depth"]),
            patch_size=int(params["patch_size"]),
            transformer_embed_dim=int(params["embed_dim"]),
            transformer_heads=int(params["num_heads"]),
            transformer_layers=int(params["num_layers"]),
            latent_free_dim=int(params["latent_free_dim"]),
            latent_comp_dim=int(params["latent_comp_dim"]),
            decoder_hidden_dim=int(params["decoder_hidden_dim"]),
            decoder_depth=int(params["decoder_depth"]),
            comp_head_hidden_dim=int(params["comp_head_hidden_dim"]),
            dropout=float(params.get("dropout", 0.1)),
            use_layer_norm=bool(params.get("use_layer_norm", 1)),
        )
    raise ValueError(f"Unsupported reconstructive algorithm '{algorithm}'.")
