from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


MODEL_TYPES: tuple[str, ...] = (
    "residual_mlp",
    "residual_autoencoder",
    "residual_vae",
    "residual_cnn_1d",
    "conditional_diffusion_1d",
    "residual_unet_1d",
    "split_background_peak",
    "gated_residual_autoencoder",
)


def available_model_types() -> tuple[str, ...]:
    return MODEL_TYPES


class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, conditioning_dim: int = 0):
        super().__init__()
        self.input_dim = input_dim
        self.conditioning_dim = conditioning_dim
        self.net = nn.Sequential(
            nn.Linear(input_dim + conditioning_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, simulated_counts_log1p: torch.Tensor, conditioning: torch.Tensor | None = None) -> torch.Tensor:
        if conditioning is None:
            conditioning = simulated_counts_log1p.new_zeros((simulated_counts_log1p.shape[0], self.conditioning_dim))
        inputs = torch.cat([simulated_counts_log1p, conditioning], dim=1)
        return self.net(inputs)


class ResidualAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 128, hidden_dim: int = 256, conditioning_dim: int = 0):
        super().__init__()
        self.input_dim = input_dim
        self.conditioning_dim = conditioning_dim
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + conditioning_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + conditioning_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, simulated_counts_log1p: torch.Tensor, conditioning: torch.Tensor | None = None) -> torch.Tensor:
        if conditioning is None:
            conditioning = simulated_counts_log1p.new_zeros((simulated_counts_log1p.shape[0], self.conditioning_dim))
        latent = self.encoder(torch.cat([simulated_counts_log1p, conditioning], dim=1))
        return self.decoder(torch.cat([latent, conditioning], dim=1))


class ResidualVAE(nn.Module):
    def __init__(
        self,
        input_dim: int,
        latent_dim: int = 128,
        hidden_dim: int = 256,
        conditioning_dim: int = 0,
        beta: float = 1e-3,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.conditioning_dim = conditioning_dim
        self.beta = beta
        self.encoder = nn.Sequential(
            nn.Linear(input_dim + conditioning_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.mu_head = nn.Linear(hidden_dim, latent_dim)
        self.logvar_head = nn.Linear(hidden_dim, latent_dim)
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim + conditioning_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, simulated_counts_log1p: torch.Tensor, conditioning: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        if conditioning is None:
            conditioning = simulated_counts_log1p.new_zeros((simulated_counts_log1p.shape[0], self.conditioning_dim))
        encoded = self.encoder(torch.cat([simulated_counts_log1p, conditioning], dim=1))
        mu = self.mu_head(encoded)
        logvar = self.logvar_head(encoded)
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            latent = mu + eps * std
        else:
            latent = mu
        delta_pred = self.decoder(torch.cat([latent, conditioning], dim=1))
        kl_loss = -0.5 * torch.sum(1.0 + logvar - mu.pow(2) - logvar.exp(), dim=1).mean()
        return {
            "delta_pred": delta_pred,
            "aux_loss": self.beta * kl_loss,
            "kl_loss": kl_loss,
        }


class GatedResidualAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 128, hidden_dim: int = 256, conditioning_dim: int = 0):
        super().__init__()
        self.input_dim = input_dim
        self.conditioning_dim = conditioning_dim
        conditioning_hidden = max(32, hidden_dim // 2)
        conditioning_embed_dim = max(16, hidden_dim // 4) if conditioning_dim > 0 else 0
        self.conditioning_embed_dim = conditioning_embed_dim
        self.signal_encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
        )
        self.conditioning_encoder = (
            nn.Sequential(
                nn.Linear(conditioning_dim, conditioning_hidden),
                nn.ReLU(),
                nn.Linear(conditioning_hidden, conditioning_embed_dim),
                nn.ReLU(),
            )
            if conditioning_dim > 0
            else None
        )
        fused_dim = hidden_dim + conditioning_embed_dim
        self.latent_head = nn.Linear(fused_dim, latent_dim)
        decoder_input_dim = latent_dim + conditioning_embed_dim
        self.decoder = nn.Sequential(
            nn.Linear(decoder_input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )
        gate_hidden_dim = max(32, hidden_dim // 4)
        self.alpha_head = nn.Sequential(
            nn.Linear(decoder_input_dim, gate_hidden_dim),
            nn.ReLU(),
            nn.Linear(gate_hidden_dim, 1),
        )

    def _conditioning_embedding(
        self,
        simulated_counts_log1p: torch.Tensor,
        conditioning: torch.Tensor | None,
    ) -> torch.Tensor | None:
        if self.conditioning_dim <= 0:
            return None
        if conditioning is None:
            conditioning = simulated_counts_log1p.new_zeros((simulated_counts_log1p.shape[0], self.conditioning_dim))
        return self.conditioning_encoder(conditioning)

    def forward(
        self,
        simulated_counts_log1p: torch.Tensor,
        conditioning: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        signal_hidden = self.signal_encoder(simulated_counts_log1p)
        conditioning_embedding = self._conditioning_embedding(simulated_counts_log1p, conditioning)
        if conditioning_embedding is None:
            fused_hidden = signal_hidden
        else:
            fused_hidden = torch.cat([signal_hidden, conditioning_embedding], dim=1)
        latent = self.latent_head(fused_hidden)
        if conditioning_embedding is None:
            decoder_inputs = latent
        else:
            decoder_inputs = torch.cat([latent, conditioning_embedding], dim=1)
        raw_delta_pred = self.decoder(decoder_inputs)
        sample_alpha = torch.sigmoid(self.alpha_head(decoder_inputs))
        delta_pred = raw_delta_pred * sample_alpha
        return {
            "delta_pred": delta_pred,
            "raw_delta_pred": raw_delta_pred,
            "sample_alpha": sample_alpha.squeeze(1),
            "alpha_mean": sample_alpha.mean(),
        }


def _conditioning_map(
    signal: torch.Tensor,
    conditioning: torch.Tensor | None,
    conditioning_dim: int,
) -> torch.Tensor:
    batch_size, _, length = signal.shape
    if conditioning_dim <= 0:
        return signal
    if conditioning is None:
        conditioning = signal.new_zeros((batch_size, conditioning_dim))
    expanded = conditioning.unsqueeze(-1).expand(batch_size, conditioning_dim, length)
    return torch.cat([signal, expanded], dim=1)


class ResidualCNN1D(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, conditioning_dim: int = 0):
        super().__init__()
        base_channels = max(16, hidden_dim // 8)
        in_channels = 1 + conditioning_dim
        self.conditioning_dim = conditioning_dim
        self.net = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=9, padding=4),
            nn.ReLU(),
            nn.Conv1d(base_channels, base_channels * 2, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(base_channels * 2, base_channels * 2, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(base_channels * 2, base_channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(base_channels, 1, kernel_size=1),
        )

    def forward(self, simulated_counts_log1p: torch.Tensor, conditioning: torch.Tensor | None = None) -> torch.Tensor:
        signal = simulated_counts_log1p.unsqueeze(1)
        inputs = _conditioning_map(signal, conditioning, self.conditioning_dim)
        return self.net(inputs).squeeze(1)


def _diffusion_betas(diffusion_steps: int, schedule: str) -> torch.Tensor:
    if schedule == "linear":
        return torch.linspace(1e-4, 2e-2, diffusion_steps, dtype=torch.float32)
    if schedule == "cosine":
        step_grid = torch.linspace(0, diffusion_steps, diffusion_steps + 1, dtype=torch.float32)
        offset = 0.008
        alphas_cumprod = torch.cos(((step_grid / diffusion_steps) + offset) / (1.0 + offset) * math.pi / 2.0).pow(2)
        alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
        betas = 1.0 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
        return betas.clamp(1e-4, 0.999)
    raise ValueError(f"Unsupported diffusion beta schedule '{schedule}'.")


class ConditionalDiffusionResidual1D(nn.Module):
    """Conditional DDPM-style residual corrector for simulated-to-real deltas."""

    def __init__(
        self,
        input_dim: int,
        hidden_dim: int = 256,
        conditioning_dim: int = 0,
        diffusion_steps: int = 32,
        diffusion_beta_schedule: str = "cosine",
        diffusion_target_scale: float = 1.0,
    ):
        super().__init__()
        if diffusion_steps < 2:
            raise ValueError(f"diffusion_steps must be at least 2, got {diffusion_steps}.")
        if diffusion_beta_schedule not in {"linear", "cosine"}:
            raise ValueError(
                f"Unsupported diffusion_beta_schedule '{diffusion_beta_schedule}'. "
                "Expected one of ['linear', 'cosine']."
            )
        if diffusion_target_scale <= 0:
            raise ValueError(f"diffusion_target_scale must be positive, got {diffusion_target_scale}.")
        self.input_dim = int(input_dim)
        self.conditioning_dim = int(conditioning_dim)
        self.diffusion_steps = int(diffusion_steps)
        self.diffusion_beta_schedule = diffusion_beta_schedule
        base_channels = max(16, min(64, hidden_dim // 8))
        in_channels = 3 + self.conditioning_dim
        self.denoiser = nn.Sequential(
            nn.Conv1d(in_channels, base_channels, kernel_size=9, padding=4),
            nn.ReLU(),
            nn.Conv1d(base_channels, base_channels * 2, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(base_channels * 2, base_channels * 2, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(base_channels * 2, base_channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(base_channels, 1, kernel_size=1),
        )
        betas = _diffusion_betas(self.diffusion_steps, diffusion_beta_schedule)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = torch.cat([torch.ones(1, dtype=torch.float32), alphas_cumprod[:-1]], dim=0)
        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas", torch.sqrt(1.0 / alphas))
        self.register_buffer("posterior_variance", posterior_variance.clamp_min(1e-8))
        self.register_buffer("diffusion_target_scale", torch.tensor(float(diffusion_target_scale), dtype=torch.float32))

    def set_diffusion_target_scale(self, value: float) -> None:
        if value <= 0:
            raise ValueError(f"diffusion target scale must be positive, got {value}.")
        self.diffusion_target_scale.fill_(float(value))

    def _scale_delta(self, delta: torch.Tensor) -> torch.Tensor:
        scale = self.diffusion_target_scale.to(dtype=delta.dtype, device=delta.device).clamp_min(1e-8)
        return delta / scale

    def _unscale_delta(self, delta: torch.Tensor) -> torch.Tensor:
        scale = self.diffusion_target_scale.to(dtype=delta.dtype, device=delta.device)
        return delta * scale

    def _extract(self, values: torch.Tensor, timesteps: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return values.gather(0, timesteps).view(-1, 1).to(dtype=target.dtype, device=target.device)

    def _model_inputs(
        self,
        simulated_counts_log1p: torch.Tensor,
        noisy_delta: torch.Tensor,
        timesteps: torch.Tensor,
        conditioning: torch.Tensor | None,
    ) -> torch.Tensor:
        signal = simulated_counts_log1p.unsqueeze(1)
        noisy = noisy_delta.unsqueeze(1)
        t_scaled = timesteps.to(dtype=signal.dtype).view(-1, 1, 1)
        t_scaled = t_scaled / max(float(self.diffusion_steps - 1), 1.0)
        t_map = t_scaled.expand(signal.shape[0], 1, signal.shape[-1])
        inputs = torch.cat([signal, noisy, t_map], dim=1)
        return _conditioning_map(inputs, conditioning, self.conditioning_dim)

    def predict_noise(
        self,
        simulated_counts_log1p: torch.Tensor,
        noisy_delta: torch.Tensor,
        timesteps: torch.Tensor,
        conditioning: torch.Tensor | None = None,
    ) -> torch.Tensor:
        inputs = self._model_inputs(simulated_counts_log1p, noisy_delta, timesteps, conditioning)
        return self.denoiser(inputs).squeeze(1)

    def q_sample(self, delta_true: torch.Tensor, timesteps: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        sqrt_alpha = self._extract(self.sqrt_alphas_cumprod, timesteps, delta_true)
        sqrt_one_minus = self._extract(self.sqrt_one_minus_alphas_cumprod, timesteps, delta_true)
        return sqrt_alpha * delta_true + sqrt_one_minus * noise

    def diffusion_loss(
        self,
        simulated_counts_log1p: torch.Tensor,
        delta_true: torch.Tensor,
        conditioning: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        timesteps = torch.randint(
            0,
            self.diffusion_steps,
            (delta_true.shape[0],),
            device=delta_true.device,
        )
        noise = torch.randn_like(delta_true)
        delta_scaled = self._scale_delta(delta_true)
        noisy_delta = self.q_sample(delta_scaled, timesteps, noise)
        predicted_noise = self.predict_noise(simulated_counts_log1p, noisy_delta, timesteps, conditioning)
        loss = F.mse_loss(predicted_noise, noise)
        return {
            "loss": loss,
            "diffusion_noise_mse": loss.detach(),
            "diffusion_target_scale": self.diffusion_target_scale.detach(),
        }

    @torch.no_grad()
    def sample_delta(
        self,
        simulated_counts_log1p: torch.Tensor,
        conditioning: torch.Tensor | None = None,
        *,
        sample_steps: int | None = None,
    ) -> torch.Tensor:
        steps = self.diffusion_steps if sample_steps is None else int(sample_steps)
        if steps <= 0 or steps > self.diffusion_steps:
            raise ValueError(f"sample_steps must be in [1, {self.diffusion_steps}], got {steps}.")
        step_indices = torch.linspace(
            self.diffusion_steps - 1,
            0,
            steps,
            device=simulated_counts_log1p.device,
        ).round().long().unique(sorted=True).flip(0)
        delta = torch.randn_like(simulated_counts_log1p)
        for step in step_indices.tolist():
            timesteps = torch.full(
                (simulated_counts_log1p.shape[0],),
                int(step),
                device=simulated_counts_log1p.device,
                dtype=torch.long,
            )
            predicted_noise = self.predict_noise(simulated_counts_log1p, delta, timesteps, conditioning)
            beta_t = self._extract(self.betas, timesteps, delta)
            sqrt_one_minus = self._extract(self.sqrt_one_minus_alphas_cumprod, timesteps, delta)
            sqrt_recip_alpha = self._extract(self.sqrt_recip_alphas, timesteps, delta)
            model_mean = sqrt_recip_alpha * (delta - beta_t * predicted_noise / sqrt_one_minus)
            if step > 0:
                variance = self._extract(self.posterior_variance, timesteps, delta)
                delta = model_mean + torch.sqrt(variance) * torch.randn_like(delta)
            else:
                delta = model_mean
        return self._unscale_delta(delta)

    def predict_delta(self, model_inputs, conditioning):
        device = next(self.parameters()).device
        sim_tensor = torch.as_tensor(model_inputs, dtype=torch.float32, device=device)
        conditioning_tensor = torch.as_tensor(conditioning, dtype=torch.float32, device=device)
        was_training = self.training
        self.eval()
        with torch.no_grad():
            delta = self.sample_delta(sim_tensor, conditioning_tensor)
        if was_training:
            self.train()
        return delta.detach().cpu().numpy()

    def forward(self, simulated_counts_log1p: torch.Tensor, conditioning: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
        delta_pred = self.sample_delta(simulated_counts_log1p, conditioning)
        return {"delta_pred": delta_pred}


class _DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv1d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.block(inputs)


def _resize_skip_connection(source: torch.Tensor, *, target_length: int) -> torch.Tensor:
    if source.shape[-1] == target_length:
        return source
    return F.interpolate(source, size=target_length, mode="linear", align_corners=False)


class ShallowResidualUNet1D(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, conditioning_dim: int = 0):
        super().__init__()
        base_channels = max(16, hidden_dim // 8)
        self.conditioning_dim = conditioning_dim
        in_channels = 1 + conditioning_dim
        self.enc1 = _DoubleConv(in_channels, base_channels)
        self.pool1 = nn.MaxPool1d(2)
        self.enc2 = _DoubleConv(base_channels, base_channels * 2)
        self.pool2 = nn.MaxPool1d(2)
        self.bottleneck = _DoubleConv(base_channels * 2, base_channels * 4)
        self.up1 = nn.ConvTranspose1d(base_channels * 4, base_channels * 2, kernel_size=2, stride=2)
        self.dec1 = _DoubleConv(base_channels * 4, base_channels * 2)
        self.up2 = nn.ConvTranspose1d(base_channels * 2, base_channels, kernel_size=2, stride=2)
        self.dec2 = _DoubleConv(base_channels * 2, base_channels)
        self.head = nn.Conv1d(base_channels, 1, kernel_size=1)

    def forward(self, simulated_counts_log1p: torch.Tensor, conditioning: torch.Tensor | None = None) -> torch.Tensor:
        signal = simulated_counts_log1p.unsqueeze(1)
        inputs = _conditioning_map(signal, conditioning, self.conditioning_dim)
        enc1 = self.enc1(inputs)
        enc2 = self.enc2(self.pool1(enc1))
        bottleneck = self.bottleneck(self.pool2(enc2))
        up1 = _resize_skip_connection(self.up1(bottleneck), target_length=enc2.shape[-1])
        dec1 = self.dec1(torch.cat([up1, enc2], dim=1))
        up2 = _resize_skip_connection(self.up2(dec1), target_length=enc1.shape[-1])
        dec2 = self.dec2(torch.cat([up2, enc1], dim=1))
        return self.head(dec2).squeeze(1)


class SplitBackgroundPeakCorrector(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 256, conditioning_dim: int = 0):
        super().__init__()
        base_channels = max(16, hidden_dim // 8)
        self.conditioning_dim = conditioning_dim
        branch_in = 1 + conditioning_dim
        self.background_branch = nn.Sequential(
            nn.Conv1d(branch_in, base_channels, kernel_size=33, padding=16),
            nn.ReLU(),
            nn.Conv1d(base_channels, 1, kernel_size=1),
        )
        self.peak_branch = nn.Sequential(
            nn.Conv1d(branch_in, base_channels, kernel_size=7, padding=3),
            nn.ReLU(),
            nn.Conv1d(base_channels, base_channels, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(base_channels, 1, kernel_size=1),
        )

    def forward(
        self,
        simulated_counts_log1p: torch.Tensor,
        conditioning: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        signal = simulated_counts_log1p.unsqueeze(1)
        smooth_signal = F.avg_pool1d(signal, kernel_size=65, stride=1, padding=32)
        background_inputs = _conditioning_map(smooth_signal, conditioning, self.conditioning_dim)
        high_frequency = signal - smooth_signal
        peak_inputs = _conditioning_map(high_frequency, conditioning, self.conditioning_dim)
        background_delta = self.background_branch(background_inputs)
        peak_delta = self.peak_branch(peak_inputs)
        delta_pred = (background_delta + peak_delta).squeeze(1)
        return {
            "delta_pred": delta_pred,
            "background_delta": background_delta.squeeze(1),
            "peak_delta": peak_delta.squeeze(1),
        }


def build_model(
    *,
    model_type: str,
    input_dim: int,
    hidden_dim: int = 256,
    latent_dim: int = 128,
    conditioning_dim: int = 0,
    beta_kl: float = 1e-3,
    diffusion_steps: int = 32,
    diffusion_beta_schedule: str = "cosine",
    diffusion_target_scale: float = 1.0,
) -> nn.Module:
    if model_type == "residual_mlp":
        return ResidualMLP(input_dim=input_dim, hidden_dim=hidden_dim, conditioning_dim=conditioning_dim)
    if model_type == "residual_autoencoder":
        return ResidualAutoencoder(
            input_dim=input_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            conditioning_dim=conditioning_dim,
        )
    if model_type == "residual_vae":
        return ResidualVAE(
            input_dim=input_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            conditioning_dim=conditioning_dim,
            beta=beta_kl,
        )
    if model_type == "gated_residual_autoencoder":
        return GatedResidualAutoencoder(
            input_dim=input_dim,
            latent_dim=latent_dim,
            hidden_dim=hidden_dim,
            conditioning_dim=conditioning_dim,
        )
    if model_type == "residual_cnn_1d":
        return ResidualCNN1D(input_dim=input_dim, hidden_dim=hidden_dim, conditioning_dim=conditioning_dim)
    if model_type == "conditional_diffusion_1d":
        return ConditionalDiffusionResidual1D(
            input_dim=input_dim,
            hidden_dim=hidden_dim,
            conditioning_dim=conditioning_dim,
            diffusion_steps=diffusion_steps,
            diffusion_beta_schedule=diffusion_beta_schedule,
            diffusion_target_scale=diffusion_target_scale,
        )
    if model_type == "residual_unet_1d":
        return ShallowResidualUNet1D(input_dim=input_dim, hidden_dim=hidden_dim, conditioning_dim=conditioning_dim)
    if model_type == "split_background_peak":
        return SplitBackgroundPeakCorrector(input_dim=input_dim, hidden_dim=hidden_dim, conditioning_dim=conditioning_dim)
    raise ValueError(
        f"Unsupported model_type '{model_type}'. "
        f"Expected one of {list(MODEL_TYPES)}."
    )
