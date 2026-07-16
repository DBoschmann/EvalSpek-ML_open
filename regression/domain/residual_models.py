from __future__ import annotations

import torch
from torch import nn


def residual_target(real_counts_log1p: torch.Tensor, simulated_counts_log1p: torch.Tensor) -> torch.Tensor:
    return real_counts_log1p - simulated_counts_log1p


class ResidualMLP(nn.Module):
    def __init__(self, input_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, simulated_counts_log1p: torch.Tensor) -> torch.Tensor:
        return self.net(simulated_counts_log1p)


class ResidualAutoencoder(nn.Module):
    def __init__(self, input_dim: int, latent_dim: int = 128):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.Linear(512, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 512),
            nn.ReLU(),
            nn.Linear(512, input_dim),
        )

    def forward(self, simulated_counts_log1p: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(simulated_counts_log1p)
        return self.decoder(latent)


class ConditionalResidualMLP(nn.Module):
    def __init__(self, input_dim: int, condition_dim: int, hidden_dim: int = 512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim + condition_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, input_dim),
        )

    def forward(self, simulated_counts_log1p: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([simulated_counts_log1p, condition], dim=-1))
