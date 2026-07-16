from __future__ import annotations

import math

import torch
from torch import nn


class MLPRegressor(nn.Module):
    def __init__(self, input_dim: int, target_dim: int, hidden_dim: int = 256, depth: int = 3, dropout: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = []
        current_dim = input_dim
        for _ in range(max(1, depth)):
            layers.extend(
                [
                    nn.Linear(current_dim, hidden_dim),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            current_dim = hidden_dim
        self.encoder = nn.Sequential(*layers)
        self.head = nn.Linear(current_dim, target_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        flat = inputs.view(inputs.size(0), -1)
        return self.head(self.encoder(flat))


class CNNRegressor(nn.Module):
    def __init__(self, input_length: int, target_dim: int, base_channels: int = 32, depth: int = 3, dropout: float = 0.1):
        super().__init__()
        layers: list[nn.Module] = []
        in_channels = 1
        channels = base_channels
        for stage_index in range(max(1, depth)):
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
        self.encoder = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(in_channels, target_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = inputs.unsqueeze(1)
        x = self.encoder(x)
        x = self.pool(x).squeeze(-1)
        x = self.dropout(x)
        return self.head(x)


class PositionalEncoding(nn.Module):
    def __init__(self, embed_dim: int, max_len: int = 2048):
        super().__init__()
        positions = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, embed_dim, 2, dtype=torch.float32) * (-math.log(10000.0) / embed_dim))
        encoding = torch.zeros(max_len, embed_dim, dtype=torch.float32)
        encoding[:, 0::2] = torch.sin(positions * div_term)
        encoding[:, 1::2] = torch.cos(positions * div_term)
        self.register_buffer("encoding", encoding.unsqueeze(0), persistent=False)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return inputs + self.encoding[:, : inputs.size(1)]


class TransformerRegressor(nn.Module):
    def __init__(
        self,
        input_length: int,
        target_dim: int,
        patch_size: int = 64,
        embed_dim: int = 128,
        num_heads: int = 4,
        num_layers: int = 2,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.patch_size = patch_size
        self.num_patches = math.ceil(input_length / patch_size)
        self.patch_proj = nn.Linear(patch_size, embed_dim)
        self.position = PositionalEncoding(embed_dim=embed_dim, max_len=self.num_patches + 1)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, target_dim)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch_size, input_length = inputs.shape
        pad = self.num_patches * self.patch_size - input_length
        if pad > 0:
            inputs = torch.nn.functional.pad(inputs, (0, pad))
        patches = inputs.view(batch_size, self.num_patches, self.patch_size)
        x = self.patch_proj(patches)
        cls = self.cls_token.expand(batch_size, -1, -1)
        x = torch.cat([cls, x], dim=1)
        x = self.position(x)
        x = self.encoder(x)
        x = self.norm(x[:, 0])
        return self.head(x)


def build_neural_regressor(algorithm: str, *, input_dim: int, target_dim: int, params: dict[str, float | int]) -> nn.Module:
    if algorithm == "mlp_regressor":
        return MLPRegressor(
            input_dim=input_dim,
            target_dim=target_dim,
            hidden_dim=int(params["hidden_dim"]),
            depth=int(params["depth"]),
            dropout=float(params["dropout"]),
        )
    if algorithm == "cnn_regressor":
        return CNNRegressor(
            input_length=input_dim,
            target_dim=target_dim,
            base_channels=int(params["base_channels"]),
            depth=int(params["depth"]),
            dropout=float(params["dropout"]),
        )
    if algorithm == "transformer_regressor":
        return TransformerRegressor(
            input_length=input_dim,
            target_dim=target_dim,
            patch_size=int(params["patch_size"]),
            embed_dim=int(params["embed_dim"]),
            num_heads=int(params["num_heads"]),
            num_layers=int(params["num_layers"]),
            dropout=float(params["dropout"]),
        )
    raise ValueError(f"Unsupported neural regression algorithm '{algorithm}'.")
