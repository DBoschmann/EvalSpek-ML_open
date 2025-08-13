import torch
import torch.nn as nn
from _01_base_nn import BaseLightningModule

class ScaledSigmoid(nn.Module):
    def __init__(self, scale_factor=100):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        return torch.sigmoid(x) * self.scale_factor

class Autoencoder(BaseLightningModule):
    def __init__(self, input_dim=16384, latent_dim=56, lr=1e-3, layer_sizes=[2048, 1024, 512, 256], activation_func=nn.ReLU(), **kwargs):
        super().__init__(lr=lr, **kwargs)
        # Encoder
        encoder_layers = [nn.BatchNorm1d(input_dim)]
        for i in range(len(layer_sizes)):
            encoder_layers.append(nn.Linear(input_dim if i == 0 else layer_sizes[i-1], layer_sizes[i]))
            encoder_layers.append(activation_func)
        encoder_layers.append(nn.Linear(layer_sizes[-1], latent_dim))
        encoder_layers.append(ScaledSigmoid())
        self.encoder = nn.Sequential(*encoder_layers)

        # Decoder
        decoder_layers = []
        reversed_sizes = list(reversed(layer_sizes))
        for i in range(len(reversed_sizes)):
            decoder_layers.append(nn.Linear(latent_dim if i == 0 else reversed_sizes[i-1], reversed_sizes[i]))
            decoder_layers.append(activation_func)
        decoder_layers.append(nn.Linear(reversed_sizes[-1], input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

    def forward(self, x):
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return encoded, decoded

    def loss_fn(self, y_hat, y):
        # y_hat: (encoded, decoded), y: (target_encoded, original)
        # y_hat: [batch, 56], y: [batch, 2, 56]
        if y.dim() == 3 and y.shape[1] == 2:
            y = y[:, 0, :]  # Use only the first channel as target
        encoded, decoded = y_hat
        target_encoded, original = y
        reconstruction_loss = nn.MSELoss()(decoded, original)
        latent_loss = nn.MSELoss()(encoded, target_encoded)
        return reconstruction_loss + 1000 * latent_loss