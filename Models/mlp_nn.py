import torch
import torch.nn as nn
from _01_base_nn import BaseLightningModule

class ScaledSigmoid(nn.Module):
    def __init__(self, scale_factor=100):
        super().__init__()
        self.scale_factor = scale_factor

    def forward(self, x):
        return torch.sigmoid(x) * self.scale_factor

class MLP(BaseLightningModule):
    def __init__(self, input_dim=16384, input_channels=2, output_size=56, layer_sizes=[1024,1024,1024,1024,1024], lr=1e-3, activation_func=nn.ReLU(), **kwargs):
        super().__init__(lr=lr, **kwargs)
        layers = [nn.BatchNorm1d(input_dim*input_channels)]
        for i in range(len(layer_sizes)):
            layers.append(nn.Linear(input_dim*input_channels if i == 0 else layer_sizes[i-1], layer_sizes[i]))
            layers.append(activation_func)
        layers.append(nn.Linear(layer_sizes[-1], output_size))
        layers.append(ScaledSigmoid())
        self.layers = nn.Sequential(*layers)
        print(self.layers)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.layers(x)
        return x

