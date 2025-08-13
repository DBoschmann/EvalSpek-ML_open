import torch
import torch.nn as nn
from _01_base_nn import BaseLightningModule

class LinearRegression(BaseLightningModule):
    def __init__(self, input_dim=16384, input_channel=2, output_dim=56, lr=1e-3, **kwargs):
        super().__init__(lr=lr, **kwargs)
        self.linear = nn.Linear(input_dim * input_channel, output_dim)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.linear(x)
        clipped = torch.clamp(x, min=0, max=100)
        tensor_sum = torch.sum(clipped)
        if tensor_sum == 0:
            return clipped
        return clipped * (100 / tensor_sum)