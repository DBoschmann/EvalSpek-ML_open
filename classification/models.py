from __future__ import annotations

import functools
import warnings

import torch
from torch import nn


@functools.lru_cache(maxsize=1)
def _load_torchvision_resnet18():
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"Failed to load image Python extension:.*",
            category=UserWarning,
        )
        try:
            from torchvision.models import resnet18 as torchvision_resnet18
        except (ImportError, RuntimeError, OSError):  # pragma: no cover
            return None
    return torchvision_resnet18


def is_torchvision_resnet18_available() -> bool:
    return _load_torchvision_resnet18() is not None


class ResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=False,
        )
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=False,
        )
        self.bn2 = nn.BatchNorm2d(out_channels)

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.shortcut(inputs)
        x = self.conv1(inputs)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = x + residual
        return self.relu(x)


class ResNet18LikeClassifier(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 2, base_channels: int = 32):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, base_channels, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(base_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.layer1 = self._make_stage(base_channels, base_channels, blocks=2, stride=1)
        self.layer2 = self._make_stage(base_channels, base_channels * 2, blocks=2, stride=2)
        self.layer3 = self._make_stage(base_channels * 2, base_channels * 4, blocks=2, stride=2)
        self.layer4 = self._make_stage(base_channels * 4, base_channels * 8, blocks=2, stride=2)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Linear(base_channels * 8, num_classes)

    @staticmethod
    def _make_stage(in_channels: int, out_channels: int, *, blocks: int, stride: int) -> nn.Sequential:
        layers = [ResidualBlock(in_channels, out_channels, stride=stride)]
        for _ in range(1, blocks):
            layers.append(ResidualBlock(out_channels, out_channels, stride=1))
        return nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.stem(inputs)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        return self.head(x)


class TorchvisionResNet18Classifier(nn.Module):
    def __init__(self, in_channels: int = 1, num_classes: int = 2):
        super().__init__()
        resnet18 = _load_torchvision_resnet18()
        if resnet18 is None:
            raise ImportError("torchvision is not installed.")
        model = resnet18(weights=None)
        model.conv1 = nn.Conv2d(
            in_channels,
            64,
            kernel_size=7,
            stride=2,
            padding=3,
            bias=False,
        )
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        self.model = model

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.model(inputs)


class SpectrumCNN1DClassifier(nn.Module):
    def __init__(self, input_channels: int = 1, num_classes: int = 2, base_channels: int = 32):
        super().__init__()
        channels = base_channels
        self.encoder = nn.Sequential(
            nn.Conv1d(input_channels, channels, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(channels),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(channels, channels * 2, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(channels * 2),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2),
            nn.Conv1d(channels * 2, channels * 4, kernel_size=5, stride=1, padding=2, bias=False),
            nn.BatchNorm1d(channels * 4),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool1d(1),
        )
        self.head = nn.Linear(channels * 4, num_classes)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        x = self.encoder(inputs)
        x = torch.flatten(x, 1)
        return self.head(x)


def build_classifier(
    *,
    backbone: str = "auto",
    in_channels: int = 1,
    input_ndim: int = 4,
    num_classes: int = 2,
    base_channels: int = 32,
) -> nn.Module:
    torchvision_resnet18 = _load_torchvision_resnet18()
    if backbone == "auto":
        if input_ndim != 4:
            raise ValueError("Backbone 'auto' currently supports only 2D image inputs with ndim=4.")
        if torchvision_resnet18 is not None:
            return TorchvisionResNet18Classifier(in_channels=in_channels, num_classes=num_classes)
        return ResNet18LikeClassifier(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
        )

    if backbone == "torchvision_resnet18":
        if input_ndim != 4:
            raise ValueError("Backbone 'torchvision_resnet18' requires 2D image inputs with ndim=4.")
        return TorchvisionResNet18Classifier(in_channels=in_channels, num_classes=num_classes)

    if backbone == "custom_resnet18_like":
        if input_ndim != 4:
            raise ValueError("Backbone 'custom_resnet18_like' requires 2D image inputs with ndim=4.")
        return ResNet18LikeClassifier(
            in_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
        )

    if backbone == "spectrum_cnn_1d":
        if input_ndim != 3:
            raise ValueError("Backbone 'spectrum_cnn_1d' requires 1D spectral inputs with ndim=3.")
        return SpectrumCNN1DClassifier(
            input_channels=in_channels,
            num_classes=num_classes,
            base_channels=base_channels,
        )

    raise ValueError(
        f"Unsupported backbone '{backbone}'. "
        "Expected one of ['auto', 'torchvision_resnet18', 'custom_resnet18_like', 'spectrum_cnn_1d']."
    )
