"""Lightweight configurable CNN for image classification inference benchmarking."""

from __future__ import annotations

import torch
import torch.nn as nn


class InferenceCNN(nn.Module):
    """Lightweight 2D CNN with Conv2d, ReLU, MaxPool2d, AdaptiveAvgPool2d, and Linear head."""

    model_type = "cnn"

    def __init__(
        self,
        in_channels: int = 3,
        image_size: int = 32,
        num_classes: int = 10,
        base_channels: int = 32,
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.image_size = int(image_size)
        self.num_classes = int(num_classes)
        self.base_channels = int(base_channels)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, self.base_channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(self.base_channels, self.base_channels * 2, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(self.base_channels * 2, self.base_channels * 4, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(self.base_channels * 4, 64),
            nn.ReLU(),
            nn.Linear(64, self.num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)

    def config_signature(self) -> str:
        return f"CNN:{self.in_channels}x{self.image_size}x{self.image_size}->C{self.base_channels}->{self.num_classes}"

    def make_input(self, batch_size: int, device: torch.device | str = "cuda") -> torch.Tensor:
        return torch.randn(
            int(batch_size),
            self.in_channels,
            self.image_size,
            self.image_size,
            device=torch.device(device),
            dtype=torch.float32,
        )
