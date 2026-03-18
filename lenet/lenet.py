from __future__ import annotations
from typing import TYPE_CHECKING
from paddle import nn
import math, paddle

if TYPE_CHECKING:
    from paddle import Tensor

__all__ = []

class LeNet(nn.Layer):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.features = nn.Sequential(
            nn.Conv2D(
                in_channels=1,
                out_channels=6,
                kernel_size=3,
                stride=1,
                padding=2
            ),
            nn.LeakyReLU(),
            nn.MaxPool2D(2, 2),
            nn.Conv2D(
                in_channels=6,
                out_channels=16,
                kernel_size=5,
                stride=1,
                padding=0
            ),
            nn.LeakyReLU(),
            nn.MaxPool2D(2, 2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(
                in_features=400,
                out_features=120
            ),
            nn.Linear(
                in_features=120,
                out_features=84
            ),
            nn.Linear(
                in_features=84,
                out_features=num_classes
            ),
        )

        for m in self.modules():
            if isinstance(m, nn.Conv2D):
                nn.init.kaiming_normal_(m.weight, nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: Tensor) -> Tensor:
        x = self.features(x)
        if self.num_classes > 0:
            x = self.fc(x)
        return x
