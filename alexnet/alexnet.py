from __future__ import annotations

from typing import TYPE_CHECKING
import math, paddle, paddle.nn as nn

if TYPE_CHECKING:
    from paddle import Tensor
    from paddle._typing import Size2

__all__ = []

class ConvPoolLayer(nn.Layer):
    def __init__(
            self,
            input_channels: int,
            output_channels: int,
            kernel_size: Size2,
            stride: Size2,
            padding: Size2,
            stdv: float
    ) -> None:
        super().__init__()
        self._conv = nn.Conv2D(
            in_channels=input_channels,
            out_channels=output_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            weight_attr=paddle.ParamAttr(initializer=nn.initializer.Uniform(-stdv, stdv)),
            bias_attr=paddle.ParamAttr(initializer=nn.initializer.Uniform(-stdv, stdv)),
        )
        self._relu = nn.LeakyReLU()
        self._pool = nn.MaxPool2D(kernel_size=3, stride=2)

    def forward(self, x: Tensor) -> Tensor:
        x = self._conv(x)
        x = self._relu(x)
        x = self._pool(x)
        return x


class FCLayer(nn.Layer):
    def __init__(self, in_features: int, out_features: int, stdv: float) -> None:
        super().__init__()
        self._fc = nn.Linear(
            in_features,
            out_features,
            weight_attr=paddle.ParamAttr(initializer=nn.initializer.Uniform(-stdv, stdv)),
            bias_attr=paddle.ParamAttr(initializer=nn.initializer.Uniform(-stdv, stdv))
        )
        self._relu = nn.LeakyReLU()
        self._dropout = nn.Dropout()

    def forward(self, x: Tensor) -> Tensor:
        x = self._fc(x)
        x = self._relu(x)
        x = self._dropout(x)
        return x


class AlexNet(nn.Layer):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.features = nn.Sequential(
            # Output: 128*128*1 -> 30*30*96 -> 14*14*96
            ConvPoolLayer(input_channels=1, output_channels=96, kernel_size=11, stride=4, padding=0, stdv=1/math.sqrt(11*11)),
            # Output: 14*14*96 -> 14*14*256 -> 6*6*256
            ConvPoolLayer(input_channels=96, output_channels=256, kernel_size=5, stride=1, padding=2, stdv=1/math.sqrt(96*5*5)),
            # Output: 6*6*256 -> 6*6*384
            nn.Conv2D(
                in_channels=256,
                out_channels=384,
                kernel_size=3,
                stride=1,
                padding=1,
                weight_attr=paddle.ParamAttr(initializer=nn.initializer.Uniform(-1/math.sqrt(256*3*3), 1/math.sqrt(256*3*3))),
                bias_attr=paddle.ParamAttr(initializer=nn.initializer.Uniform(-1/math.sqrt(256*3*3), 1/math.sqrt(256*3*3)))
            ),
            # Output: 6*6*384 -> 6*6*384
            nn.Conv2D(
                in_channels=384,
                out_channels=384,
                kernel_size=3,
                stride=1,
                padding=1,
                weight_attr=paddle.ParamAttr(initializer=nn.initializer.Uniform(-1/math.sqrt(384*3*3), 1/math.sqrt(384*3*3))),
                bias_attr=paddle.ParamAttr(initializer=nn.initializer.Uniform(-1/math.sqrt(384*3*3), 1/math.sqrt(384*3*3)))
            ),
            # Output: 6*6*384 -> 2*2*256
            ConvPoolLayer(input_channels=384, output_channels=256, kernel_size=3, stride=1, padding=1, stdv=1/math.sqrt(384*3*3))
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            FCLayer(in_features=256*2*2, out_features=4096, stdv=1/math.sqrt(256*2*2)),
            FCLayer(in_features=4096, out_features=4096, stdv=1/math.sqrt(4096)),
            nn.Linear(
                4096,
                num_classes,
                weight_attr=paddle.ParamAttr(initializer=nn.initializer.Uniform(-1/math.sqrt(4096), 1/math.sqrt(4096))),
                bias_attr=paddle.ParamAttr(initializer=nn.initializer.Uniform(-1/math.sqrt(4096), 1/math.sqrt(4096)))
            )
        )

    def forward(self, x: Tensor) -> Tensor:
        x = self.features(x)
        if self.num_classes > 0:
            x = self.classifier(x)
        return x
