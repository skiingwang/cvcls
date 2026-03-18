from __future__ import annotations

from typing import TYPE_CHECKING
import paddle, paddle.nn as nn

if TYPE_CHECKING:
    from paddle import Tensor
    from typing import Tuple

__all__ = []


class Inception(nn.Layer):
    def __init__(
            self,
            in_channels: int,
            out_channels1: int,
            out_channels2: Tuple[int, int],
            out_channels3: Tuple[int, int],
            out_channels_4: int
    ) -> None:
        super().__init__()

        self.branch1 = nn.Sequential(
            nn.Conv2D(in_channels=in_channels, out_channels=out_channels1, kernel_size=1, stride=1),
            nn.LeakyReLU()
        )
        self.branch2 = nn.Sequential(
            nn.Conv2D(in_channels=in_channels, out_channels=out_channels2[0], kernel_size=1, stride=1),
            nn.LeakyReLU(),
            nn.Conv2D(in_channels=out_channels2[0], out_channels=out_channels2[1], kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU()
        )
        self.branch3 = nn.Sequential(
            nn.Conv2D(in_channels=in_channels, out_channels=out_channels3[0], kernel_size=1, stride=1),
            nn.LeakyReLU(),
            nn.Conv2D(in_channels=out_channels3[0], out_channels=out_channels3[1], kernel_size=5, stride=1, padding=2),
            nn.LeakyReLU()
        )
        self.branch4 = nn.Sequential(
            nn.MaxPool2D(kernel_size=3, stride=1, padding=1),
            nn.LeakyReLU(),
            nn.Conv2D(in_channels=in_channels, out_channels=out_channels_4, kernel_size=1, stride=1),
            nn.LeakyReLU()
        )

    def forward(self, x: Tensor) -> Tensor:
        out1 = self.branch1(x)
        out2 = self.branch2(x)
        out3 = self.branch3(x)
        out4 = self.branch4(x)
        return paddle.concat([out1, out2, out3, out4], axis=1)


class GoogLeNet(nn.Layer):
    def __init__(self, num_classes: int = 2) -> None:
        super().__init__()
        self.num_classes = num_classes

        self.features = nn.Sequential(
            nn.Conv2D(in_channels=3, out_channels=64, kernel_size=7, stride=2, padding=3),
            nn.LeakyReLU(),
            nn.MaxPool2D(kernel_size=3, stride=2, padding=1),

            nn.Conv2D(in_channels=64, out_channels=64, kernel_size=1, stride=1),
            nn.LeakyReLU(),
            nn.Conv2D(in_channels=64, out_channels=192, kernel_size=3, padding=1),
            nn.LeakyReLU(),
            nn.MaxPool2D(kernel_size=3, stride=2, padding=1),

            Inception(192, 64, (96, 128), (16, 32), 32),
            Inception(256, 128, (128, 192), (32, 96), 64),
            nn.MaxPool2D(kernel_size=3, stride=2, padding=1),

            Inception(480, 192, (96, 208), (16, 48), 64),
            Inception(512, 160, (112, 224), (24, 64), 64),
            Inception(512, 128, (128, 256), (24, 64), 64),
            Inception(512, 112, (144, 288), (32, 64), 64),
            Inception(528, 256, (160, 320), (32, 128), 128),
            nn.MaxPool2D(kernel_size=3, stride=2, padding=1),

            Inception(832, 256, (160, 320), (32, 128), 128),
            Inception(832, 384, (192, 384), (48, 128), 128),
            nn.AdaptiveAvgPool2D(1)
        )

        if num_classes > 0:
            self.classifier = nn.Sequential(
                nn.Flatten(),
                # nn.Dropout(p=0.4, mode="downscale_in_infer"),
                nn.Linear(1024, num_classes),
            )

        for m in self.modules():
            if isinstance(m, nn.Conv2D):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.01)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: Tensor) -> Tensor:
        x = self.features(x)
        if self.num_classes > 0:
            x = self.classifier(x)
        return x
