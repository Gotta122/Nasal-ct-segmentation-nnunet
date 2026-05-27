from __future__ import annotations

import torch
import torch.nn as nn


class DiscBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int = 2) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=4,
                stride=stride,
                padding=1,
                bias=False,
                padding_mode="reflect",
            ),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PatchDiscriminator(nn.Module):
    def __init__(self, cond_channels: int = 1, image_channels: int = 1, base_channels: int = 64) -> None:
        super().__init__()
        in_channels = cond_channels + image_channels

        self.initial = nn.Sequential(
            nn.Conv2d(
                in_channels,
                base_channels,
                kernel_size=4,
                stride=2,
                padding=1,
                padding_mode="reflect",
            ),
            nn.LeakyReLU(0.2, inplace=True),
        )

        self.model = nn.Sequential(
            DiscBlock(base_channels, base_channels * 2, stride=2),
            DiscBlock(base_channels * 2, base_channels * 4, stride=2),
            DiscBlock(base_channels * 4, base_channels * 8, stride=1),
            nn.Conv2d(
                base_channels * 8,
                1,
                kernel_size=4,
                stride=1,
                padding=1,
                padding_mode="reflect",
            ),
        )

    def forward(self, cond: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
        x = torch.cat([cond, image], dim=1)
        x = self.initial(x)
        return self.model(x)
