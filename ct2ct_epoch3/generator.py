from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

import config


class DoubleConv(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False, padding_mode="reflect"),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False, padding_mode="reflect"),
            nn.InstanceNorm2d(out_channels, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.conv = DoubleConv(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        x = self.dropout(x)
        return self.conv(x)


class ResidualUNet(nn.Module):
    def __init__(self, in_channels: int = 1, base_channels: int = 32, dropout: float = 0.2) -> None:
        super().__init__()
        self.in_conv = DoubleConv(in_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.down4 = Down(base_channels * 8, base_channels * 8)

        self.bottleneck_pool = nn.MaxPool2d(2)
        self.bottleneck_conv = DoubleConv(base_channels * 8, base_channels * 16)
        self.bottleneck_dropout = nn.Dropout2d(dropout)

        self.up1 = Up(base_channels * 16, base_channels * 8, base_channels * 8, dropout=dropout)
        self.up2 = Up(base_channels * 8, base_channels * 8, base_channels * 4, dropout=dropout)
        self.up3 = Up(base_channels * 4, base_channels * 4, base_channels * 2)
        self.up4 = Up(base_channels * 2, base_channels * 2, base_channels)
        self.up5 = Up(base_channels, base_channels, base_channels)

        self.out_conv = nn.Conv2d(base_channels, 1, kernel_size=1)
        self.residual_scale = float(config.MAX_RESIDUAL_NORM)

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        s1 = self.in_conv(source)
        s2 = self.down1(s1)
        s3 = self.down2(s2)
        s4 = self.down3(s3)
        s5 = self.down4(s4)

        b = self.bottleneck_pool(s5)
        b = self.bottleneck_conv(b)
        b = self.bottleneck_dropout(b)

        x = self.up1(b, s5)
        x = self.up2(x, s4)
        x = self.up3(x, s3)
        x = self.up4(x, s2)
        x = self.up5(x, s1)

        residual = torch.tanh(self.out_conv(x)) * self.residual_scale
        fake = torch.clamp(source + residual, -1.0, 1.0)
        return fake
