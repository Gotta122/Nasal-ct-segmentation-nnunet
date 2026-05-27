from __future__ import annotations

from typing import Optional

import numpy as np
from scipy import linalg
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import Inception_V3_Weights, inception_v3


def ssim_index(
    x: torch.Tensor,
    y: torch.Tensor,
    data_range: float = 2.0,
    window_size: int = 11,
    eps: float = 1e-8,
) -> torch.Tensor:
    if x.shape != y.shape:
        raise ValueError(f"Shape mismatch: {x.shape} vs {y.shape}")

    c1 = (0.01 * data_range) ** 2
    c2 = (0.03 * data_range) ** 2
    padding = window_size // 2

    mu_x = F.avg_pool2d(x, kernel_size=window_size, stride=1, padding=padding)
    mu_y = F.avg_pool2d(y, kernel_size=window_size, stride=1, padding=padding)

    sigma_x = F.avg_pool2d(x * x, kernel_size=window_size, stride=1, padding=padding) - mu_x.pow(2)
    sigma_y = F.avg_pool2d(y * y, kernel_size=window_size, stride=1, padding=padding) - mu_y.pow(2)
    sigma_xy = F.avg_pool2d(x * y, kernel_size=window_size, stride=1, padding=padding) - mu_x * mu_y

    sigma_x = torch.clamp(sigma_x, min=0.0)
    sigma_y = torch.clamp(sigma_y, min=0.0)

    numerator = (2.0 * mu_x * mu_y + c1) * (2.0 * sigma_xy + c2)
    denominator = (mu_x.pow(2) + mu_y.pow(2) + c1) * (sigma_x + sigma_y + c2) + eps
    ssim_map = numerator / denominator
    return ssim_map.mean()


class SSIMLoss(nn.Module):
    def __init__(self, data_range: float = 2.0, window_size: int = 11) -> None:
        super().__init__()
        self.data_range = data_range
        self.window_size = window_size

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return 1.0 - ssim_index(x, y, data_range=self.data_range, window_size=self.window_size)


def psnr_value(x: torch.Tensor, y: torch.Tensor, data_range: float = 2.0, eps: float = 1e-8) -> torch.Tensor:
    mse = F.mse_loss(x, y)
    mse = torch.clamp(mse, min=eps)
    return 20.0 * torch.log10(torch.tensor(data_range, device=x.device)) - 10.0 * torch.log10(mse)


def mae_value(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.l1_loss(x, y)


def _sobel_kernels(device: torch.device, dtype: torch.dtype):
    kx = torch.tensor(
        [[1, 0, -1], [2, 0, -2], [1, 0, -1]],
        dtype=dtype,
        device=device,
    ).view(1, 1, 3, 3)
    ky = torch.tensor(
        [[1, 2, 1], [0, 0, 0], [-1, -2, -1]],
        dtype=dtype,
        device=device,
    ).view(1, 1, 3, 3)
    return kx, ky


def gradient_loss(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    if x.shape[1] != 1 or y.shape[1] != 1:
        raise ValueError("gradient_loss expects single-channel images.")
    kx, ky = _sobel_kernels(x.device, x.dtype)
    grad_x = torch.abs(F.conv2d(x, kx, padding=1)) + torch.abs(F.conv2d(x, ky, padding=1))
    grad_y = torch.abs(F.conv2d(y, kx, padding=1)) + torch.abs(F.conv2d(y, ky, padding=1))
    return F.l1_loss(grad_x, grad_y)


class FIDComputer:
    def __init__(self, device: torch.device | str, max_samples: int = 512) -> None:
        self.device = torch.device(device)
        self.max_samples = max_samples
        self.available = True
        self.error_message = ""
        self.real_features = []
        self.fake_features = []
        self.count = 0

        try:
            weights = Inception_V3_Weights.IMAGENET1K_V1
            self.model = inception_v3(weights=weights, aux_logits=False, transform_input=False)
            self.model.fc = nn.Identity()
            self.model.eval().to(self.device)
        except Exception as exc:
            self.available = False
            self.error_message = (
                "FID unavailable. Pretrained Inception weights could not be loaded. "
                f"Original error: {exc}"
            )
            self.model = None

    def reset(self) -> None:
        self.real_features = []
        self.fake_features = []
        self.count = 0

    @torch.no_grad()
    def _extract_features(self, x: torch.Tensor) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("FID model is not available.")

        x = x.clamp(-1.0, 1.0)
        x = (x + 1.0) * 0.5
        if x.shape[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        feat = self.model(x)
        if isinstance(feat, tuple):
            feat = feat[0]
        return feat.detach().cpu().numpy()

    @torch.no_grad()
    def update(self, real_images: torch.Tensor, fake_images: torch.Tensor) -> None:
        if not self.available:
            return
        remaining = self.max_samples - self.count
        if remaining <= 0:
            return

        batch_n = min(real_images.shape[0], remaining)
        if batch_n <= 0:
            return

        real_feat = self._extract_features(real_images[:batch_n].to(self.device))
        fake_feat = self._extract_features(fake_images[:batch_n].to(self.device))

        self.real_features.append(real_feat)
        self.fake_features.append(fake_feat)
        self.count += batch_n

    def compute(self) -> Optional[float]:
        if not self.available:
            return None
        if self.count < 2:
            return None

        real = np.concatenate(self.real_features, axis=0)
        fake = np.concatenate(self.fake_features, axis=0)

        mu_real = np.mean(real, axis=0)
        mu_fake = np.mean(fake, axis=0)
        sigma_real = np.cov(real, rowvar=False)
        sigma_fake = np.cov(fake, rowvar=False)

        diff = mu_real - mu_fake
        covmean, _ = linalg.sqrtm(sigma_real @ sigma_fake, disp=False)

        if not np.isfinite(covmean).all():
            offset = np.eye(sigma_real.shape[0]) * 1e-6
            covmean = linalg.sqrtm((sigma_real + offset) @ (sigma_fake + offset))

        if np.iscomplexobj(covmean):
            covmean = covmean.real

        fid = diff.dot(diff) + np.trace(sigma_real + sigma_fake - 2.0 * covmean)
        return float(fid)
