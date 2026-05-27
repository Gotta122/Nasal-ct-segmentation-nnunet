from __future__ import annotations

import csv
import json
import random
from pathlib import Path
from typing import Dict

import numpy as np
import torch
import torch.nn as nn
from torchvision.utils import save_image

import config


class AverageMeter:
    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.sum = 0.0
        self.count = 0

    def update(self, value: float, n: int = 1) -> None:
        self.sum += float(value) * n
        self.count += int(n)

    @property
    def avg(self) -> float:
        if self.count == 0:
            return 0.0
        return self.sum / self.count


def seed_everything(seed: int = 42, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
    else:
        torch.backends.cudnn.benchmark = True
        torch.backends.cudnn.deterministic = False


def init_weights(module: nn.Module) -> None:
    classname = module.__class__.__name__
    if "Conv" in classname:
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.normal_(module.weight.data, 0.0, 0.02)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.zeros_(module.bias.data)
    elif "InstanceNorm" in classname or "BatchNorm" in classname:
        if hasattr(module, "weight") and module.weight is not None:
            nn.init.normal_(module.weight.data, 1.0, 0.02)
        if hasattr(module, "bias") and module.bias is not None:
            nn.init.zeros_(module.bias.data)


def maybe_synchronize() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def set_dropout_train(module: nn.Module) -> None:
    for child in module.modules():
        if isinstance(child, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            child.train()


def save_checkpoint(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, str(path))


def append_csv_row(csv_path: Path, row: Dict) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def save_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def save_visual_batch(
    source: torch.Tensor,
    fake: torch.Tensor,
    real: torch.Tensor,
    out_path: Path,
    max_items: int = 4,
) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)

    source_vis = (source[:max_items].clamp(-1.0, 1.0) + 1.0) * 0.5
    fake_vis = (fake[:max_items].clamp(-1.0, 1.0) + 1.0) * 0.5
    real_vis = (real[:max_items].clamp(-1.0, 1.0) + 1.0) * 0.5

    rows = []
    for idx in range(source_vis.shape[0]):
        rows.extend([source_vis[idx], fake_vis[idx], real_vis[idx]])

    grid = torch.stack(rows, dim=0)
    save_image(grid, str(out_path), nrow=3)


def autocast_context(enabled: bool):
    use_amp = enabled and torch.cuda.is_available()
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return torch.amp.autocast(device_type="cuda", enabled=use_amp)
    return torch.cuda.amp.autocast(enabled=use_amp)


def create_grad_scaler(enabled: bool):
    use_amp = enabled and torch.cuda.is_available()
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=use_amp)
    return torch.cuda.amp.GradScaler(enabled=use_amp)
