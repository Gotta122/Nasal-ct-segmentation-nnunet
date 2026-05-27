from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F


def logits_to_pred(logits: torch.Tensor) -> torch.Tensor:
    return torch.argmax(logits, dim=1)


def dice_per_class(logits: torch.Tensor, targets: torch.Tensor, num_classes: int) -> List[float]:
    preds = logits_to_pred(logits)
    scores: List[float] = []
    for cls in range(num_classes):
        pred_mask = (preds == cls)
        true_mask = (targets == cls)
        inter = torch.sum(pred_mask & true_mask).item()
        denom = torch.sum(pred_mask).item() + torch.sum(true_mask).item()
        if denom == 0:
            scores.append(1.0)
        else:
            scores.append((2.0 * inter) / max(denom, 1))
    return scores


def mean_foreground_dice(logits: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    scores = dice_per_class(logits, targets, num_classes)
    if num_classes <= 1:
        return scores[0]
    return float(np.mean(scores[1:]))


def iou_foreground(logits: torch.Tensor, targets: torch.Tensor, num_classes: int) -> float:
    preds = logits_to_pred(logits)
    ious = []
    for cls in range(1, num_classes):
        pred_mask = (preds == cls)
        true_mask = (targets == cls)
        inter = torch.sum(pred_mask & true_mask).item()
        union = torch.sum(pred_mask | true_mask).item()
        if union == 0:
            ious.append(1.0)
        else:
            ious.append(inter / max(union, 1))
    return float(np.mean(ious)) if ious else 1.0
