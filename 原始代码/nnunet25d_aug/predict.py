from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import nrrd
import numpy as np
import torch
from tqdm import tqdm

import config
from dataset import (
    CaseInfo,
    collect_real_case_pairs,
    load_volume_pair,
    normalize_ct_np,
    remap_label_values,
)
from metrics import logits_to_pred, mean_foreground_dice, iou_foreground
from model import NNUNet25D
from utils import AverageMeter, append_csv_row


def parse_args():
    parser = argparse.ArgumentParser(description="Predict segmentation volumes with the 2.5D nnUNet-style model.")
    parser.add_argument("--checkpoint", type=str, default=str(config.BEST_CHECKPOINT), help="Path to trained checkpoint.")
    parser.add_argument("--image-dir", type=str, default=str(config.REAL_IMAGE_DIR), help="Directory with *_img.nrrd files.")
    parser.add_argument("--label-dir", type=str, default=str(config.REAL_LABEL_DIR), help="Optional directory with *_seg.nrrd files for evaluation.")
    parser.add_argument("--output-dir", type=str, default=str(config.PRED_DIR), help="Directory to save predicted NRRD files.")
    return parser.parse_args()


def predict_volume(model: torch.nn.Module, image_volume: np.ndarray, device: torch.device) -> np.ndarray:
    model.eval()
    depth, h, w = image_volume.shape
    pred_volume = np.zeros((depth, h, w), dtype=np.int16)

    for i in range(depth):
        prev_idx = max(0, i - 1)
        next_idx = min(depth - 1, i + 1)
        stack = np.stack(
            [image_volume[prev_idx], image_volume[i], image_volume[next_idx]],
            axis=-1,
        ).astype(np.float32)
        stack = cv2.resize(stack, (config.INPUT_SIZE, config.INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        stack = np.stack([normalize_ct_np(stack[..., c]) for c in range(3)], axis=0)

        x = torch.from_numpy(stack).unsqueeze(0).float().to(device)
        with torch.no_grad():
            logits = model(x)
        pred = logits_to_pred(logits).squeeze(0).detach().cpu().numpy().astype(np.uint8)
        pred = cv2.resize(pred, (w, h), interpolation=cv2.INTER_NEAREST)

        restored = np.zeros_like(pred, dtype=np.int16)
        for mapped_idx, original_val in enumerate(config.CLASS_VALUE_WHITELIST):
            restored[pred == mapped_idx] = int(original_val)
        pred_volume[i] = restored

    return pred_volume


def main():
    args = parse_args()
    device = torch.device(config.DEVICE)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = torch.load(args.checkpoint, map_location=device)
    model = NNUNet25D(
        in_channels=config.NUM_INPUT_SLICES,
        num_classes=len(config.CLASS_VALUE_WHITELIST),
        base_channels=config.BASE_CHANNELS,
        dropout=config.DROPOUT,
    ).to(device)
    model.load_state_dict(checkpoint["model"])
    model.eval()

    cases = collect_real_case_pairs(Path(args.image_dir), Path(args.label_dir))
    dice_meter = AverageMeter()
    iou_meter = AverageMeter()

    for case in tqdm(cases, desc="Predict"):
        image_volume, image_header, label_volume, label_header = load_volume_pair(case)
        pred_volume = predict_volume(model, image_volume, device)
        nrrd.write(str(output_dir / f"{case.case_id}_pred.nrrd"), pred_volume.astype(np.int16), header=label_header)

        label_mapped = remap_label_values(label_volume)
        pred_mapped = remap_label_values(pred_volume)
        logits_fake = torch.from_numpy(pred_mapped).unsqueeze(0)
        targets = torch.from_numpy(label_mapped).unsqueeze(0)
        # Convert pseudo logits for metric reuse
        num_classes = len(config.CLASS_VALUE_WHITELIST)
        logits_onehot = torch.nn.functional.one_hot(logits_fake.long(), num_classes=num_classes).permute(0, 4, 1, 2, 3)
        logits_2d = logits_onehot.squeeze(0).permute(1, 0, 2, 3).float()
        targets_2d = targets.squeeze(0).long()

        # evaluate slice-wise on 2D tensors
        case_dices = []
        case_ious = []
        for i in range(targets_2d.shape[0]):
            case_dices.append(mean_foreground_dice(logits_2d[i:i+1], targets_2d[i:i+1], num_classes))
            case_ious.append(iou_foreground(logits_2d[i:i+1], targets_2d[i:i+1], num_classes))
        case_dice = float(np.mean(case_dices))
        case_iou = float(np.mean(case_ious))

        append_csv_row(
            config.PRED_METRICS_CSV,
            {"case_id": case.case_id, "dice": case_dice, "iou": case_iou, "pred_path": str(output_dir / f"{case.case_id}_pred.nrrd")},
        )
        dice_meter.update(case_dice, 1)
        iou_meter.update(case_iou, 1)

    print({"avg_dice": dice_meter.avg, "avg_iou": iou_meter.avg, "output_dir": str(output_dir)})


if __name__ == "__main__":
    main()
