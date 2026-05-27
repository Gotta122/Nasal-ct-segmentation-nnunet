from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import cv2
import nrrd
import numpy as np
import torch
from tqdm import tqdm

import config
from dataset import (
    apply_source_style_augment,
    build_case_lists_from_metadata,
    collect_case_pairs,
    crop_pair_to_label_roi,
    denormalize_ct_np,
    has_enough_foreground,
    load_split_metadata,
    load_volume_pair,
    normalize_ct_np,
    resize_patch_to_box,
)
from generator import ResidualUNet
from metrics import FIDComputer, mae_value, psnr_value, ssim_index
from utils import AverageMeter, append_csv_row, autocast_context, maybe_synchronize, save_json, set_dropout_train


def generate_case(
    gen: torch.nn.Module,
    image_volume: np.ndarray,
    label_volume: np.ndarray,
    device: torch.device,
    keep_dropout: bool = True,
):
    gen.eval()
    if keep_dropout:
        set_dropout_train(gen)

    fake_volume = image_volume.astype(np.float32).copy()
    ssim_meter = AverageMeter()
    psnr_meter = AverageMeter()
    mae_meter = AverageMeter()
    residual_meter = AverageMeter()

    total_measured_slices = 0
    total_infer_time = 0.0

    fid_computer = FIDComputer(device=device, max_samples=config.FID_MAX_SLICES)
    if not fid_computer.available:
        print(fid_computer.error_message)
        fid_computer = None

    num_slices = int(label_volume.shape[0])
    rng = np.random.default_rng()
    for slice_idx in range(num_slices):
        label_slice_full = label_volume[slice_idx]
        image_slice_full = image_volume[slice_idx]

        if not has_enough_foreground(label_slice_full, config.MIN_FOREGROUND_PIXELS):
            fake_volume[slice_idx] = np.clip(image_slice_full, config.CT_CLIP_MIN, config.CT_CLIP_MAX)
            continue

        if config.ROI_CROP_ENABLED:
            real_crop, label_crop, crop_box = crop_pair_to_label_roi(
                image_slice_full,
                label_slice_full,
                margin=config.ROI_MARGIN,
                min_size=config.ROI_MIN_SIZE,
            )
        else:
            real_crop = image_slice_full
            label_crop = label_slice_full
            from dataset import CropBox
            h, w = image_slice_full.shape
            crop_box = CropBox(0, h, 0, w)

        real_resized = cv2.resize(real_crop.astype(np.float32), (config.INPUT_SIZE, config.INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
        source_resized = real_resized.copy()
        if config.ENABLE_SOURCE_STYLE_AUG_EXPORT:
            source_resized = apply_source_style_augment(source_resized, rng=rng)

        source_norm_np = normalize_ct_np(source_resized)
        real_norm_np = normalize_ct_np(real_resized)

        source_tensor = torch.from_numpy(source_norm_np).unsqueeze(0).unsqueeze(0).float().to(device)
        real_tensor = torch.from_numpy(real_norm_np).unsqueeze(0).unsqueeze(0).float().to(device)

        maybe_synchronize()
        t0 = time.perf_counter()
        with autocast_context(config.USE_AMP):
            fake = gen(source_tensor)
        maybe_synchronize()
        dt = time.perf_counter() - t0

        total_measured_slices += 1
        total_infer_time += dt

        fake_np_norm = fake.squeeze(0).squeeze(0).detach().cpu().numpy()
        fake_np_hu = np.clip(denormalize_ct_np(fake_np_norm), config.CT_CLIP_MIN, config.CT_CLIP_MAX)
        fake_patch = resize_patch_to_box(fake_np_hu, crop_box)
        fake_volume[slice_idx, crop_box.y1:crop_box.y2, crop_box.x1:crop_box.x2] = fake_patch

        ssim_meter.update(ssim_index(fake, real_tensor).item(), 1)
        psnr_meter.update(psnr_value(fake, real_tensor).item(), 1)
        mae_meter.update(mae_value(fake, real_tensor).item(), 1)
        residual_meter.update(torch.mean(torch.abs(fake - source_tensor)).item(), 1)

        if fid_computer is not None:
            fid_computer.update(real_tensor, fake)

    fid_value = fid_computer.compute() if fid_computer is not None else None
    mean_slice_time_ms = (total_infer_time / max(total_measured_slices, 1)) * 1000.0
    slices_per_sec = total_measured_slices / max(total_infer_time, 1e-8)

    return {
        "fake_volume": fake_volume,
        "ssim": ssim_meter.avg,
        "psnr": psnr_meter.avg,
        "mae": mae_meter.avg,
        "residual": residual_meter.avg,
        "fid": fid_value,
        "mean_slice_time_ms": mean_slice_time_ms,
        "slices_per_sec": slices_per_sec,
        "generated_slice_count": total_measured_slices,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Generate synthetic CT volumes from existing CT volumes.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(config.EXPORT_CHECKPOINT),
        help="Path to the trained generator checkpoint. Default is epoch_003.pth.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default=config.EXPORT_SPLIT,
        choices=["train", "val", "all"],
        help="Which split to export.",
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=config.NUM_SYNTHETIC_SAMPLES_PER_CASE,
        help="How many synthetic CT volumes to generate per case.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(config.SYNTHETIC_DIR),
        help="Output root directory for synthetic data.",
    )
    parser.add_argument(
        "--disable-dropout",
        action="store_true",
        help="Disable dropout at inference. This removes stochastic diversity.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device(config.DEVICE)
    checkpoint_path = Path(args.checkpoint)
    output_root = Path(args.output_dir)

    if not checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}. "
            "请先确保 CTtoCT 训练阶段已经保存出 epoch_003.pth。"
        )
    if not config.METADATA_JSON.exists():
        raise FileNotFoundError(
            f"Split metadata not found: {config.METADATA_JSON}. Train the model first."
        )

    metadata = load_split_metadata(config.METADATA_JSON)
    case_infos = collect_case_pairs(config.IMAGE_DIR, config.LABEL_DIR)
    train_cases, val_cases = build_case_lists_from_metadata(metadata, case_infos)

    if args.split == "train":
        selected_cases = train_cases
    elif args.split == "val":
        selected_cases = val_cases
    else:
        selected_cases = sorted(case_infos, key=lambda x: x.case_id)

    if not selected_cases:
        raise RuntimeError(f"No cases selected for split={args.split}.")

    checkpoint = torch.load(str(checkpoint_path), map_location=device)
    gen = ResidualUNet(
        in_channels=1,
        base_channels=config.GEN_BASE_CHANNELS,
        dropout=config.GEN_DROPOUT,
    ).to(device)
    gen.load_state_dict(checkpoint["gen"])
    gen.eval()

    image_out_dir = output_root / args.split / "images"
    label_out_dir = output_root / args.split / "labels"
    image_out_dir.mkdir(parents=True, exist_ok=True)
    label_out_dir.mkdir(parents=True, exist_ok=True)

    summary_ssim = AverageMeter()
    summary_psnr = AverageMeter()
    summary_mae = AverageMeter()
    summary_residual = AverageMeter()
    summary_fid = AverageMeter()
    summary_time_ms = AverageMeter()
    summary_ips = AverageMeter()

    for case in tqdm(selected_cases, desc=f"Export {args.split}"):
        image_volume, image_header, label_volume, label_header = load_volume_pair(case)

        for sample_idx in range(1, args.num_samples + 1):
            case_start = time.perf_counter()
            result = generate_case(
                gen=gen,
                image_volume=image_volume,
                label_volume=label_volume,
                device=device,
                keep_dropout=(not args.disable_dropout and config.ENABLE_DROPOUT_AT_INFERENCE),
            )
            volume_time_s = time.perf_counter() - case_start

            synthetic_case_id = f"{case.case_id}_syn{sample_idx:02d}"
            fake_volume = np.clip(result["fake_volume"], config.CT_CLIP_MIN, config.CT_CLIP_MAX)
            fake_volume_to_save = fake_volume.astype(np.float32 if config.SAVE_SYNTHETIC_AS_FLOAT32 else np.int16)

            nrrd.write(str(image_out_dir / f"{synthetic_case_id}_img.nrrd"), fake_volume_to_save, header=image_header)
            nrrd.write(str(label_out_dir / f"{synthetic_case_id}_seg.nrrd"), label_volume.astype(np.int16), header=label_header)

            row = {
                "source_case_id": case.case_id,
                "synthetic_case_id": synthetic_case_id,
                "sample_idx": sample_idx,
                "num_slices": int(label_volume.shape[0]),
                "generated_slice_count": result["generated_slice_count"],
                "ssim": result["ssim"],
                "psnr": result["psnr"],
                "mae": result["mae"],
                "residual": result["residual"],
                "fid": result["fid"],
                "mean_slice_time_ms": result["mean_slice_time_ms"],
                "slices_per_sec": result["slices_per_sec"],
                "volume_time_s": volume_time_s,
            }
            append_csv_row(config.EXPORT_CASE_METRICS_CSV, row)

            if result["generated_slice_count"] > 0:
                summary_ssim.update(result["ssim"], 1)
                summary_psnr.update(result["psnr"], 1)
                summary_mae.update(result["mae"], 1)
                summary_residual.update(result["residual"], 1)
                if result["fid"] is not None:
                    summary_fid.update(result["fid"], 1)
                summary_time_ms.update(result["mean_slice_time_ms"], 1)
                summary_ips.update(result["slices_per_sec"], 1)

    summary = {
        "split": args.split,
        "num_source_cases": len(selected_cases),
        "num_synthetic_samples_per_case": args.num_samples,
        "avg_ssim": summary_ssim.avg,
        "avg_psnr": summary_psnr.avg,
        "avg_mae": summary_mae.avg,
        "avg_residual": summary_residual.avg,
        "avg_fid": summary_fid.avg if summary_fid.count > 0 else None,
        "avg_mean_slice_time_ms": summary_time_ms.avg,
        "avg_slices_per_sec": summary_ips.avg,
        "output_root": str(output_root / args.split),
        "checkpoint_used": str(checkpoint_path),
    }
    save_json(config.EXPORT_SUMMARY_JSON, summary)

    print("Synthetic export finished.")
    print(summary)


if __name__ == "__main__":
    main()
