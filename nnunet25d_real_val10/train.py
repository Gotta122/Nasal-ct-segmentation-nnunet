from __future__ import annotations

import os
import time

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import torch
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import (
    CT25DSliceDataset,
    build_real_case_lists_from_metadata,
    collect_real_case_pairs,
    collect_synthetic_case_pairs,
    load_split_metadata,
    save_split_metadata,
    split_case_infos,
)
from losses import DiceCELoss
from metrics import logits_to_pred, mean_foreground_dice, iou_foreground
from model import NNUNet25D
from utils import (
    AverageMeter,
    append_csv_row,
    autocast_context,
    create_grad_scaler,
    init_weights,
    maybe_synchronize,
    save_checkpoint,
    save_visual_batch,
    seed_everything,
)


def prepare_splits():
    real_cases = collect_real_case_pairs(config.REAL_IMAGE_DIR, config.REAL_LABEL_DIR)
    if config.REAL_SPLIT_JSON.exists():
        metadata = load_split_metadata(config.REAL_SPLIT_JSON)
        train_real_cases, val_real_cases = build_real_case_lists_from_metadata(metadata, real_cases)
    else:
        train_real_cases, val_real_cases = split_case_infos(real_cases, config.VAL_RATIO, config.SEED)
        save_split_metadata(config.REAL_SPLIT_JSON, train_real_cases, val_real_cases)

    if not train_real_cases:
        raise RuntimeError("Training split is empty.")
    if not val_real_cases and config.STRICT_REQUIRE_VAL:
        raise RuntimeError("Validation split is empty. Provide more cases or set STRICT_REQUIRE_VAL=False.")

    train_cases = list(train_real_cases)
    synth_cases = []
    if config.USE_SYNTHETIC_FOR_TRAIN:
        synth_cases = collect_synthetic_case_pairs(config.SYNTH_IMAGE_DIRS, config.SYNTH_LABEL_DIRS)
        train_cases.extend(synth_cases)

    return train_cases, val_real_cases, train_real_cases, synth_cases


def build_loaders(train_cases, val_cases):
    cache_volumes = config.CACHE_VOLUMES
    if config.DISABLE_CACHE_WHEN_MULTIPROCESS and config.NUM_WORKERS > 0:
        cache_volumes = False
        print("[Info] Volume cache disabled because NUM_WORKERS > 0 to avoid duplicated worker memory.")

    train_dataset = CT25DSliceDataset(
        train_cases,
        train=True,
        use_only_nonempty_slices=config.USE_ONLY_NONEMPTY_SLICES,
        min_foreground_pixels=config.MIN_FOREGROUND_PIXELS,
        cache_volumes=cache_volumes,
        cache_size=config.CACHE_SIZE,
    )
    val_dataset = CT25DSliceDataset(
        val_cases if val_cases else train_cases,
        train=False,
        use_only_nonempty_slices=config.VAL_USE_ONLY_NONEMPTY_SLICES,
        min_foreground_pixels=config.MIN_FOREGROUND_PIXELS,
        cache_volumes=cache_volumes,
        cache_size=config.CACHE_SIZE,
    )

    print(
        f"[Info] train slices={len(train_dataset)} | val slices={len(val_dataset)} | "
        f"train_nonempty_only={config.USE_ONLY_NONEMPTY_SLICES} | val_nonempty_only={config.VAL_USE_ONLY_NONEMPTY_SLICES}"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=True,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        persistent_workers=config.NUM_WORKERS > 0,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        num_workers=config.NUM_WORKERS,
        pin_memory=config.PIN_MEMORY,
        persistent_workers=config.NUM_WORKERS > 0,
    )
    return train_loader, val_loader


def _maybe_clip_gradients(model) -> None:
    if config.GRAD_CLIP_NORM and config.GRAD_CLIP_NORM > 0:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.GRAD_CLIP_NORM)


def train_one_epoch(model, loader, optimizer, scaler, criterion, device, epoch, num_classes):
    model.train()

    loss_meter = AverageMeter()
    dice_meter = AverageMeter()
    iou_meter = AverageMeter()

    loop = tqdm(loader, desc=f"Epoch {epoch:03d} [train]", leave=False)
    for batch in loop:
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)

        with autocast_context(config.USE_AMP):
            logits = model(image)
            loss = criterion(logits, label)

        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        _maybe_clip_gradients(model)
        scaler.step(optimizer)
        scaler.update()

        bs = image.size(0)
        loss_meter.update(loss.item(), bs)
        dice_meter.update(mean_foreground_dice(logits.detach(), label, num_classes), bs)
        iou_meter.update(iou_foreground(logits.detach(), label, num_classes), bs)

        loop.set_postfix(loss=f"{loss_meter.avg:.4f}", dice=f"{dice_meter.avg:.4f}", iou=f"{iou_meter.avg:.4f}")

    return {
        "train_loss": loss_meter.avg,
        "train_dice": dice_meter.avg,
        "train_iou": iou_meter.avg,
    }


@torch.no_grad()
def evaluate(model, loader, criterion, device, epoch, num_classes):
    model.eval()

    loss_meter = AverageMeter()
    dice_meter = AverageMeter()
    iou_meter = AverageMeter()
    total_measured_slices = 0
    total_infer_time = 0.0
    first_batch = None

    loop = tqdm(loader, desc=f"Epoch {epoch:03d} [val]", leave=False)
    for batch_idx, batch in enumerate(loop):
        image = batch["image"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        center_image = batch["center_image"]

        maybe_synchronize()
        t0 = time.perf_counter()
        with autocast_context(config.USE_AMP):
            logits = model(image)
            loss = criterion(logits, label)
        maybe_synchronize()
        infer_time = time.perf_counter() - t0

        total_measured_slices += image.size(0)
        total_infer_time += infer_time

        bs = image.size(0)
        loss_meter.update(loss.item(), bs)
        dice_meter.update(mean_foreground_dice(logits, label, num_classes), bs)
        iou_meter.update(iou_foreground(logits, label, num_classes), bs)

        if first_batch is None:
            preds = logits_to_pred(logits).detach().cpu()
            first_batch = (center_image.cpu(), preds, label.detach().cpu())

        loop.set_postfix(loss=f"{loss_meter.avg:.4f}", dice=f"{dice_meter.avg:.4f}", iou=f"{iou_meter.avg:.4f}")

    mean_slice_time_ms = (total_infer_time / max(total_measured_slices, 1)) * 1000.0
    slices_per_sec = total_measured_slices / max(total_infer_time, 1e-8)

    if first_batch is not None:
        center_cpu, pred_cpu, label_cpu = first_batch
        sample_path = config.SAMPLE_DIR / f"epoch_{epoch:03d}.png"
        save_visual_batch(center_cpu, pred_cpu, label_cpu, sample_path)

    return {
        "val_loss": loss_meter.avg,
        "val_dice": dice_meter.avg,
        "val_iou": iou_meter.avg,
        "mean_slice_time_ms": mean_slice_time_ms,
        "slices_per_sec": slices_per_sec,
    }


def main():
    config.ensure_output_dirs()
    seed_everything(config.SEED, deterministic=config.DETERMINISTIC)
    device = torch.device(config.DEVICE)
    num_classes = len(config.CLASS_VALUE_WHITELIST)

    train_cases, val_cases, train_real_cases, synth_cases = prepare_splits()
    print(f"[Info] real_train_cases={len(train_real_cases)} | synth_train_cases={len(synth_cases)} | val_cases={len(val_cases)}")
    print("[Info] 本版本只做训练集/验证集对比，不加入预测集流程。")
    train_loader, val_loader = build_loaders(train_cases, val_cases)

    model = NNUNet25D(
        in_channels=config.NUM_INPUT_SLICES,
        num_classes=num_classes,
        base_channels=config.BASE_CHANNELS,
        dropout=config.DROPOUT,
    ).to(device)
    model.apply(init_weights)

    optimizer = optim.AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    scheduler = CosineAnnealingLR(optimizer, T_max=config.NUM_EPOCHS, eta_min=config.LEARNING_RATE * 0.1)
    criterion = DiceCELoss(dice_weight=config.DICE_WEIGHT, ce_weight=config.CE_WEIGHT)
    scaler = create_grad_scaler(config.USE_AMP)

    start_epoch = 1
    best_dice = -1.0

    should_resume = config.RESUME or (config.AUTO_RESUME and config.LAST_CHECKPOINT.exists())
    if should_resume and config.LAST_CHECKPOINT.exists():
        checkpoint = torch.load(str(config.LAST_CHECKPOINT), map_location=device)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        scheduler.load_state_dict(checkpoint["scheduler"])
        scaler.load_state_dict(checkpoint["scaler"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_dice = float(checkpoint.get("best_dice", -1.0))
        print(f"Resumed from epoch {start_epoch - 1}.")

    for epoch in range(start_epoch, config.NUM_EPOCHS + 1):
        train_metrics = train_one_epoch(model, train_loader, optimizer, scaler, criterion, device, epoch, num_classes)
        scheduler.step()

        eval_metrics = evaluate(model, val_loader, criterion, device, epoch, num_classes)

        row = {
            "epoch": epoch,
            **train_metrics,
            **eval_metrics,
            "lr": optimizer.param_groups[0]["lr"],
        }
        append_csv_row(config.TRAIN_METRICS_CSV, row)

        checkpoint_payload = {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "scaler": scaler.state_dict(),
            "best_dice": best_dice,
            "class_values": config.CLASS_VALUE_WHITELIST,
        }
        save_checkpoint(config.LAST_CHECKPOINT, checkpoint_payload)

        if row["val_dice"] > best_dice:
            best_dice = row["val_dice"]
            checkpoint_payload["best_dice"] = best_dice
            save_checkpoint(config.BEST_CHECKPOINT, checkpoint_payload)

        if epoch % config.SAVE_EVERY == 0:
            periodic_path = config.CHECKPOINT_DIR / f"epoch_{epoch:03d}.pth"
            save_checkpoint(periodic_path, checkpoint_payload)

        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={row['train_loss']:.4f} train_dice={row['train_dice']:.4f} "
            f"val_loss={row['val_loss']:.4f} val_dice={row['val_dice']:.4f} val_iou={row['val_iou']:.4f} "
            f"time_ms={row['mean_slice_time_ms']:.4f} ips={row['slices_per_sec']:.4f}"
        )

    print(f"Training finished. Best model saved to: {config.BEST_CHECKPOINT}")
    print("请直接用验证集指标 train_metrics.csv 做基线/增强对比。")


if __name__ == "__main__":
    main()
