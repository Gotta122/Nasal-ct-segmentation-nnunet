from __future__ import annotations

from pathlib import Path
import os
import time

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader
from tqdm import tqdm

import config
from dataset import (
    CTToCTSliceDataset,
    build_case_lists_from_metadata,
    collect_case_pairs,
    load_split_metadata,
    save_split_metadata,
    split_case_infos,
)
from discriminator import PatchDiscriminator
from generator import ResidualUNet
from metrics import FIDComputer, SSIMLoss, gradient_loss, mae_value, psnr_value, ssim_index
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
    case_infos = collect_case_pairs(config.IMAGE_DIR, config.LABEL_DIR)
    if config.METADATA_JSON.exists():
        metadata = load_split_metadata(config.METADATA_JSON)
        train_cases, val_cases = build_case_lists_from_metadata(metadata, case_infos)
    else:
        train_cases, val_cases = split_case_infos(case_infos, config.VAL_RATIO, config.SEED)
        save_split_metadata(config.METADATA_JSON, train_cases, val_cases)

    if not train_cases:
        raise RuntimeError("Training split is empty.")
    if not val_cases and config.STRICT_REQUIRE_VAL:
        raise RuntimeError(
            "Validation split is empty. Please provide at least 2 paired cases or set STRICT_REQUIRE_VAL=False."
        )

    return train_cases, val_cases


def build_loaders(train_cases, val_cases):
    cache_volumes = config.CACHE_VOLUMES
    if config.DISABLE_CACHE_WHEN_MULTIPROCESS and config.NUM_WORKERS > 0:
        cache_volumes = False
        print("[Info] Volume cache disabled because NUM_WORKERS > 0 to avoid duplicated worker memory.")

    train_dataset = CTToCTSliceDataset(
        train_cases,
        train=True,
        use_only_nonempty_slices=config.USE_ONLY_NONEMPTY_SLICES,
        min_foreground_pixels=config.MIN_FOREGROUND_PIXELS,
        cache_volumes=cache_volumes,
        cache_size=config.CACHE_SIZE,
    )
    val_dataset = CTToCTSliceDataset(
        val_cases if val_cases else train_cases,
        train=False,
        use_only_nonempty_slices=config.VAL_USE_ONLY_NONEMPTY_SLICES,
        min_foreground_pixels=config.MIN_FOREGROUND_PIXELS,
        cache_volumes=cache_volumes,
        cache_size=config.CACHE_SIZE,
    )

    print(
        f"[Info] train slices={len(train_dataset)} | val slices={len(val_dataset)} | "
        f"nonempty_train_only={config.USE_ONLY_NONEMPTY_SLICES} | roi_crop={config.ROI_CROP_ENABLED}"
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


def train_one_epoch(
    disc,
    gen,
    loader,
    opt_disc,
    opt_gen,
    scaler_disc,
    scaler_gen,
    bce,
    ssim_loss_fn,
    device,
    epoch,
):
    disc.train()
    gen.train()

    d_meter = AverageMeter()
    g_meter = AverageMeter()
    l1_meter = AverageMeter()
    ssim_meter = AverageMeter()
    grad_meter = AverageMeter()
    adv_meter = AverageMeter()
    residual_meter = AverageMeter()

    loop = tqdm(loader, desc=f"Epoch {epoch:03d} [train]", leave=False)
    for batch in loop:
        source = batch["source"].to(device, non_blocking=True)
        real = batch["target"].to(device, non_blocking=True)

        with autocast_context(config.USE_AMP):
            fake = gen(source)
            pred_real = disc(source, real)
            pred_fake = disc(source, fake.detach())

            real_targets = torch.full_like(pred_real, config.LABEL_SMOOTH_REAL)
            fake_targets = torch.full_like(pred_fake, config.LABEL_SMOOTH_FAKE)

            d_real_loss = bce(pred_real, real_targets)
            d_fake_loss = bce(pred_fake, fake_targets)
            d_loss = 0.5 * (d_real_loss + d_fake_loss)

        opt_disc.zero_grad(set_to_none=True)
        scaler_disc.scale(d_loss).backward()
        scaler_disc.unscale_(opt_disc)
        _maybe_clip_gradients(disc)
        scaler_disc.step(opt_disc)
        scaler_disc.update()

        with autocast_context(config.USE_AMP):
            pred_fake_for_g = disc(source, fake)
            adv_loss = bce(pred_fake_for_g, torch.full_like(pred_fake_for_g, config.LABEL_SMOOTH_REAL))
            l1 = nn.functional.l1_loss(fake, real)
            ssim_loss = ssim_loss_fn(fake, real)
            grad_loss = gradient_loss(fake, real)
            residual_loss = torch.mean(torch.abs(fake - source))

            g_loss = (
                config.GAN_WEIGHT * adv_loss
                + config.L1_WEIGHT * l1
                + config.SSIM_WEIGHT * ssim_loss
                + config.GRAD_WEIGHT * grad_loss
                + config.RESIDUAL_WEIGHT * residual_loss
            )

        opt_gen.zero_grad(set_to_none=True)
        scaler_gen.scale(g_loss).backward()
        scaler_gen.unscale_(opt_gen)
        _maybe_clip_gradients(gen)
        scaler_gen.step(opt_gen)
        scaler_gen.update()

        bs = source.size(0)
        d_meter.update(d_loss.item(), bs)
        g_meter.update(g_loss.item(), bs)
        l1_meter.update(l1.item(), bs)
        ssim_meter.update(ssim_index(fake.detach(), real).item(), bs)
        grad_meter.update(grad_loss.item(), bs)
        adv_meter.update(adv_loss.item(), bs)
        residual_meter.update(residual_loss.item(), bs)

        loop.set_postfix(
            d_loss=f"{d_meter.avg:.4f}",
            g_loss=f"{g_meter.avg:.4f}",
            adv=f"{adv_meter.avg:.4f}",
            ssim=f"{ssim_meter.avg:.4f}",
            l1=f"{l1_meter.avg:.4f}",
        )

    return {
        "train_d_loss": d_meter.avg,
        "train_g_loss": g_meter.avg,
        "train_adv": adv_meter.avg,
        "train_l1": l1_meter.avg,
        "train_ssim": ssim_meter.avg,
        "train_grad": grad_meter.avg,
        "train_residual": residual_meter.avg,
    }


@torch.no_grad()
def evaluate_generator(gen, loader, device, epoch, fid_enabled=True):
    gen.eval()

    ssim_meter = AverageMeter()
    psnr_meter = AverageMeter()
    mae_meter = AverageMeter()
    residual_meter = AverageMeter()

    fid_computer = FIDComputer(device=device, max_samples=config.FID_MAX_SLICES) if fid_enabled else None
    if fid_computer is not None and not fid_computer.available:
        print(fid_computer.error_message)
        fid_computer = None

    total_measured_slices = 0
    total_infer_time = 0.0
    first_batch = None

    loop = tqdm(loader, desc=f"Epoch {epoch:03d} [val]", leave=False)
    for batch_idx, batch in enumerate(loop):
        source = batch["source"].to(device, non_blocking=True)
        real = batch["target"].to(device, non_blocking=True)

        maybe_synchronize()
        t0 = time.perf_counter()
        with autocast_context(config.USE_AMP):
            fake = gen(source)
        maybe_synchronize()
        infer_time = time.perf_counter() - t0

        if batch_idx >= config.SPEED_WARMUP_BATCHES or len(loader) <= config.SPEED_WARMUP_BATCHES:
            total_measured_slices += source.size(0)
            total_infer_time += infer_time

        batch_ssim = ssim_index(fake, real).item()
        batch_psnr = psnr_value(fake, real).item()
        batch_mae = mae_value(fake, real).item()
        batch_residual = torch.mean(torch.abs(fake - source)).item()

        bs = source.size(0)
        ssim_meter.update(batch_ssim, bs)
        psnr_meter.update(batch_psnr, bs)
        mae_meter.update(batch_mae, bs)
        residual_meter.update(batch_residual, bs)

        if fid_computer is not None:
            fid_computer.update(real, fake)

        if first_batch is None:
            first_batch = (source.detach().cpu(), fake.detach().cpu(), real.detach().cpu())

        loop.set_postfix(ssim=f"{ssim_meter.avg:.4f}", psnr=f"{psnr_meter.avg:.2f}", mae=f"{mae_meter.avg:.4f}")

    fid_value = fid_computer.compute() if fid_computer is not None else None
    mean_slice_time_ms = (total_infer_time / max(total_measured_slices, 1)) * 1000.0
    slices_per_sec = total_measured_slices / max(total_infer_time, 1e-8)

    if first_batch is not None:
        source_cpu, fake_cpu, real_cpu = first_batch
        sample_path = config.SAMPLE_DIR / f"epoch_{epoch:03d}.png"
        save_visual_batch(source_cpu, fake_cpu, real_cpu, sample_path)

    return {
        "val_ssim": ssim_meter.avg,
        "val_psnr": psnr_meter.avg,
        "val_mae": mae_meter.avg,
        "val_residual": residual_meter.avg,
        "val_fid": fid_value,
        "mean_slice_time_ms": mean_slice_time_ms,
        "slices_per_sec": slices_per_sec,
    }


def main():
    config.ensure_output_dirs()
    seed_everything(config.SEED, deterministic=config.DETERMINISTIC)
    device = torch.device(config.DEVICE)

    train_cases, val_cases = prepare_splits()
    train_loader, val_loader = build_loaders(train_cases, val_cases)

    gen = ResidualUNet(
        in_channels=1,
        base_channels=config.GEN_BASE_CHANNELS,
        dropout=config.GEN_DROPOUT,
    ).to(device)
    disc = PatchDiscriminator(
        cond_channels=1,
        image_channels=1,
        base_channels=config.DISC_BASE_CHANNELS,
    ).to(device)

    gen.apply(init_weights)
    disc.apply(init_weights)

    opt_gen = optim.Adam(
        gen.parameters(),
        lr=config.LEARNING_RATE,
        betas=(config.BETA1, config.BETA2),
        weight_decay=config.WEIGHT_DECAY,
    )
    opt_disc = optim.Adam(
        disc.parameters(),
        lr=config.DISC_LEARNING_RATE,
        betas=(config.BETA1, config.BETA2),
        weight_decay=config.WEIGHT_DECAY,
    )

    scheduler_gen = CosineAnnealingLR(opt_gen, T_max=config.NUM_EPOCHS, eta_min=config.LEARNING_RATE * 0.1)
    scheduler_disc = CosineAnnealingLR(opt_disc, T_max=config.NUM_EPOCHS, eta_min=config.DISC_LEARNING_RATE * 0.1)

    bce = nn.BCEWithLogitsLoss()
    ssim_loss_fn = SSIMLoss(data_range=2.0, window_size=11)

    scaler_gen = create_grad_scaler(config.USE_AMP)
    scaler_disc = create_grad_scaler(config.USE_AMP)

    start_epoch = 1
    best_ssim = -1.0

    should_resume = config.RESUME or (config.AUTO_RESUME and config.LAST_CHECKPOINT.exists())
    if should_resume and config.LAST_CHECKPOINT.exists():
        checkpoint = torch.load(str(config.LAST_CHECKPOINT), map_location=device)
        gen.load_state_dict(checkpoint["gen"])
        disc.load_state_dict(checkpoint["disc"])
        opt_gen.load_state_dict(checkpoint["opt_gen"])
        opt_disc.load_state_dict(checkpoint["opt_disc"])
        scheduler_gen.load_state_dict(checkpoint["scheduler_gen"])
        scheduler_disc.load_state_dict(checkpoint["scheduler_disc"])
        scaler_gen.load_state_dict(checkpoint["scaler_gen"])
        scaler_disc.load_state_dict(checkpoint["scaler_disc"])
        start_epoch = int(checkpoint["epoch"]) + 1
        best_ssim = float(checkpoint.get("best_ssim", -1.0))
        print(f"Resumed from epoch {start_epoch - 1}.")

    for epoch in range(start_epoch, config.NUM_EPOCHS + 1):
        train_metrics = train_one_epoch(
            disc=disc,
            gen=gen,
            loader=train_loader,
            opt_disc=opt_disc,
            opt_gen=opt_gen,
            scaler_disc=scaler_disc,
            scaler_gen=scaler_gen,
            bce=bce,
            ssim_loss_fn=ssim_loss_fn,
            device=device,
            epoch=epoch,
        )

        scheduler_gen.step()
        scheduler_disc.step()

        eval_metrics = {
            "val_ssim": None,
            "val_psnr": None,
            "val_mae": None,
            "val_residual": None,
            "val_fid": None,
            "mean_slice_time_ms": None,
            "slices_per_sec": None,
        }
        if epoch % config.EVAL_EVERY == 0:
            eval_metrics = evaluate_generator(
                gen,
                val_loader,
                device=device,
                epoch=epoch,
                fid_enabled=(epoch % config.FID_EVERY == 0),
            )

        row = {
            "epoch": epoch,
            **train_metrics,
            **eval_metrics,
            "lr_gen": opt_gen.param_groups[0]["lr"],
            "lr_disc": opt_disc.param_groups[0]["lr"],
        }
        append_csv_row(config.TRAIN_METRICS_CSV, row)

        checkpoint_payload = {
            "epoch": epoch,
            "gen": gen.state_dict(),
            "disc": disc.state_dict(),
            "opt_gen": opt_gen.state_dict(),
            "opt_disc": opt_disc.state_dict(),
            "scheduler_gen": scheduler_gen.state_dict(),
            "scheduler_disc": scheduler_disc.state_dict(),
            "scaler_gen": scaler_gen.state_dict(),
            "scaler_disc": scaler_disc.state_dict(),
            "best_ssim": best_ssim,
        }
        save_checkpoint(config.LAST_CHECKPOINT, checkpoint_payload)

        if row["val_ssim"] is not None and row["val_ssim"] > best_ssim:
            best_ssim = row["val_ssim"]
            checkpoint_payload["best_ssim"] = best_ssim
            save_checkpoint(config.BEST_CHECKPOINT, checkpoint_payload)

        if epoch % config.SAVE_EVERY == 0:
            periodic_path = config.CHECKPOINT_DIR / f"epoch_{epoch:03d}.pth"
            save_checkpoint(periodic_path, checkpoint_payload)

        fid_text = "NA" if row["val_fid"] is None else f"{row['val_fid']:.4f}"
        print(
            f"[Epoch {epoch:03d}] "
            f"train_g={row['train_g_loss']:.4f} "
            f"train_d={row['train_d_loss']:.4f} "
            f"train_res={row['train_residual']:.4f} "
            f"val_ssim={row['val_ssim'] if row['val_ssim'] is not None else 'NA'} "
            f"val_psnr={row['val_psnr'] if row['val_psnr'] is not None else 'NA'} "
            f"val_mae={row['val_mae'] if row['val_mae'] is not None else 'NA'} "
            f"fid={fid_text} "
            f"time_ms={row['mean_slice_time_ms'] if row['mean_slice_time_ms'] is not None else 'NA'} "
            f"ips={row['slices_per_sec'] if row['slices_per_sec'] is not None else 'NA'}"
        )

    print(f"Training finished. Best generator saved to: {config.BEST_CHECKPOINT}")
    print(f"Synthetic export should use: {config.EXPORT_CHECKPOINT}")


if __name__ == "__main__":
    main()
