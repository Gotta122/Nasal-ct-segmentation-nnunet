from __future__ import annotations

from pathlib import Path
import pandas as pd

real_csv = Path("outputs_nnunet25d_real/metrics/train_metrics.csv")
aug_csv = Path("outputs_nnunet25d_aug/metrics/train_metrics.csv")

for p in [real_csv, aug_csv]:
    if not p.exists():
        raise FileNotFoundError(f"未找到文件: {p}")

real_df = pd.read_csv(real_csv)
aug_df = pd.read_csv(aug_csv)

real_best = real_df.loc[real_df["val_dice"].idxmax()].to_dict()
aug_best = aug_df.loc[aug_df["val_dice"].idxmax()].to_dict()

print("=== Baseline 最优验证结果 ===")
print(real_best)
print("\n=== 增强版最优验证结果 ===")
print(aug_best)
print("\n=== 增强 - 基线 ===")
print({
    "delta_val_dice": float(aug_best["val_dice"] - real_best["val_dice"]),
    "delta_val_iou": float(aug_best["val_iou"] - real_best["val_iou"]),
    "delta_val_loss": float(aug_best["val_loss"] - real_best["val_loss"]),
})
