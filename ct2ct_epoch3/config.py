from pathlib import Path
import torch

# -----------------------------
# Paths
# -----------------------------
PROJECT_ROOT = Path("NasalSeg")
IMAGE_DIR = PROJECT_ROOT / "images"
LABEL_DIR = PROJECT_ROOT / "labels"

OUTPUT_ROOT = Path("outputs_ct2ct")
CHECKPOINT_DIR = OUTPUT_ROOT / "checkpoints"
SAMPLE_DIR = OUTPUT_ROOT / "samples"
METRIC_DIR = OUTPUT_ROOT / "metrics"
SYNTHETIC_DIR = OUTPUT_ROOT / "synthetic_export"

METADATA_JSON = OUTPUT_ROOT / "split_metadata.json"
TRAIN_METRICS_CSV = METRIC_DIR / "train_metrics.csv"
EXPORT_CASE_METRICS_CSV = METRIC_DIR / "export_case_metrics.csv"
EXPORT_SUMMARY_JSON = METRIC_DIR / "export_summary.json"

# 固定使用 epoch 3 的生成器来导出 synthetic 数据
EXPORT_CHECKPOINT = CHECKPOINT_DIR / "epoch_003.pth"

# -----------------------------
# Runtime
# -----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
NUM_WORKERS = 0
PIN_MEMORY = True
USE_AMP = True
DETERMINISTIC = True
AUTO_RESUME = False
RESUME = False
DISABLE_CACHE_WHEN_MULTIPROCESS = True

# -----------------------------
# Dataset / preprocessing
# -----------------------------
VAL_RATIO = 0.2
INPUT_SIZE = 256
CACHE_VOLUMES = True
CACHE_SIZE = 6
STRICT_REQUIRE_VAL = True

USE_ONLY_NONEMPTY_SLICES = True
VAL_USE_ONLY_NONEMPTY_SLICES = True
MIN_FOREGROUND_PIXELS = 30

ROI_CROP_ENABLED = True
ROI_APPLY_ON_VAL = True
ROI_MARGIN = 24
ROI_MIN_SIZE = 96
ROI_PASTE_BACK_TO_FULL_SLICE = True
KEEP_ORIGINAL_IMAGE_FOR_EMPTY_SLICES = True

CT_CLIP_MIN = -1000.0
CT_CLIP_MAX = 1500.0

# -----------------------------
# Source appearance augmentation
# -----------------------------
ENABLE_SOURCE_STYLE_AUG_TRAIN = True
ENABLE_SOURCE_STYLE_AUG_EXPORT = True

SOURCE_IDENTITY_PROB = 0.03
SOURCE_GAUSSIAN_NOISE_STD_HU = 35.0
SOURCE_BLUR_PROB = 0.35
SOURCE_BRIGHTNESS_SHIFT_HU = 140.0
SOURCE_CONTRAST_SCALE = 0.22
SOURCE_GAMMA_RANGE = (0.8, 1.2)

# -----------------------------
# Model
# -----------------------------
GEN_BASE_CHANNELS = 32
DISC_BASE_CHANNELS = 64
GEN_DROPOUT = 0.2
MAX_RESIDUAL_NORM = 0.14

# -----------------------------
# Training
# -----------------------------
BATCH_SIZE = 8
NUM_EPOCHS = 4
LEARNING_RATE = 5e-5
DISC_LEARNING_RATE = 2e-5
BETA1 = 0.5
BETA2 = 0.999
WEIGHT_DECAY = 0.0
GRAD_CLIP_NORM = 1.0

LABEL_SMOOTH_REAL = 0.9
LABEL_SMOOTH_FAKE = 0.0

GAN_WEIGHT = 0.20
L1_WEIGHT = 25.0
SSIM_WEIGHT = 8.0
GRAD_WEIGHT = 3.0
RESIDUAL_WEIGHT = 0.5

# 为了确保能拿到 epoch_003.pth，这里每个 epoch 都保存一次
SAVE_EVERY = 1
EVAL_EVERY = 1
FID_EVERY = 10

BEST_CHECKPOINT = CHECKPOINT_DIR / "best_generator.pth"
LAST_CHECKPOINT = CHECKPOINT_DIR / "last_checkpoint.pth"

# -----------------------------
# Evaluation / efficiency
# -----------------------------
SPEED_WARMUP_BATCHES = 1
FID_MAX_SLICES = 256

# -----------------------------
# Synthetic export
# -----------------------------
EXPORT_SPLIT = "train"
NUM_SYNTHETIC_SAMPLES_PER_CASE = 2
ENABLE_DROPOUT_AT_INFERENCE = True
SAVE_SYNTHETIC_AS_FLOAT32 = True


def _validate_config() -> None:
    if BATCH_SIZE <= 0:
        raise ValueError(f"BATCH_SIZE must be > 0, got {BATCH_SIZE}.")
    if NUM_EPOCHS <= 0:
        raise ValueError(f"NUM_EPOCHS must be > 0, got {NUM_EPOCHS}.")
    if not (0.0 < VAL_RATIO < 1.0):
        raise ValueError(f"VAL_RATIO must be in (0, 1), got {VAL_RATIO}.")
    if INPUT_SIZE < 32:
        raise ValueError(f"INPUT_SIZE is too small: {INPUT_SIZE}.")
    if CT_CLIP_MAX <= CT_CLIP_MIN:
        raise ValueError(
            f"CT_CLIP_MAX must be greater than CT_CLIP_MIN, got {CT_CLIP_MAX} <= {CT_CLIP_MIN}."
        )
    if NUM_WORKERS < 0:
        raise ValueError(f"NUM_WORKERS must be >= 0, got {NUM_WORKERS}.")
    if GRAD_CLIP_NORM < 0:
        raise ValueError(f"GRAD_CLIP_NORM must be >= 0, got {GRAD_CLIP_NORM}.")
    if MIN_FOREGROUND_PIXELS < 0:
        raise ValueError(f"MIN_FOREGROUND_PIXELS must be >= 0, got {MIN_FOREGROUND_PIXELS}.")
    if ROI_MARGIN < 0:
        raise ValueError(f"ROI_MARGIN must be >= 0, got {ROI_MARGIN}.")
    if ROI_MIN_SIZE <= 0:
        raise ValueError(f"ROI_MIN_SIZE must be > 0, got {ROI_MIN_SIZE}.")
    if LEARNING_RATE <= 0:
        raise ValueError(f"LEARNING_RATE must be > 0, got {LEARNING_RATE}.")
    if DISC_LEARNING_RATE <= 0:
        raise ValueError(f"DISC_LEARNING_RATE must be > 0, got {DISC_LEARNING_RATE}.")
    if not (0.0 <= MAX_RESIDUAL_NORM <= 1.0):
        raise ValueError(f"MAX_RESIDUAL_NORM must be in [0,1], got {MAX_RESIDUAL_NORM}.")
    gamma_min, gamma_max = SOURCE_GAMMA_RANGE
    if gamma_min <= 0 or gamma_max <= 0 or gamma_min > gamma_max:
        raise ValueError(f"Invalid SOURCE_GAMMA_RANGE={SOURCE_GAMMA_RANGE}.")


def ensure_output_dirs() -> None:
    _validate_config()
    for path in [OUTPUT_ROOT, CHECKPOINT_DIR, SAMPLE_DIR, METRIC_DIR, SYNTHETIC_DIR]:
        path.mkdir(parents=True, exist_ok=True)
