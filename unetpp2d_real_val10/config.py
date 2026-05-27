from pathlib import Path
import torch

# -----------------------------
# Paths
# -----------------------------
REAL_IMAGE_DIR = Path("/root/CTtoCT/NasalSeg/images")
REAL_LABEL_DIR = Path("/root/CTtoCT/NasalSeg/labels")

OUTPUT_ROOT = Path("outputs_unetpp2d_real")
CHECKPOINT_DIR = OUTPUT_ROOT / "checkpoints"
SAMPLE_DIR = OUTPUT_ROOT / "samples"
METRIC_DIR = OUTPUT_ROOT / "metrics"

# 与你现有 2.5D baseline / augmented 共用同一个真实数据划分
REAL_SPLIT_JSON = Path("/root/CTtoCT/shared_splits/nnunet25d_real_split.json")
TRAIN_METRICS_CSV = METRIC_DIR / "train_metrics.csv"

# -----------------------------
# Runtime
# -----------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
NUM_WORKERS = 0
PIN_MEMORY = True
USE_AMP = True
DETERMINISTIC = False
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

USE_ONLY_NONEMPTY_SLICES = False
VAL_USE_ONLY_NONEMPTY_SLICES = False
MIN_FOREGROUND_PIXELS = 30

CLASS_VALUE_WHITELIST = [0, 1]
MAX_NUM_CLASSES = 8

CT_CLIP_MIN = -1000.0
CT_CLIP_MAX = 1500.0

# -----------------------------
# Model
# -----------------------------
BASE_CHANNELS = 32
DROPOUT = 0.1

# -----------------------------
# Training
# -----------------------------
BATCH_SIZE = 8
NUM_EPOCHS = 10
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-5
GRAD_CLIP_NORM = 1.0

DICE_WEIGHT = 1.0
CE_WEIGHT = 1.0

SAVE_EVERY = 10
EVAL_EVERY = 1

BEST_CHECKPOINT = CHECKPOINT_DIR / "best_model.pth"
LAST_CHECKPOINT = CHECKPOINT_DIR / "last_checkpoint.pth"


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
    if LEARNING_RATE <= 0:
        raise ValueError(f"LEARNING_RATE must be > 0, got {LEARNING_RATE}.")
    if MAX_NUM_CLASSES < 2:
        raise ValueError(f"MAX_NUM_CLASSES must be >= 2, got {MAX_NUM_CLASSES}.")
    if len(CLASS_VALUE_WHITELIST) < 2:
        raise ValueError("CLASS_VALUE_WHITELIST must contain at least background and one foreground class.")
    if len(CLASS_VALUE_WHITELIST) > MAX_NUM_CLASSES:
        raise ValueError("CLASS_VALUE_WHITELIST exceeds MAX_NUM_CLASSES.")


def ensure_output_dirs() -> None:
    _validate_config()
    for path in [OUTPUT_ROOT, CHECKPOINT_DIR, SAMPLE_DIR, METRIC_DIR]:
        path.mkdir(parents=True, exist_ok=True)
