from pathlib import Path
import torch

# -----------------------------
# Paths
# -----------------------------
REAL_IMAGE_DIR = Path("/root/CTtoCT/NasalSeg/images")
REAL_LABEL_DIR = Path("/root/CTtoCT/NasalSeg/labels")

# Optional synthetic training data exported by the CT->CT augmentation step.
# Keep these empty lists if you want to train on real data only.
SYNTH_IMAGE_DIRS = [
    Path("/root/CTtoCT/outputs_ct2ct/synthetic_export/train/images")
]

SYNTH_LABEL_DIRS = [
    Path("/root/CTtoCT/outputs_ct2ct/synthetic_export/train/labels")
]
USE_SYNTHETIC_FOR_TRAIN = True

OUTPUT_ROOT = Path("outputs_nnunet25d_aug")
CHECKPOINT_DIR = OUTPUT_ROOT / "checkpoints"
SAMPLE_DIR = OUTPUT_ROOT / "samples"
METRIC_DIR = OUTPUT_ROOT / "metrics"
PRED_DIR = OUTPUT_ROOT / "predictions"

REAL_SPLIT_JSON = OUTPUT_ROOT / "real_split_metadata.json"
TRAIN_METRICS_CSV = METRIC_DIR / "train_metrics.csv"
PRED_METRICS_CSV = METRIC_DIR / "prediction_metrics.csv"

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

# Label values that should be mapped to contiguous class indices [0..C-1].
CLASS_VALUE_WHITELIST = [0, 1]
MAX_NUM_CLASSES = 8

CT_CLIP_MIN = -1000.0
CT_CLIP_MAX = 1500.0

# -----------------------------
# 2.5D input
# -----------------------------
NUM_INPUT_SLICES = 3   # previous, current, next
CENTER_SLICE_INDEX = 1

# -----------------------------
# Model
# -----------------------------
BASE_CHANNELS = 32
DROPOUT = 0.1

# -----------------------------
# Training
# -----------------------------
BATCH_SIZE = 8
NUM_EPOCHS = 4
LEARNING_RATE = 2e-4
WEIGHT_DECAY = 1e-5
GRAD_CLIP_NORM = 1.0

DICE_WEIGHT = 1.0
CE_WEIGHT = 1.0

SAVE_EVERY = 10
EVAL_EVERY = 1

BEST_CHECKPOINT = CHECKPOINT_DIR / "best_model.pth"
LAST_CHECKPOINT = CHECKPOINT_DIR / "last_checkpoint.pth"

# -----------------------------
# Prediction
# -----------------------------
SAVE_PRED_AS_INT16 = True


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
    if NUM_INPUT_SLICES != 3 or CENTER_SLICE_INDEX != 1:
        raise ValueError("This implementation expects 3 adjacent slices with center index 1.")
    if USE_SYNTHETIC_FOR_TRAIN and len(SYNTH_IMAGE_DIRS) != len(SYNTH_LABEL_DIRS):
        raise ValueError("SYNTH_IMAGE_DIRS and SYNTH_LABEL_DIRS must have the same length.")


def ensure_output_dirs() -> None:
    _validate_config()
    for path in [OUTPUT_ROOT, CHECKPOINT_DIR, SAMPLE_DIR, METRIC_DIR, PRED_DIR]:
        path.mkdir(parents=True, exist_ok=True)
