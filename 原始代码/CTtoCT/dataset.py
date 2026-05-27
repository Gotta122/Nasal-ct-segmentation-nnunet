from __future__ import annotations

import os
os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Sequence, Tuple
import json
import random

import albumentations as A
import cv2
import nrrd
import numpy as np
import torch
from torch.utils.data import Dataset

import config


@dataclass(frozen=True)
class CaseInfo:
    case_id: str
    image_path: Path
    label_path: Path


@dataclass(frozen=True)
class CropBox:
    y1: int
    y2: int
    x1: int
    x2: int

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def width(self) -> int:
        return self.x2 - self.x1


def _extract_case_id(path: Path, suffix: str) -> str:
    name = path.stem
    if not name.endswith(suffix):
        raise ValueError(f"Unexpected file name: {path.name}")
    return name[: -len(suffix)]


def collect_case_pairs(image_dir: Path, label_dir: Path) -> List[CaseInfo]:
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)

    image_map = {}
    for path in sorted(image_dir.glob("*.nrrd")):
        image_map[_extract_case_id(path, "_img")] = path

    label_map = {}
    for path in sorted(label_dir.glob("*.nrrd")):
        label_map[_extract_case_id(path, "_seg")] = path

    common_ids = sorted(set(image_map) & set(label_map))
    if not common_ids:
        raise FileNotFoundError(
            f"No paired NRRD files found under {image_dir} and {label_dir}."
        )

    return [CaseInfo(case_id=cid, image_path=image_map[cid], label_path=label_map[cid]) for cid in common_ids]


def split_case_infos(case_infos: Sequence[CaseInfo], val_ratio: float, seed: int) -> Tuple[List[CaseInfo], List[CaseInfo]]:
    case_infos = list(case_infos)
    rng = random.Random(seed)
    shuffled = case_infos[:]
    rng.shuffle(shuffled)

    if len(shuffled) < 2:
        return shuffled, []

    val_count = max(1, int(round(len(shuffled) * val_ratio)))
    val_count = min(val_count, len(shuffled) - 1)

    val_cases = sorted(shuffled[:val_count], key=lambda x: x.case_id)
    train_cases = sorted(shuffled[val_count:], key=lambda x: x.case_id)
    return train_cases, val_cases


def save_split_metadata(metadata_path: Path, train_cases: Sequence[CaseInfo], val_cases: Sequence[CaseInfo]) -> None:
    payload = {
        "train_ids": [c.case_id for c in train_cases],
        "val_ids": [c.case_id for c in val_cases],
        "image_dir": str(config.IMAGE_DIR),
        "label_dir": str(config.LABEL_DIR),
        "seed": config.SEED,
        "val_ratio": config.VAL_RATIO,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_split_metadata(metadata_path: Path) -> Dict:
    return json.loads(Path(metadata_path).read_text(encoding="utf-8"))


def build_case_lists_from_metadata(metadata: Dict, case_infos: Sequence[CaseInfo]) -> Tuple[List[CaseInfo], List[CaseInfo]]:
    train_ids = set(metadata["train_ids"])
    val_ids = set(metadata["val_ids"])

    train_cases = [c for c in case_infos if c.case_id in train_ids]
    val_cases = [c for c in case_infos if c.case_id in val_ids]
    return sorted(train_cases, key=lambda x: x.case_id), sorted(val_cases, key=lambda x: x.case_id)


def normalize_ct_np(image_2d: np.ndarray) -> np.ndarray:
    image_2d = image_2d.astype(np.float32)
    image_2d = np.clip(image_2d, config.CT_CLIP_MIN, config.CT_CLIP_MAX)
    image_2d = (image_2d - config.CT_CLIP_MIN) / (config.CT_CLIP_MAX - config.CT_CLIP_MIN)
    image_2d = image_2d * 2.0 - 1.0
    return image_2d.astype(np.float32)


def denormalize_ct_np(image_2d: np.ndarray) -> np.ndarray:
    image_2d = image_2d.astype(np.float32)
    image_2d = (image_2d + 1.0) * 0.5
    image_2d = image_2d * (config.CT_CLIP_MAX - config.CT_CLIP_MIN) + config.CT_CLIP_MIN
    return image_2d.astype(np.float32)


def has_enough_foreground(label_2d: np.ndarray, min_foreground_pixels: int) -> bool:
    foreground = int(np.count_nonzero(np.rint(label_2d).astype(np.int64) > 0))
    return foreground >= int(min_foreground_pixels)


def _compute_roi_bounds_from_mask(mask_2d: np.ndarray, margin: int, min_size: int) -> CropBox:
    ys, xs = np.where(mask_2d > 0)
    h, w = mask_2d.shape

    if len(ys) == 0 or len(xs) == 0:
        cy, cx = h // 2, w // 2
        half = max(min_size // 2, 1)
        y1 = max(0, cy - half)
        y2 = min(h, cy + half)
        x1 = max(0, cx - half)
        x2 = min(w, cx + half)
        return CropBox(y1, y2, x1, x2)

    y1 = max(0, int(ys.min()) - margin)
    y2 = min(h, int(ys.max()) + 1 + margin)
    x1 = max(0, int(xs.min()) - margin)
    x2 = min(w, int(xs.max()) + 1 + margin)

    cur_h = y2 - y1
    cur_w = x2 - x1

    if cur_h < min_size:
        pad = min_size - cur_h
        y1 = max(0, y1 - pad // 2)
        y2 = min(h, y2 + pad - pad // 2)
    if cur_w < min_size:
        pad = min_size - cur_w
        x1 = max(0, x1 - pad // 2)
        x2 = min(w, x2 + pad - pad // 2)

    if (y2 - y1) < min_size:
        if y1 == 0:
            y2 = min(h, min_size)
        elif y2 == h:
            y1 = max(0, h - min_size)
    if (x2 - x1) < min_size:
        if x1 == 0:
            x2 = min(w, min_size)
        elif x2 == w:
            x1 = max(0, w - min_size)

    return CropBox(y1, y2, x1, x2)


def crop_pair_to_label_roi(image_2d: np.ndarray, label_2d: np.ndarray, margin: int, min_size: int):
    label_int = np.rint(label_2d).astype(np.int64)
    crop_box = _compute_roi_bounds_from_mask(label_int, margin=margin, min_size=min_size)
    image_crop = image_2d[crop_box.y1:crop_box.y2, crop_box.x1:crop_box.x2]
    label_crop = label_int[crop_box.y1:crop_box.y2, crop_box.x1:crop_box.x2]
    return image_crop.astype(np.float32), label_crop.astype(np.int64), crop_box


def resize_patch_to_box(patch_2d: np.ndarray, crop_box: CropBox) -> np.ndarray:
    return cv2.resize(
        patch_2d.astype(np.float32),
        (crop_box.width, crop_box.height),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float32)


def apply_source_style_augment(image_2d_hu: np.ndarray, rng: np.random.Generator | None = None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()

    image = np.clip(image_2d_hu.astype(np.float32), config.CT_CLIP_MIN, config.CT_CLIP_MAX)
    if rng.random() < config.SOURCE_IDENTITY_PROB:
        return image

    shift = rng.uniform(-config.SOURCE_BRIGHTNESS_SHIFT_HU, config.SOURCE_BRIGHTNESS_SHIFT_HU)
    image = image + shift

    center = 0.5 * (config.CT_CLIP_MIN + config.CT_CLIP_MAX)
    scale = 1.0 + rng.uniform(-config.SOURCE_CONTRAST_SCALE, config.SOURCE_CONTRAST_SCALE)
    image = (image - center) * scale + center

    gmin, gmax = config.SOURCE_GAMMA_RANGE
    gamma = rng.uniform(gmin, gmax)
    norm01 = (np.clip(image, config.CT_CLIP_MIN, config.CT_CLIP_MAX) - config.CT_CLIP_MIN) / (config.CT_CLIP_MAX - config.CT_CLIP_MIN)
    norm01 = np.power(np.clip(norm01, 1e-6, 1.0), gamma)
    image = norm01 * (config.CT_CLIP_MAX - config.CT_CLIP_MIN) + config.CT_CLIP_MIN

    if rng.random() < config.SOURCE_BLUR_PROB:
        image = cv2.GaussianBlur(image, (3, 3), sigmaX=0.6)

    noise = rng.normal(0.0, config.SOURCE_GAUSSIAN_NOISE_STD_HU, size=image.shape).astype(np.float32)
    image = image + noise

    image = np.clip(image, config.CT_CLIP_MIN, config.CT_CLIP_MAX)
    return image.astype(np.float32)


def get_train_transform() -> A.Compose:
    return A.Compose(
        [
            A.HorizontalFlip(p=0.5),
            A.ShiftScaleRotate(
                shift_limit=0.03,
                scale_limit=0.05,
                rotate_limit=5,
                interpolation=cv2.INTER_LINEAR,
                border_mode=cv2.BORDER_CONSTANT,
                value=0.0,
                mask_value=0,
                p=0.35,
            ),
            A.Resize(height=config.INPUT_SIZE, width=config.INPUT_SIZE),
        ]
    )


def get_val_transform() -> A.Compose:
    return A.Compose([A.Resize(height=config.INPUT_SIZE, width=config.INPUT_SIZE)])


class _VolumeCache:
    def __init__(self, max_size: int = 4) -> None:
        self.max_size = max_size
        self._store: OrderedDict[str, Tuple[np.ndarray, dict, np.ndarray, dict]] = OrderedDict()

    def get(self, key: str):
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key: str, value) -> None:
        self._store[key] = value
        self._store.move_to_end(key)
        while len(self._store) > self.max_size:
            self._store.popitem(last=False)


class CTToCTSliceDataset(Dataset):
    def __init__(
        self,
        case_infos: Sequence[CaseInfo],
        train: bool,
        use_only_nonempty_slices: bool = False,
        min_foreground_pixels: int = 10,
        cache_volumes: bool = True,
        cache_size: int = 4,
    ) -> None:
        self.case_infos = list(case_infos)
        self.case_map = {case.case_id: case for case in self.case_infos}
        self.train = train
        self.use_only_nonempty_slices = use_only_nonempty_slices
        self.min_foreground_pixels = min_foreground_pixels
        self.transform = get_train_transform() if train else get_val_transform()
        self.cache_volumes = cache_volumes
        self.cache = _VolumeCache(max_size=cache_size) if cache_volumes else None
        self.samples = self._build_index()

    def _read_case(self, case: CaseInfo):
        if self.cache_volumes:
            cached = self.cache.get(case.case_id)
            if cached is not None:
                return cached

        try:
            image_volume, image_header = nrrd.read(str(case.image_path))
            label_volume, label_header = nrrd.read(str(case.label_path))
        except Exception as exc:
            raise RuntimeError(f"Failed to read NRRD for case {case.case_id}: {exc}") from exc

        image_volume = image_volume.astype(np.float32)
        label_volume = np.rint(label_volume).astype(np.int64)

        if image_volume.shape != label_volume.shape:
            raise ValueError(
                f"Shape mismatch for {case.case_id}: image {image_volume.shape} vs label {label_volume.shape}"
            )

        payload = (image_volume, image_header, label_volume, label_header)
        if self.cache_volumes:
            self.cache.put(case.case_id, payload)
        return payload

    def _build_index(self) -> List[Tuple[str, int]]:
        items: List[Tuple[str, int]] = []
        for case in self.case_infos:
            _, _, label_volume, _ = self._read_case(case)
            num_slices = int(label_volume.shape[0])
            for slice_idx in range(num_slices):
                if self.use_only_nonempty_slices:
                    if not has_enough_foreground(label_volume[slice_idx], self.min_foreground_pixels):
                        continue
                items.append((case.case_id, slice_idx))
        if not items:
            raise RuntimeError("No valid slices found. Check the label content or slice filter settings.")
        return items

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        case_id, slice_idx = self.samples[index]
        case = self.case_map[case_id]
        image_volume, _, label_volume, _ = self._read_case(case)

        image_slice = image_volume[slice_idx]
        label_slice = label_volume[slice_idx]
        used_roi = False

        if config.ROI_CROP_ENABLED and has_enough_foreground(label_slice, self.min_foreground_pixels):
            image_slice, label_slice, crop_box = crop_pair_to_label_roi(
                image_slice,
                label_slice,
                margin=config.ROI_MARGIN,
                min_size=config.ROI_MIN_SIZE,
            )
            used_roi = True
        else:
            h, w = image_slice.shape
            crop_box = CropBox(0, h, 0, w)

        transformed = self.transform(image=image_slice.astype(np.float32), mask=label_slice.astype(np.int64))
        target_hu = transformed["image"].astype(np.float32)

        source_hu = target_hu.copy()
        if self.train and config.ENABLE_SOURCE_STYLE_AUG_TRAIN:
            source_hu = apply_source_style_augment(source_hu)

        source_norm = normalize_ct_np(source_hu)
        target_norm = normalize_ct_np(target_hu)

        source_tensor = torch.from_numpy(source_norm).unsqueeze(0).float()
        target_tensor = torch.from_numpy(target_norm).unsqueeze(0).float()

        return {
            "source": source_tensor,
            "target": target_tensor,
            "case_id": case_id,
            "slice_idx": slice_idx,
            "used_roi": used_roi,
            "crop_box": torch.tensor([crop_box.y1, crop_box.y2, crop_box.x1, crop_box.x2], dtype=torch.int32),
        }


def load_volume_pair(case: CaseInfo) -> Tuple[np.ndarray, dict, np.ndarray, dict]:
    try:
        image_volume, image_header = nrrd.read(str(case.image_path))
        label_volume, label_header = nrrd.read(str(case.label_path))
    except Exception as exc:
        raise RuntimeError(f"Failed to read NRRD for case {case.case_id}: {exc}") from exc

    image_volume = image_volume.astype(np.float32)
    label_volume = np.rint(label_volume).astype(np.int64)
    if image_volume.shape != label_volume.shape:
        raise ValueError(
            f"Shape mismatch for {case.case_id}: image {image_volume.shape} vs label {label_volume.shape}"
        )
    return image_volume, image_header, label_volume, label_header
