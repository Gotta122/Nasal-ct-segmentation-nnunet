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
    source_group: str  # "real" or "synthetic"


def _extract_case_id(path: Path, suffix: str) -> str:
    name = path.stem
    if not name.endswith(suffix):
        raise ValueError(f"Unexpected file name: {path.name}")
    return name[:-len(suffix)]


def _collect_pairs_from_dirs(image_dir: Path, label_dir: Path, source_group: str) -> List[CaseInfo]:
    image_dir = Path(image_dir)
    label_dir = Path(label_dir)
    if not image_dir.exists() or not label_dir.exists():
        return []

    image_map = {}
    for path in sorted(image_dir.glob("*.nrrd")):
        image_map[_extract_case_id(path, "_img")] = path

    label_map = {}
    for path in sorted(label_dir.glob("*.nrrd")):
        label_map[_extract_case_id(path, "_seg")] = path

    common_ids = sorted(set(image_map) & set(label_map))
    return [
        CaseInfo(case_id=cid, image_path=image_map[cid], label_path=label_map[cid], source_group=source_group)
        for cid in common_ids
    ]


def collect_real_case_pairs(image_dir: Path, label_dir: Path) -> List[CaseInfo]:
    cases = _collect_pairs_from_dirs(image_dir, label_dir, source_group="real")
    if not cases:
        raise FileNotFoundError(f"No paired NRRD files found under {image_dir} and {label_dir}.")
    return cases


def collect_synthetic_case_pairs(image_dirs: Sequence[Path], label_dirs: Sequence[Path]) -> List[CaseInfo]:
    all_cases: List[CaseInfo] = []
    for image_dir, label_dir in zip(image_dirs, label_dirs):
        all_cases.extend(_collect_pairs_from_dirs(image_dir, label_dir, source_group="synthetic"))
    return sorted(all_cases, key=lambda x: x.case_id)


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
        "image_dir": str(config.REAL_IMAGE_DIR),
        "label_dir": str(config.REAL_LABEL_DIR),
        "seed": config.SEED,
        "val_ratio": config.VAL_RATIO,
    }
    metadata_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_split_metadata(metadata_path: Path) -> Dict:
    return json.loads(Path(metadata_path).read_text(encoding="utf-8"))


def build_real_case_lists_from_metadata(metadata: Dict, case_infos: Sequence[CaseInfo]) -> Tuple[List[CaseInfo], List[CaseInfo]]:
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


def has_enough_foreground(label_2d: np.ndarray, min_foreground_pixels: int) -> bool:
    foreground = int(np.count_nonzero(np.isin(np.rint(label_2d).astype(np.int64), config.CLASS_VALUE_WHITELIST[1:])))
    return foreground >= int(min_foreground_pixels)


def remap_label_values(label_2d: np.ndarray) -> np.ndarray:
    label_int = np.rint(label_2d).astype(np.int64)
    mapped = np.zeros_like(label_int, dtype=np.int64)
    for idx, val in enumerate(config.CLASS_VALUE_WHITELIST):
        mapped[label_int == int(val)] = idx
    return mapped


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


class CT25DSliceDataset(Dataset):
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
            raise RuntimeError("No valid slices found. Check labels or slice filter settings.")
        return items

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int):
        case_id, slice_idx = self.samples[index]
        case = self.case_map[case_id]
        image_volume, _, label_volume, _ = self._read_case(case)

        depth = image_volume.shape[0]
        prev_idx = max(0, slice_idx - 1)
        next_idx = min(depth - 1, slice_idx + 1)

        stack = np.stack(
            [
                image_volume[prev_idx],
                image_volume[slice_idx],
                image_volume[next_idx],
            ],
            axis=-1,
        ).astype(np.float32)
        label_slice = label_volume[slice_idx].astype(np.int64)

        transformed = self.transform(image=stack, mask=label_slice)
        stack = transformed["image"].astype(np.float32)
        label_slice = remap_label_values(transformed["mask"])

        channels = [normalize_ct_np(stack[..., c]) for c in range(stack.shape[-1])]
        stack_chw = np.stack(channels, axis=0)

        image_tensor = torch.from_numpy(stack_chw).float()
        label_tensor = torch.from_numpy(label_slice).long()

        return {
            "image": image_tensor,
            "label": label_tensor,
            "case_id": case_id,
            "slice_idx": slice_idx,
            "center_image": torch.from_numpy(normalize_ct_np(stack[..., 1])).unsqueeze(0).float(),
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
