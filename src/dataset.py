"""Step 4b: Reusable PyTorch Dataset for paired before/after satellite tiles.

This file runs in Google Colab (where PyTorch is installed).
Works for ANY dataset using the folder layout:
    <root>/before/<name>.png (or .tif)
    <root>/after/<name>.png
    <root>/masks/<name>.png   (single-channel integer class IDs: 0, 1, 2, 3)

Key PyTorch concepts:
1. `__len__`     -> tells PyTorch how many paired tiles exist.
2. `__getitem__` -> loads one (image_pair, mask) example as PyTorch tensors.
3. Channel order -> NumPy/OpenCV uses (H, W, C), PyTorch uses (C, H, W)!
4. Early fusion  -> stack before (3 ch) + after (3 ch) into ONE (6, H, W) input tensor.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset


class DisasterChangeDataset(Dataset):
    """Loads aligned (before, after) RGB pairs and their integer class masks."""

    def __init__(self, split_dir: str | Path, augment: bool = False) -> None:
        self.split_dir = Path(split_dir)
        self.before_dir = self.split_dir / "before"
        self.after_dir = self.split_dir / "after"
        self.mask_dir = self.split_dir / "masks"
        self.augment = augment

        self.filenames = sorted(p.name for p in self.before_dir.glob("*.png"))
        if not self.filenames:
            raise FileNotFoundError(f"No PNG tiles found in {self.before_dir}")

    def __len__(self) -> int:
        return len(self.filenames)

    @staticmethod
    def _read_rgb(path: Path) -> np.ndarray:
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        name = self.filenames[idx]
        before = self._read_rgb(self.before_dir / name)
        after = self._read_rgb(self.after_dir / name)
        mask = cv2.imread(str(self.mask_dir / name), cv2.IMREAD_GRAYSCALE)
        if mask is None:
            raise FileNotFoundError(f"Could not read mask: {self.mask_dir / name}")

        # Simple training-only augmentations (applied identically to before, after, mask!).
        if self.augment:
            if np.random.rand() < 0.5:
                before = np.fliplr(before).copy()
                after = np.fliplr(after).copy()
                mask = np.fliplr(mask).copy()
            if np.random.rand() < 0.5:
                before = np.flipud(before).copy()
                after = np.flipud(after).copy()
                mask = np.flipud(mask).copy()
            k = np.random.randint(0, 4)  # random 0/90/180/270 deg rotation
            if k:
                before = np.rot90(before, k).copy()
                after = np.rot90(after, k).copy()
                mask = np.rot90(mask, k).copy()

        # Scale pixels from 0..255 -> 0.0..1.0 float32.
        before_f = before.astype(np.float32) / 255.0
        after_f = after.astype(np.float32) / 255.0

        # Stack RGB + RGB along the channel axis -> (H, W, 6)
        paired = np.concatenate([before_f, after_f], axis=2)

        # Transpose (H, W, C) -> (C, H, W) for PyTorch: final shape (6, H, W).
        image_tensor = torch.from_numpy(paired.transpose(2, 0, 1))
        # Cross-entropy loss expects mask shape (H, W) with integer dtype int64 (long).
        mask_tensor = torch.from_numpy(mask.astype(np.int64))

        return image_tensor, mask_tensor
