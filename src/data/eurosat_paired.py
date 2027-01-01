"""Coregistered EuroSAT SAR + optical dataset for cross-sensor explainability.

EuroSAT-SAR (Sentinel-1 VV/VH) is pixel-coregistered to EuroSAT-MS
(Sentinel-2) and shares identical class folders and file stems
(e.g. ``Highway/Highway_1000.tif`` exists in both trees). This loader returns
BOTH modalities for the SAME scene so their attribution maps can be compared
directly on a shared 224x224 grid.

Preprocessing is kept byte-for-byte consistent with the single-modality
loaders / pretraining:
  - Optical MS-12: drop B10 cirrus, ``clip(img / 10000, 0, 1)``.
  - SAR: ``clip((img + 25) / 25, 0, 1)`` (dB in [-25, 0]).

A display RGB image (Sentinel-2 B04/B03/B02, percentile-stretched) is also
returned for figure overlays; it is derived from the same MS GeoTIFF so it is
guaranteed to line up with the SAR/MS tensors.
"""

from __future__ import annotations

import glob
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

import tifffile

# 12-band selection (drop B10 cirrus at index 10), matches eurosat.py / sen12ms.py
S2_BANDS_12 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12]
# Display RGB indices within the raw 13-band Sentinel-2 stack: B04, B03, B02.
S2_RGB_IDX = [3, 2, 1]


class EuroSATPairedDataset(Dataset):
    """Returns coregistered ``{sar, optical, rgb, label, class_name, stem}``.

    Classes (shared by both modalities):
        0 AnnualCrop, 1 Forest, 2 HerbaceousVegetation, 3 Highway,
        4 Industrial, 5 Pasture, 6 PermanentCrop, 7 Residential,
        8 River, 9 SeaLake
    """

    CLASSES = [
        'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway',
        'Industrial', 'Pasture', 'PermanentCrop', 'Residential',
        'River', 'SeaLake',
    ]

    def __init__(
        self,
        ms_root: str = 'data/eurosat/EuroSAT_MS',
        sar_root: str = 'data/eurosat_sar/EuroSAT-SAR',
        split: str = 'test',
        image_size: int = 224,
        optical_channels: int = 12,
        train_ratio: float = 0.7,
        val_ratio: float = 0.15,
        seed: int = 42,
        with_display: bool = True,
    ) -> None:
        self.ms_root = Path(ms_root)
        self.sar_root = Path(sar_root)
        self.split = split
        self.image_size = image_size
        self.optical_channels = optical_channels
        # When False, skip the display-RGB / raw-band resize (big speedup for
        # feature extraction and prediction passes that only need tensors).
        self.with_display = with_display

        # Build the paired sample list: only scenes present in BOTH trees.
        self.samples: List[Tuple[str, str, int, str]] = []  # (ms_path, sar_path, label, stem)
        for label_idx, class_name in enumerate(self.CLASSES):
            ms_dir = self.ms_root / class_name
            sar_dir = self.sar_root / class_name
            if not ms_dir.is_dir() or not sar_dir.is_dir():
                continue
            for ms_path in sorted(glob.glob(str(ms_dir / '*.tif'))):
                stem = Path(ms_path).stem
                sar_path = sar_dir / f'{stem}.tif'
                if sar_path.exists():
                    self.samples.append((ms_path, str(sar_path), label_idx, stem))

        if not self.samples:
            raise ValueError(
                f'No paired samples found between {ms_root} and {sar_root}.'
            )

        # Reproducible 70/15/15 split over the sorted paired list.
        rng = np.random.RandomState(seed)
        indices = rng.permutation(len(self.samples))
        n_train = int(len(self.samples) * train_ratio)
        n_val = int(len(self.samples) * val_ratio)
        if split == 'train':
            self.indices = indices[:n_train]
        elif split == 'val':
            self.indices = indices[n_train:n_train + n_val]
        elif split == 'test':
            self.indices = indices[n_train + n_val:]
        elif split == 'all':
            self.indices = indices
        else:
            raise ValueError(f'Unknown split: {split}')

    # ------------------------------------------------------------------
    # Loading helpers (preprocessing matches the single-modality loaders)
    # ------------------------------------------------------------------
    def _load_ms(self, path: str) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
        """Return (optical_tensor, raw_13band_resized_or_None).

        The raw 13-band resize is only performed when display RGB is needed
        (``with_display`` and not the 3-channel optical mode), avoiding a
        redundant multi-channel resize on the hot path.
        """
        img = tifffile.imread(path).astype(np.float32)
        if img.ndim == 3 and img.shape[2] < img.shape[0]:
            img = np.transpose(img, (2, 0, 1))  # (13, H, W)

        raw = img  # full band stack
        if self.optical_channels == 3:
            # RGB from MS bands B04/B03/B02, normalised like pretraining.
            optical = np.clip(raw[S2_RGB_IDX] / 10000.0, 0, 1)
        else:
            sel = raw[S2_BANDS_12] if raw.shape[0] >= 13 else raw
            optical = np.clip(sel / 10000.0, 0, 1)
        optical = self._resize_chw(optical)

        raw_resized = None
        if self.with_display and self.optical_channels != 3:
            raw_resized = self._resize_chw(raw)

        return torch.from_numpy(optical.copy()), raw_resized

    def _load_sar(self, path: str) -> torch.Tensor:
        img = tifffile.imread(path)
        img = np.asarray(img).astype(np.float32)
        if img.ndim == 2:
            img = np.stack([img, img], axis=0)
        elif img.ndim == 3:
            if img.shape[0] == 2:
                pass
            elif img.shape[2] == 2:
                img = np.transpose(img, (2, 0, 1))
            else:
                img = img[:2] if img.shape[0] >= 2 else np.transpose(img, (2, 0, 1))[:2]
        img = np.clip((img + 25) / 25, 0, 1)
        img = self._resize_chw(img)
        return torch.from_numpy(img.copy())

    def _resize_chw(self, img: np.ndarray) -> np.ndarray:
        if img.shape[1] == self.image_size and img.shape[2] == self.image_size:
            return img.astype(np.float32)
        import cv2
        out = np.zeros((img.shape[0], self.image_size, self.image_size), dtype=np.float32)
        for c in range(img.shape[0]):
            out[c] = cv2.resize(
                img[c], (self.image_size, self.image_size), interpolation=cv2.INTER_LINEAR
            )
        return out

    @staticmethod
    def _display_rgb(raw_resized: np.ndarray) -> np.ndarray:
        """Percentile-stretched RGB (H, W, 3) in [0, 1] for figure overlays."""
        if raw_resized.shape[0] >= 4:
            rgb = raw_resized[S2_RGB_IDX]
        else:
            rgb = raw_resized[:3]
        rgb = np.transpose(rgb, (1, 2, 0)).astype(np.float32)
        lo = np.percentile(rgb, 2, axis=(0, 1), keepdims=True)
        hi = np.percentile(rgb, 98, axis=(0, 1), keepdims=True)
        rgb = np.clip((rgb - lo) / np.maximum(hi - lo, 1e-6), 0, 1)
        return rgb

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Dict:
        real_idx = int(self.indices[idx])
        ms_path, sar_path, label, stem = self.samples[real_idx]
        optical, raw_resized = self._load_ms(ms_path)
        sar = self._load_sar(sar_path)
        if raw_resized is not None:
            rgb = torch.from_numpy(self._display_rgb(raw_resized).copy())  # (H, W, 3)
        else:
            rgb = torch.zeros(1)  # display not requested
        return {
            'sar': sar,
            'optical': optical,
            'rgb': rgb,
            'label': label,
            'class_name': self.CLASSES[label],
            'stem': stem,
        }

    @property
    def num_classes(self) -> int:
        return len(self.CLASSES)

    @property
    def class_names(self) -> List[str]:
        return self.CLASSES


def get_eurosat_paired_dataloaders(
    ms_root: str = 'data/eurosat/EuroSAT_MS',
    sar_root: str = 'data/eurosat_sar/EuroSAT-SAR',
    batch_size: int = 32,
    image_size: int = 224,
    optical_channels: int = 12,
    num_workers: int = 4,
    seed: int = 42,
    splits: Optional[List[str]] = None,
) -> Dict[str, DataLoader]:
    """Build train/val/test dataloaders over the paired dataset."""
    if splits is None:
        splits = ['train', 'val', 'test']
    loaders: Dict[str, DataLoader] = {}
    for split in splits:
        ds = EuroSATPairedDataset(
            ms_root=ms_root, sar_root=sar_root, split=split,
            image_size=image_size, optical_channels=optical_channels, seed=seed,
        )
        loaders[split] = DataLoader(
            ds, batch_size=batch_size, shuffle=(split == 'train'),
            num_workers=num_workers, pin_memory=True,
        )
    return loaders


if __name__ == '__main__':
    ds = EuroSATPairedDataset(split='test')
    print(f'Paired test samples: {len(ds)}')
    sample = ds[0]
    print('sar', sample['sar'].shape, 'optical', sample['optical'].shape,
          'rgb', sample['rgb'].shape, 'class', sample['class_name'])
    print('sar range', float(sample['sar'].min()), float(sample['sar'].max()))
    print('optical range', float(sample['optical'].min()), float(sample['optical'].max()))
