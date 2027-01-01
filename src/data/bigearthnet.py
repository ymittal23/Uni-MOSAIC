"""
BigEarthNet Dataset wrapper for MOSAIC evaluation.
19-class multi-label land cover classification from Sentinel-1/2 imagery.

Uses torchgeo's BigEarthNet class for data loading and wraps it
to provide the interface expected by our evaluation pipeline.

Supports:
  - MS-12 (12-band multispectral Sentinel-2)
  - RGB (3-band, extracted from B04/B03/B02)
  - SAR (2-band Sentinel-1 VV+VH)

Labels are multi-hot vectors of shape (19,).
"""

import os
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Optional, Tuple, List, Dict
import cv2

from torchgeo.datasets import BigEarthNet as TorchGeoBigEarthNet


# 19-class BigEarthNet labels (CLC 2018 mapping)
BEN_CLASSES = [
    'Urban fabric',
    'Industrial or commercial units',
    'Arable land',
    'Permanent crops',
    'Pastures',
    'Complex cultivation patterns',
    'Land principally occupied by agriculture',
    'Agro-forestry areas',
    'Broad-leaved forest',
    'Coniferous forest',
    'Mixed forest',
    'Natural grassland and sparsely vegetated areas',
    'Moors, heathland and sclerophyllous vegetation',
    'Transitional woodland, shrub',
    'Beaches, dunes, sands',
    'Inland wetlands',
    'Coastal wetlands',
    'Inland waters',
    'Marine waters',
]

NUM_CLASSES = 19

# torchgeo BigEarthNet S2 bands (sorted alphabetically by sort_sentinel2_bands):
# When bands='s2': B01(0), B02(1), B03(2), B04(3), B05(4), B06(5), B07(6), B08(7), B8A(8), B09(9), B11(10), B12(11)
# When bands='s1': VV(0), VH(1)
# When bands='all': VV(0), VH(1), then S2 bands as above

# For RGB extraction from S2 (12-band):
# B04(Red) = index 3, B03(Green) = index 2, B02(Blue) = index 1
RGB_INDICES_S2 = [3, 2, 1]  # B04(Red), B03(Green), B02(Blue)

# ImageNet normalization for RGB
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class BigEarthNetDataset(Dataset):
    """
    BigEarthNet dataset wrapper for MOSAIC evaluation.

    Wraps torchgeo.datasets.BigEarthNet and provides preprocessing
    matching our pretraining pipeline.
    """

    CLASSES = BEN_CLASSES

    def __init__(
        self,
        data_dir: str,
        split: str = 'train',
        modality: str = 'optical',
        optical_channels: int = 12,
        image_size: int = 224,
        download: bool = False,
    ):
        """
        Args:
            data_dir: Root directory for BigEarthNet data
            split: 'train', 'val', or 'test'
            modality: 'optical' or 'sar'
            optical_channels: 3 for RGB, 12 for MS-12 (only used when modality='optical')
            image_size: Output image size (default 224)
            download: Whether to download data if not present
        """
        self.modality = modality
        self.optical_channels = optical_channels if modality == 'optical' else 2
        self.image_size = image_size

        # Choose bands based on modality
        if modality == 'optical':
            bands = 's2'
        else:
            bands = 's1'

        self.dataset = TorchGeoBigEarthNet(
            root=data_dir,
            split=split,
            bands=bands,
            num_classes=19,
            download=download,
        )

        # Filter out entries with missing data folders (common for S1)
        self.valid_indices = self._filter_valid_indices()

    def _filter_valid_indices(self) -> list:
        """Filter out dataset entries whose S1/S2 folders don't exist on disk.

        BigEarthNet 19-class split CSVs reference S2-S1 pairs, but some S1
        patches were removed from the filtered archive. This filters to only
        entries where all required data folders exist.
        """
        valid = []
        total = len(self.dataset)
        for i in range(total):
            folder_dict = self.dataset.folders[i]
            # Check the relevant folder(s) based on band selection
            if self.dataset.bands == 's1':
                ok = os.path.isdir(folder_dict['s1'])
            elif self.dataset.bands == 's2':
                ok = os.path.isdir(folder_dict['s2'])
            else:  # 'all'
                ok = os.path.isdir(folder_dict['s1']) and os.path.isdir(folder_dict['s2'])
            if ok:
                valid.append(i)
        if len(valid) < total:
            print(f"  [BigEarthNet] Filtered to {len(valid)}/{total} valid entries "
                  f"({total-len(valid)} missing data folders)")
        return valid

    def __len__(self) -> int:
        return len(self.valid_indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        real_idx = self.valid_indices[idx]

        # Handle corrupt TIF files by falling back to a neighbouring sample
        try:
            sample = self.dataset[real_idx]
        except Exception:
            # Try up to 10 neighbours before giving up
            for offset in range(1, 11):
                try:
                    fallback_idx = (idx + offset) % len(self.valid_indices)
                    sample = self.dataset[self.valid_indices[fallback_idx]]
                    break
                except Exception:
                    continue
            else:
                # Return zeros as last resort
                c = self.optical_channels
                return (torch.zeros(c, self.image_size, self.image_size),
                        torch.zeros(NUM_CLASSES))

        img = sample['image'].float()  # (C, H, W)
        label = sample['label'].float()  # (19,)

        # --- preprocessing ---
        if self.modality == 'optical':
            # S2 reflectance: scale to [0, 1]
            img = torch.clamp(img / 10000.0, 0, 1)

            if self.optical_channels == 3:
                # Extract RGB: B04(Red), B03(Green), B02(Blue)
                img = img[RGB_INDICES_S2]  # (3, H, W)
                # No ImageNet normalization: pretraining uses /10000 scaling to [0, 1]
                # Data is already in [0, 1] from the clamp above
        else:
            # SAR preprocessing: clip to [-25, 0] dB, rescale to [0, 1]
            img = torch.clamp(img, -25.0, 0.0)
            img = (img + 25.0) / 25.0

        # --- resize to target size ---
        if img.shape[1] != self.image_size or img.shape[2] != self.image_size:
            img = F.interpolate(
                img.unsqueeze(0),
                size=(self.image_size, self.image_size),
                mode='bilinear',
                align_corners=False,
            ).squeeze(0)

        return img, label

    @property
    def num_classes(self) -> int:
        return NUM_CLASSES

    @property
    def class_names(self) -> List[str]:
        return BEN_CLASSES


def get_bigearthnet_dataloaders(
    data_dir: str,
    modality: str = 'optical',
    optical_channels: int = 12,
    batch_size: int = 256,
    image_size: int = 224,
    num_workers: int = 8,
    download: bool = False,
) -> Dict[str, DataLoader]:
    """
    Get BigEarthNet dataloaders for train/val/test.
    """
    loaders = {}
    for split in ['train', 'val', 'test']:
        ds = BigEarthNetDataset(
            data_dir=data_dir,
            split=split,
            modality=modality,
            optical_channels=optical_channels,
            image_size=image_size,
            download=download,
        )
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=False,  # No shuffle needed for feature extraction
            num_workers=num_workers,
            pin_memory=True,
            drop_last=False,
        )
    return loaders


if __name__ == '__main__':
    data_dir = 'data/bigearthnet'

    print("=== Testing S2 optical (12-band) ===")
    loaders = get_bigearthnet_dataloaders(data_dir, modality='optical', optical_channels=12, batch_size=4, num_workers=0)
    imgs, labels = next(iter(loaders['test']))
    print(f"Image shape: {imgs.shape}")
    print(f"Label shape: {labels.shape}")
    print(f"Label example: {labels[0]}")
    print(f"Image range: [{imgs.min():.3f}, {imgs.max():.3f}]")
    print(f"Train size: {len(loaders['train'].dataset)}")
    print(f"Val size: {len(loaders['val'].dataset)}")
    print(f"Test size: {len(loaders['test'].dataset)}")

    print("\n=== Testing RGB (3-band) ===")
    loaders_rgb = get_bigearthnet_dataloaders(data_dir, modality='optical', optical_channels=3, batch_size=4, num_workers=0)
    imgs_rgb, _ = next(iter(loaders_rgb['test']))
    print(f"RGB shape: {imgs_rgb.shape}")
    print(f"RGB range: [{imgs_rgb.min():.3f}, {imgs_rgb.max():.3f}]")

    print("\n=== Testing SAR (2-band) ===")
    loaders_sar = get_bigearthnet_dataloaders(data_dir, modality='sar', batch_size=4, num_workers=0)
    imgs_sar, _ = next(iter(loaders_sar['test']))
    print(f"SAR shape: {imgs_sar.shape}")
    print(f"SAR range: [{imgs_sar.min():.3f}, {imgs_sar.max():.3f}]")
