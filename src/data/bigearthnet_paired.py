"""Coregistered BigEarthNet SAR + optical dataset (multi-label).

Uses torchgeo's BigEarthNet with ``bands='all'`` so that Sentinel-1 (VV, VH)
and Sentinel-2 (12 bands) for the SAME patch are returned together, then splits
them into separate SAR and optical tensors. This mirrors
``EuroSATPairedDataset`` for the multi-label BigEarthNet setting used as the
secondary cross-sensor agreement benchmark.

Returns ``{sar (2,H,W), optical (12,H,W), label (19,), index}``. Preprocessing
matches pretraining: SAR clipped to [-25, 0] dB and rescaled; optical /10000.
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from torchgeo.datasets import BigEarthNet as TorchGeoBigEarthNet

from .bigearthnet import BEN_CLASSES, NUM_CLASSES

# In bands='all', channel order is VV, VH, then the 12 S2 bands.
SAR_SLICE = slice(0, 2)
OPT_SLICE = slice(2, 14)


class BigEarthNetPairedDataset(Dataset):
    """Coregistered S1+S2 BigEarthNet patches with 19-class multi-hot labels."""

    CLASSES = BEN_CLASSES

    def __init__(
        self,
        data_dir: str = 'data/bigearthnet',
        split: str = 'test',
        image_size: int = 224,
        download: bool = False,
        max_items: Optional[int] = None,
    ) -> None:
        self.image_size = image_size
        self.dataset = TorchGeoBigEarthNet(
            root=data_dir, split=split, bands='all', num_classes=19, download=download,
        )
        self.valid_indices = self._filter_valid_indices()
        if max_items is not None:
            self.valid_indices = self.valid_indices[:max_items]

    def _filter_valid_indices(self) -> list:
        valid = []
        for i in range(len(self.dataset)):
            fd = self.dataset.folders[i]
            if os.path.isdir(fd['s1']) and os.path.isdir(fd['s2']):
                valid.append(i)
        return valid

    def __len__(self) -> int:
        return len(self.valid_indices)

    def _preprocess(self, img: torch.Tensor):
        sar = img[SAR_SLICE].float()
        opt = img[OPT_SLICE].float()
        sar = torch.clamp(sar, -25.0, 0.0)
        sar = (sar + 25.0) / 25.0
        opt = torch.clamp(opt / 10000.0, 0, 1)
        if sar.shape[1] != self.image_size or sar.shape[2] != self.image_size:
            sar = F.interpolate(sar.unsqueeze(0), size=(self.image_size, self.image_size),
                                mode='bilinear', align_corners=False).squeeze(0)
            opt = F.interpolate(opt.unsqueeze(0), size=(self.image_size, self.image_size),
                                mode='bilinear', align_corners=False).squeeze(0)
        return sar, opt

    def __getitem__(self, idx: int) -> Dict:
        real_idx = self.valid_indices[idx]
        try:
            sample = self.dataset[real_idx]
        except Exception:
            for offset in range(1, 11):
                try:
                    sample = self.dataset[self.valid_indices[(idx + offset) % len(self.valid_indices)]]
                    break
                except Exception:
                    continue
            else:
                return {'sar': torch.zeros(2, self.image_size, self.image_size),
                        'optical': torch.zeros(12, self.image_size, self.image_size),
                        'label': torch.zeros(NUM_CLASSES), 'index': real_idx}
        sar, opt = self._preprocess(sample['image'])
        return {'sar': sar, 'optical': opt, 'label': sample['label'].float(), 'index': real_idx}

    @property
    def num_classes(self) -> int:
        return NUM_CLASSES

    @property
    def class_names(self) -> List[str]:
        return BEN_CLASSES


def get_bigearthnet_paired_dataloaders(
    data_dir: str = 'data/bigearthnet',
    batch_size: int = 64,
    image_size: int = 224,
    num_workers: int = 8,
    splits: Optional[List[str]] = None,
    max_items: Optional[Dict[str, int]] = None,
) -> Dict[str, DataLoader]:
    if splits is None:
        splits = ['train', 'test']
    loaders = {}
    for split in splits:
        mi = (max_items or {}).get(split)
        ds = BigEarthNetPairedDataset(data_dir=data_dir, split=split,
                                      image_size=image_size, max_items=mi)
        loaders[split] = DataLoader(ds, batch_size=batch_size, shuffle=False,
                                    num_workers=num_workers, pin_memory=True)
    return loaders


if __name__ == '__main__':
    ds = BigEarthNetPairedDataset(split='test', max_items=8)
    print('paired BEN test items:', len(ds))
    s = ds[0]
    print('sar', tuple(s['sar'].shape), 'opt', tuple(s['optical'].shape),
          'label sum', int(s['label'].sum()))
