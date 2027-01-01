"""
Memmap-backed Sen12MS-CR dataset.

Reads the contiguous cache produced by scripts/build_sen12ms_cache.py instead
of thousands of individual TIFFs, which is what removes the I/O stall that
capped training at 0% GPU utilization.

Augmentation is unchanged: the cache stores pre-augmentation arrays and this
class calls the same Sen12MSCRDataset._augment, so the training distribution
matches the uncached pipeline apart from uint8 quantization of the inputs.

The block sampler is the other half of the fix. The cache was written in
globally shuffled order, so reading a contiguous block yields a uniform random
sample of the corpus while keeping disk access near-sequential. Batches
therefore stay as diverse as with full shuffling, which the contrastive loss
depends on, without paying for ~100k random seeks per epoch.
"""

import json
import os
from typing import Dict, Iterator, List

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler

from .sen12ms import Sen12MSCRDataset


class CachedSen12MSDataset(Dataset):
    """Sen12MS-CR pairs served from a uint8 memmap."""

    # Reuse the original augmentation verbatim so the cached and uncached
    # pipelines produce the same training distribution. Binding happens at
    # class level and must respect how each helper was declared: _augment and
    # _resize are instance methods and need `self`, while the appearance
    # transforms are static and must not receive it.
    _augment = Sen12MSCRDataset._augment
    _resize = Sen12MSCRDataset._resize
    _gaussian_blur = staticmethod(Sen12MSCRDataset._gaussian_blur)
    _channel_jitter = staticmethod(Sen12MSCRDataset._channel_jitter)
    _random_erasing = staticmethod(Sen12MSCRDataset._random_erasing)

    def __init__(
        self,
        cache_dir: str,
        split: str = 'train',
        use_augmentation: bool = None,
        optical_channels: int = 12,
    ):
        self.cache_dir = cache_dir
        self.split = split
        self.optical_channels = optical_channels

        meta_path = os.path.join(cache_dir, f'{split}_meta.json')
        if not os.path.exists(meta_path):
            raise FileNotFoundError(
                f"No cache for split '{split}' in {cache_dir}. "
                f"Run scripts/build_sen12ms_cache.py first."
            )
        with open(meta_path) as f:
            self.meta = json.load(f)

        self.n = self.meta['n']
        self.scale = self.meta.get('scale', 255.0)
        self.use_augmentation = (
            (split == 'train') if use_augmentation is None else use_augmentation
        )

        self._opt_path = os.path.join(cache_dir, f'{split}_optical.u8')
        self._sar_path = os.path.join(cache_dir, f'{split}_sar.u8')
        # Opened lazily so each dataloader worker gets its own handle; a memmap
        # created before fork would be shared and serialize access.
        self._opt = None
        self._sar = None

        self.image_size = self.meta['size']

    def _ensure_open(self):
        if self._opt is None:
            self._opt = np.load(self._opt_path, mmap_mode='r')
            self._sar = np.load(self._sar_path, mmap_mode='r')

    def __len__(self) -> int:
        return self.n

    def _finalize(self, optical: np.ndarray, sar: np.ndarray) -> Dict[str, torch.Tensor]:
        if self.optical_channels == 3 and optical.shape[0] >= 4:
            optical = optical[[3, 2, 1]]
        if self.use_augmentation:
            sar, optical = self._augment(sar, optical)
        return {
            'sar': torch.from_numpy(np.ascontiguousarray(sar, dtype=np.float32)),
            'optical': torch.from_numpy(np.ascontiguousarray(optical, dtype=np.float32)),
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        self._ensure_open()
        optical = np.asarray(self._opt[idx], dtype=np.float32) / self.scale
        sar = np.asarray(self._sar[idx], dtype=np.float32) / self.scale
        return self._finalize(optical, sar)

    def __getitems__(self, indices: List[int]) -> List[Dict[str, torch.Tensor]]:
        """
        Fetch a whole batch, as a single slice when the indices are contiguous.

        This is the difference between one disk seek per batch and one per
        sample. The volume serves random reads at ~100 ms latency, so
        per-sample access caps throughput at roughly 5 samples/s regardless of
        how little data each read moves; a contiguous slice instead streams at
        the device's sequential rate. PyTorch routes batched fetches here
        automatically when the sampler supplies whole batches.
        """
        self._ensure_open()
        arr = np.asarray(indices)

        if arr.size > 1 and np.all(np.diff(arr) == 1):
            lo, hi = int(arr[0]), int(arr[-1]) + 1
            opt_blk = np.asarray(self._opt[lo:hi], dtype=np.float32) / self.scale
            sar_blk = np.asarray(self._sar[lo:hi], dtype=np.float32) / self.scale
        else:
            opt_blk = np.stack(
                [np.asarray(self._opt[i], dtype=np.float32) for i in arr]) / self.scale
            sar_blk = np.stack(
                [np.asarray(self._sar[i], dtype=np.float32) for i in arr]) / self.scale

        return [self._finalize(opt_blk[k], sar_blk[k]) for k in range(len(arr))]


class ContiguousBatchSampler(Sampler[List[int]]):
    """
    Yield each batch as a contiguous run of indices.

    Contiguity is what makes the cache fast: one seek per batch instead of one
    per sample. It costs nothing statistically because the cache was written in
    globally shuffled order, so a contiguous run is already an unbiased random
    sample of the corpus and in-batch negatives stay as diverse as under full
    shuffling.

    Across epochs a random offset shifts which samples group together, and the
    batch order is reshuffled, so the model does not see a fixed partition.
    """

    def __init__(self, n: int, batch_size: int, seed: int = 0,
                 shuffle: bool = True):
        self.n = n
        self.batch_size = batch_size
        self.seed = seed
        self.shuffle = shuffle
        self.epoch = 0

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def _starts(self) -> List[int]:
        b = self.batch_size
        if not self.shuffle:
            return list(range(0, self.n - b + 1, b))

        rng = np.random.RandomState(self.seed + self.epoch)
        offset = int(rng.randint(0, self.n))
        # Two contiguous segments either side of the offset. Splitting this way
        # keeps every batch a single unbroken run: wrapping around the end
        # would make one batch straddle the file and cost an extra seek.
        starts = list(range(offset, self.n - b + 1, b))
        starts += list(range(0, offset - b + 1, b))
        rng.shuffle(starts)
        return starts

    def __len__(self) -> int:
        return len(self._starts())

    def __iter__(self) -> Iterator[List[int]]:
        b = self.batch_size
        for st in self._starts():
            yield list(range(st, st + b))


def create_cached_dataloaders(
    cache_dir: str,
    batch_size: int = 128,
    num_workers: int = 8,
    optical_channels: int = 12,
    splits=('train', 'val'),
    block_size: int = 512,  # retained for config compatibility; unused
    seed: int = 0,
) -> Dict[str, torch.utils.data.DataLoader]:
    """Build loaders over the memmap cache with contiguous batch reads."""
    loaders = {}
    for split in splits:
        ds = CachedSen12MSDataset(
            cache_dir=cache_dir, split=split, optical_channels=optical_channels)
        is_train = split == 'train'
        batch_sampler = ContiguousBatchSampler(
            len(ds), batch_size=batch_size, seed=seed, shuffle=is_train)
        loaders[split] = torch.utils.data.DataLoader(
            ds,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=True,
            persistent_workers=num_workers > 0,
            # A batch expands to ~360 MB once it is float32, so the in-flight
            # queue is workers x prefetch x 360 MB. Keeping this small matters
            # more than deep prefetching: the reads are contiguous, so a
            # shallow queue is already enough to keep the GPU fed.
            prefetch_factor=2 if num_workers > 0 else None,
        )
    return loaders
