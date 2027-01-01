"""
Build a contiguous memmap cache of Sen12MS-CR.

Motivation
----------
Training was disk-bound, not compute-bound: 0% GPU utilization with every
dataloader worker parked in uninterruptible I/O wait. The cause is the file
layout - each sample needs two TIFF opens and decodes, and the volume sustains
only ~170 IOPS at ~100 ms latency, giving ~71 min/epoch.

This script flattens the dataset into two memmap files (one optical, one SAR)
holding the already-resized, already-normalized arrays, so a sample is a single
contiguous read with no decode.

Pre-shuffled write order
------------------------
Samples are written in a globally shuffled order (fixed seed). That matters:
it lets training read *contiguous blocks* - which is what the disk is good at -
while each block is still a uniform random sample of the corpus. Reading
sequentially from a season-ordered cache would instead fill every batch with
one region, starving the contrastive loss of diverse negatives.

Precision
---------
Arrays are stored as uint8 over the [0, 1] normalized range. The quantization
step is ~0.004 reflectance, which is small relative to the band differences the
spectral indices key on, and it is applied identically to every training branch
so ablation comparisons are unaffected. All *evaluation* reads original TIFFs at
full precision, so reported accuracy never touches the quantized path.

Output: <cache-dir>/{split}_optical.u8, {split}_sar.u8, {split}_meta.json
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.sen12ms import Sen12MSCRDataset


def build_split(split, args):
    print(f"\n{'=' * 60}\nBuilding cache for split={split}\n{'=' * 60}", flush=True)

    ds = Sen12MSCRDataset(
        root_dir=args.root,
        split=split,
        image_size=args.size,
        optical_channels=args.optical_channels,
        season=args.season,
        use_augmentation=False,   # cache pre-augmentation; transforms stay online
    )
    n = len(ds)
    print(f"  {n} samples")

    # Global shuffle of the write order, so contiguous reads are random samples
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(n)
    ds.samples = [ds.samples[i] for i in perm]

    opt_shape = (n, args.optical_channels, args.size, args.size)
    sar_shape = (n, 2, args.size, args.size)

    opt_path = os.path.join(args.cache_dir, f'{split}_optical.u8')
    sar_path = os.path.join(args.cache_dir, f'{split}_sar.u8')

    opt_mm = np.lib.format.open_memmap(opt_path, mode='w+', dtype=np.uint8, shape=opt_shape)
    sar_mm = np.lib.format.open_memmap(sar_path, mode='w+', dtype=np.uint8, shape=sar_shape)

    loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=False,
    )

    written = 0
    start = time.time()
    for batch in loader:
        opt = batch['optical'].numpy()
        sar = batch['sar'].numpy()
        b = opt.shape[0]

        # Inputs are already clipped to [0, 1] by the loaders
        opt_mm[written:written + b] = np.clip(opt * 255.0 + 0.5, 0, 255).astype(np.uint8)
        sar_mm[written:written + b] = np.clip(sar * 255.0 + 0.5, 0, 255).astype(np.uint8)
        written += b

        if written % (args.batch_size * 20) == 0:
            el = time.time() - start
            rate = written / el
            eta = (n - written) / rate / 60
            gb = (written * (args.optical_channels + 2) * args.size ** 2) / 1e9
            print(f"    {written}/{n} ({gb:.1f} GB, {rate:.0f} samp/s, "
                  f"ETA {eta:.0f} min)", flush=True)

    opt_mm.flush()
    sar_mm.flush()
    del opt_mm, sar_mm

    meta = {
        'split': split,
        'n': int(n),
        'optical_shape': list(opt_shape),
        'sar_shape': list(sar_shape),
        'size': args.size,
        'optical_channels': args.optical_channels,
        'season': args.season,
        'dtype': 'uint8',
        'scale': 255.0,
        'shuffled': True,
        'seed': args.seed,
        'elapsed_min': (time.time() - start) / 60,
    }
    with open(os.path.join(args.cache_dir, f'{split}_meta.json'), 'w') as f:
        json.dump(meta, f, indent=2)

    size_gb = (os.path.getsize(opt_path) + os.path.getsize(sar_path)) / 1e9
    print(f"  done: {written} samples, {size_gb:.1f} GB, "
          f"{meta['elapsed_min']:.1f} min")
    return meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='data/sen12ms_cr')
    ap.add_argument('--cache-dir', default='data/sen12ms_cache')
    ap.add_argument('--splits', default='train,val')
    ap.add_argument('--size', type=int, default=224)
    ap.add_argument('--optical-channels', type=int, default=12)
    ap.add_argument('--season', default='all')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--num-workers', type=int, default=12)
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.cache_dir, exist_ok=True)
    metas = {}
    for split in args.splits.split(','):
        metas[split] = build_split(split.strip(), args)

    print("\n=== cache complete ===")
    for split, m in metas.items():
        print(f"  {split}: {m['n']} samples in {m['elapsed_min']:.1f} min")


if __name__ == '__main__':
    main()
