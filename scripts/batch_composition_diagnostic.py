#!/usr/bin/env python
"""
Measure the false-negative rate that a batch sampler actually induces.

PASA corrects contrastive targets for negatives that should not be negatives.
Whether that correction has anything to do depends entirely on how batches are
drawn, so this script measures it rather than assuming it.

For each cache we form the same contiguous batches the trainer would read and
report two quantities per batch:

  same-region rate   fraction of negative pairs drawn from the same region of
                     interest. This is an unambiguous lower bound on the false
                     negative rate: two patches from one region are usually the
                     same land cover, and are sometimes spatially adjacent.

  physiographic      fraction of negative pairs whose physiographic profiles
  near-duplicates    are more similar than a threshold. This is the quantity
                     PASA actually keys on, computed with the same code path
                     the loss uses, so it reflects what the soft target sees.

Reporting these side by side for the region-sorted and shuffled caches shows
whether a null result for PASA reflects a weak method or a sampler that left it
nothing to correct.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.losses.miacl import PASALoss


def analyze(cache_dir, split, batch_size, n_batches, threshold, device):
    meta = json.load(open(os.path.join(cache_dir, f'{split}_meta.json')))
    n = meta['n']
    scale = meta.get('scale', 255.0)

    opt = np.load(os.path.join(cache_dir, f'{split}_optical.u8'), mmap_mode='r')

    region_path = os.path.join(cache_dir, f'{split}_regions.npy')
    regions = np.load(region_path) if os.path.exists(region_path) else None

    pasa = PASALoss().to(device)

    n_batches = min(n_batches, n // batch_size)
    # Spread the sampled batches across the whole cache rather than taking the
    # first few, which in a region-sorted cache would all come from one region.
    starts = np.linspace(0, n - batch_size, n_batches).astype(int)

    same_region, phys_dup, phys_mean = [], [], []

    for st in starts:
        sl = slice(st, st + batch_size)
        b = batch_size
        off_diag = b * (b - 1)

        if regions is not None:
            r = regions[sl]
            eq = (r[:, None] == r[None, :])
            np.fill_diagonal(eq, False)
            same_region.append(eq.sum() / off_diag)

        x = torch.from_numpy(
            np.asarray(opt[sl], dtype=np.float32) / scale).to(device)
        with torch.no_grad():
            prof = pasa.compute_physical_profile(x)
            prof = torch.nn.functional.normalize(prof, p=2, dim=-1)
            sim = (prof @ prof.T).cpu().numpy()
        np.fill_diagonal(sim, -np.inf)
        finite = sim[np.isfinite(sim)]
        phys_dup.append(float((finite > threshold).sum()) / off_diag)
        phys_mean.append(float(finite.mean()))

    out = {
        'cache_dir': cache_dir,
        'order': meta.get('order', 'shuffled'),
        'n': n,
        'n_regions': meta.get('n_regions'),
        'batch_size': batch_size,
        'batches_sampled': int(n_batches),
        'threshold': threshold,
        'phys_near_duplicate_rate': float(np.mean(phys_dup)),
        'phys_similarity_mean': float(np.mean(phys_mean)),
    }
    if same_region:
        out['same_region_rate'] = float(np.mean(same_region))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--caches', nargs='+',
                    default=['data/sen12ms_cache_roi', 'data/sen12ms_cache_div'])
    ap.add_argument('--split', default='train')
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--n-batches', type=int, default=40)
    ap.add_argument('--threshold', type=float, default=0.9,
                    help='cosine similarity above which two profiles count as '
                         'physiographic near-duplicates')
    ap.add_argument('--out', default='experiments/icvgip_results/batch_composition.json')
    args = ap.parse_args()

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    results = []
    for c in args.caches:
        if not os.path.exists(os.path.join(c, f'{args.split}_meta.json')):
            print(f"[skip] {c}: no cache")
            continue
        r = analyze(c, args.split, args.batch_size, args.n_batches,
                    args.threshold, device)
        results.append(r)
        print(f"\n=== {c} (order={r['order']}) ===")
        if 'same_region_rate' in r:
            print(f"  same-region negatives:      {100 * r['same_region_rate']:.2f}%")
        print(f"  physiographic near-dupes:   {100 * r['phys_near_duplicate_rate']:.2f}%")
        print(f"  mean profile similarity:    {r['phys_similarity_mean']:+.4f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'results': results}, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == '__main__':
    main()
