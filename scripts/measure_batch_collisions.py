#!/usr/bin/env python
"""
Measure how often a training batch actually contains a false negative.

The claim PASA rests on is that in-batch negatives are frequently not
negatives. It is tempting to argue this from a round number: with 175 regions
of interest, two patches collide about 1/175 of the time. That argument is both
unmeasured and wrong in a predictable direction. Regions contain very different
numbers of patches, and the collision probability for a uniformly drawn pair is
\\sum_i p_i^2 where p_i is region i's share of the corpus. By Jensen's
inequality that is at least 1/175, with equality only if every region were the
same size. So the reciprocal-of-count argument understates the true rate.

Rather than estimate, we reconstruct the exact ordering of the deployed cache.
The cache is written in a globally shuffled order produced by a fixed seed
recorded in its metadata, and training reads contiguous slices of it, so
replaying that permutation over the dataset's region labels reproduces the
batches the model actually saw. No image data is touched.

Reported per batch:

same-region       fraction of off-diagonal pairs from the same ROI. Patches from
                  one ROI are usually the same land cover and are sometimes
                  spatially adjacent, so this is a defensible lower bound on the
                  false-negative rate.

same-ROI-season   the same, additionally requiring the same season, which is the
                  stricter notion of "the same place under the same conditions".

The region-sorted ordering is reported alongside as the upper extreme, showing
what a sampler that does manufacture false negatives would look like.
"""

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.sen12ms import Sen12MSCRDataset


def pair_rate(keys, batch_size, n_batches=None):
    """Fraction of off-diagonal pairs within a batch that share a key."""
    n = len(keys)
    nb = n // batch_size if n_batches is None else min(n_batches, n // batch_size)
    rates = []
    for b in range(nb):
        chunk = keys[b * batch_size:(b + 1) * batch_size]
        counts = Counter(chunk)
        # Ordered same-key pairs, excluding the diagonal.
        same = sum(c * (c - 1) for c in counts.values())
        rates.append(same / (batch_size * (batch_size - 1)))
    return float(np.mean(rates)), float(np.std(rates)), nb


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='data/sen12ms_cr')
    ap.add_argument('--cache-dir', default='data/sen12ms_cache')
    ap.add_argument('--split', default='train')
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--out',
                    default='experiments/icvgip_results/batch_collisions.json')
    args = ap.parse_args()

    meta_path = os.path.join(args.cache_dir, f'{args.split}_meta.json')
    meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
    seed = meta.get('seed', 42)
    shuffled = meta.get('shuffled', True)
    print(f"cache metadata: shuffled={shuffled}, seed={seed}")

    ds = Sen12MSCRDataset(
        root_dir=args.root, split=args.split, image_size=224,
        optical_channels=12, season='all', use_augmentation=False)
    n = len(ds.samples)
    print(f"{n} samples in split '{args.split}'")

    if meta.get('n') not in (None, n):
        print(f"  warning: cache holds {meta['n']} samples, dataset lists {n}; "
              f"the reconstruction may not match the deployed order")

    roi = np.array([str(s['roi_id']) for s in ds.samples])
    roi_season = np.array([f"{s.get('season', '')}/{s['roi_id']}"
                           for s in ds.samples])

    n_roi = len(set(roi.tolist()))
    n_rs = len(set(roi_season.tolist()))
    sizes = np.array(list(Counter(roi_season.tolist()).values()), dtype=np.float64)
    p = sizes / sizes.sum()
    analytic = float((p ** 2).sum())
    print(f"{n_roi} distinct ROIs, {n_rs} ROI-season groups")
    print(f"  uniform-count approximation 1/{n_rs} = {1 / n_rs:.5f}")
    print(f"  size-aware expectation  sum p_i^2 = {analytic:.5f}  "
          f"({analytic * n_rs:.2f}x the uniform figure)")

    # Replay the deployed write order.
    perm = np.random.RandomState(seed).permutation(n)
    results = {
        'n_samples': int(n), 'n_rois': int(n_roi),
        'n_roi_season_groups': int(n_rs), 'batch_size': args.batch_size,
        'seed': int(seed),
        'uniform_approximation': float(1 / n_rs),
        'size_aware_expectation': analytic,
        'orderings': {},
    }

    for name, order in (('shuffled_deployed', perm),
                        ('region_sorted', np.argsort(roi_season, kind='stable'))):
        row = {}
        for label, keys in (('same_roi', roi[order]),
                            ('same_roi_season', roi_season[order])):
            m, sd, nb = pair_rate(list(keys), args.batch_size)
            row[label] = {'mean': m, 'std': sd, 'batches': nb}
        results['orderings'][name] = row
        print(f"\n{name}:")
        for label in ('same_roi', 'same_roi_season'):
            r = row[label]
            print(f"  {label:16s} {100 * r['mean']:6.2f}%  "
                  f"(sd {100 * r['std']:.2f}, {r['batches']} batches)")

    dep = results['orderings']['shuffled_deployed']['same_roi_season']['mean']
    srt = results['orderings']['region_sorted']['same_roi_season']['mean']
    print(f"\nregion-coherent batches raise the false-negative rate "
          f"{srt / max(dep, 1e-9):.0f}x, from {100 * dep:.2f}% to {100 * srt:.2f}%")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == '__main__':
    main()
