"""
Cache clear and genuinely cloudy BigEarthNet patches for a labelled real-cloud test.

BigEarthNet v1.0 publishes a list of 9,280 patches affected by cloud or cloud
shadow. They are excluded from the official splits but keep their CORINE labels,
so they give task accuracy on real cloud with no compositing.

Sets (fixed seed, tensors stored at 120x120, preprocessing as in
BigEarthNetPairedDataset, resampling as in torchgeo):
  train        clear patches from the official train split (probe fitting)
  test_clear   clear patches from the official test split
  test_cloudy  patches from the cloud/shadow list
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling

sys.path.insert(0, str(Path(__file__).parent.parent))
from torchgeo.datasets import BigEarthNet as TG

ROOT = Path('data/bigearthnet')
S1, S2 = ROOT / 'BigEarthNet-S1-v1.0', ROOT / 'BigEarthNet-v1.0'
B2 = ['B01', 'B02', 'B03', 'B04', 'B05', 'B06', 'B07', 'B08', 'B8A', 'B09', 'B11', 'B12']
C43 = {c: i for i, c in enumerate(TG.class_sets[43])}


def band(path):
    with rasterio.open(path) as d:
        return d.read(1, out_shape=(120, 120), out_dtype='int32' if 'B' in path.stem[-3:]
                      else 'float32', resampling=Resampling.bilinear)


def load(pair):
    s2, s1 = pair
    try:
        meta = json.load(open(S2 / s2 / f'{s2}_labels_metadata.json'))
        y = np.zeros(19, np.uint8)
        for lab in meta['labels']:
            j = TG.label_converter.get(C43[lab])
            if j is not None:
                y[j] = 1
        if y.sum() == 0:
            return None
        o = np.stack([band(S2 / s2 / f'{s2}_{b}.tif') for b in B2])
        # torchgeo reads SAR as int32 too; repeat that so features match the
        # cross-region experiment.
        s = np.stack([band(S1 / s1 / f'{s1}_{p}.tif') for p in ('VV', 'VH')])
        s = np.trunc(s)
        o = np.clip(o / 10000.0, 0, 1).astype(np.float16)
        s = ((np.clip(s, -25, 0) + 25) / 25).astype(np.float16)
        tile = re.search(r'_T(\d\d[A-Z]{3})_', meta['tile_source']).group(1)
        return o, s, y, s2, tile
    except Exception as e:
        return f'{s2}: {e!r}'


def s1_index():
    """(tile, row, col) -> S1 folders. Ambiguous cells are resolved by JSON."""
    idx = defaultdict(list)
    for n in os.listdir(S1):
        p = n.split('_')
        if len(p) == 8:
            idx[(p[5], p[6], p[7])].append(n)
    return idx


def match_s1(s2, idx):
    try:
        meta = json.load(open(S2 / s2 / f'{s2}_labels_metadata.json'))
        tile = re.search(r'_T(\d\d[A-Z]{3})_', meta['tile_source']).group(1)
        r, c = s2.split('_')[-2:]
        for n in idx.get((tile, r, c), []):
            j = json.load(open(S1 / n / f'{n}_labels_metadata.json'))
            if j.get('corresponding_s2_patch') == s2:
                return s2, n
    except Exception:
        pass
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--n-train', type=int, default=6000)
    ap.add_argument('--n-clear', type=int, default=3000)
    ap.add_argument('--n-cloudy', type=int, default=4000)
    ap.add_argument('--threads', type=int, default=64)
    ap.add_argument('--out', default='experiments/ben_cloudy_cache')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ex = ThreadPoolExecutor(a.threads)
    rng = random.Random(0)

    lists = {}
    for name, split, n in (('train', 'train', a.n_train), ('test_clear', 'test', a.n_clear)):
        rows = list(csv.reader(open(ROOT / f'bigearthnet-{split}.csv')))
        rng.shuffle(rows)
        # Skip pairs whose S1 folder was not extracted.
        keep = []
        for r in rows:
            if (S1 / r[1]).is_dir() and (S2 / r[0]).is_dir():
                keep.append(tuple(r[:2]))
            if len(keep) == n:
                break
        lists[name] = keep
    print({k: len(v) for k, v in lists.items()}, flush=True)

    idx = s1_index()
    print('S1 folders on disk:', sum(map(len, idx.values())), flush=True)
    cl = [l.strip() for l in open('data/bigearthnet_lists/patches_with_cloud_and_shadow.csv') if l.strip()]
    rng.shuffle(cl)
    pairs, i = [], 0
    while len(pairs) < a.n_cloudy and i < len(cl):
        pairs += [m for m in ex.map(lambda s: match_s1(s, idx), cl[i:i + 512]) if m]
        i += 512
        print(f'  cloudy matched {len(pairs)} of {min(i, len(cl))} tried', flush=True)
    lists['test_cloudy'] = pairs[:a.n_cloudy]

    for name in ('test_cloudy', 'test_clear', 'train'):
        t, got, bad = time.time(), [], []
        for j, r in enumerate(ex.map(load, lists[name])):
            (got if isinstance(r, tuple) else bad).append(r)
            if (j + 1) % 500 == 0:
                print(f'  {name} {j + 1}/{len(lists[name])} {time.time() - t:.0f}s', flush=True)
        errs = [b for b in bad if b]
        print(f'{name}: kept {len(got)}, no 19-class label {len(bad) - len(errs)}, '
              f'errors {len(errs)} {errs[:2]}', flush=True)
        np.savez(f'{a.out}/{name}.npz', o=np.stack([g[0] for g in got]),
                 s=np.stack([g[1] for g in got]), y=np.stack([g[2] for g in got]),
                 name=np.array([g[3] for g in got]), tile=np.array([g[4] for g in got]))
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
