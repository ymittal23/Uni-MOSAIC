#!/usr/bin/env python
"""
Does PASA improve transfer to unseen regions?

Why this exists
---------------
PASA aligns representations by physiographic similarity computed from spectral
indices. Those indices are physical quantities, so the motivating claim is that
keying on them rather than on region-specific appearance should transfer better
to geography the model has not seen.

Our EuroSAT evaluation cannot test that claim, for three independent reasons.
EuroSAT is Central Europe only, so there is no region shift to generalize
across; it saturates near 95.6%, so an effect of a few tenths of a point sits
under the noise floor of a 4050-sample test set; and its train and test splits
are drawn from the same scenes, making them the same geography by construction.
A cross-region method is structurally invisible there.

BigEarthNet supports the test properly. Sentinel-1 filenames carry MGRS tile
identifiers, which are real ~110 km geographic cells, and the paired subset
spans zones 29-36: Iberia and Ireland on the Atlantic, the Benelux, Alps and
Balkans in the centre, and the Baltics and boreal Finland to the north. Note
that BigEarthNet's own official split shares every tile between train and test,
so the standard protocol does not test region transfer either; the tile-disjoint
grouping has to be constructed.

Design
------
A linear probe is trained on features from the central group only, then
evaluated on held-out patches from the central group (in-region) and on the
Atlantic and Nordic groups (cross-region). The probe never sees a cross-region
tile. The quantity of interest is not absolute mAP but the in-region to
cross-region *drop*: the claim predicts a smaller drop for the model trained
with PASA. Reporting the drop rather than the level is what makes the comparison
meaningful, because the two checkpoints differ slightly in absolute quality for
reasons unrelated to geography.

Confound we cannot remove
-------------------------
Land cover priors genuinely differ between boreal Finland and Iberia, so part of
any drop is label-distribution shift rather than failure to generalize. Both
checkpoints face the identical shift, so the comparison between them remains
valid, but the absolute drop should not be read as a pure generalization gap. We
restrict scoring to classes with support in both the probe-training set and the
evaluation group, and report how many classes survive that filter.
"""

import argparse
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.metrics import average_precision_score

from src.data.bigearthnet_paired import BigEarthNetPairedDataset
from src.eval.features import extract_paired_features, load_model_for_eval

# MGRS zone + latitude band -> coarse region. Grouped by climate rather than by
# zone number so that "cross-region" means a real physiographic shift and not
# merely a different cell of the same landscape.
GROUPS = {
    'atlantic': ('29S', '29U'),            # Portugal, NW Spain, Ireland
    'central':  ('31U', '32T', '33T', '33U', '34T', '34U'),  # Benelux, Alps, Balkans
    'nordic':   ('34V', '34W', '35U', '35V', '35W', '36V'),  # Baltics, Finland
}
TILE_TO_GROUP = {p: g for g, ps in GROUPS.items() for p in ps}


def tile_of(s1_path):
    """MGRS tile from an S1 folder name, e.g. ..._20170717T064605_29UPA_28_88."""
    return os.path.basename(s1_path).split('_')[5]


def group_indices(split, max_per_group=None, seed=0):
    """Dataset positions for each region group, plus an inventory."""
    ds = BigEarthNetPairedDataset(split=split)
    by_group = defaultdict(list)
    tiles = Counter()
    for pos, real in enumerate(ds.valid_indices):
        tile = tile_of(ds.dataset.folders[real]['s1'])
        g = TILE_TO_GROUP.get(tile[:3])
        tiles[tile[:3]] += 1
        if g is not None:
            by_group[g].append(pos)

    rng = np.random.RandomState(seed)
    for g in by_group:
        idx = np.array(by_group[g])
        rng.shuffle(idx)
        if max_per_group:
            idx = idx[:max_per_group]
        by_group[g] = idx
    return ds, by_group, tiles


def features_for(wrapper, ds, positions, batch_size, workers, device, cache):
    if cache and os.path.exists(cache):
        d = np.load(cache)
        return d['f'], d['y']
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(ds, positions.tolist()),
        batch_size=batch_size, shuffle=False, num_workers=workers, pin_memory=True)
    f, y = extract_paired_features(
        wrapper, loader, modality='both', representation='auto',
        device=device, progress_every=0)
    if cache:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        np.savez(cache, f=f, y=y)
    return f, y


def train_probe(f_tr, y_tr, device, seed=0, epochs=120, lr=1e-3, wd=1e-4):
    """
    Multi-label linear probe. Standardization is fit on train only.

    The seed matters more than one would expect. Probe initialization and batch
    order alone move the resulting mAP by a few tenths of a point, which is the
    same size as the differences between the checkpoints under comparison. Any
    single-seed comparison here is therefore uninterpretable, so callers average
    over seeds and we report the spread alongside the mean.
    """
    torch.manual_seed(seed)
    mu, sd = f_tr.mean(0, keepdims=True), f_tr.std(0, keepdims=True) + 1e-6
    x = torch.from_numpy((f_tr - mu) / sd).float().to(device)
    t = torch.from_numpy(y_tr).float().to(device)

    head = nn.Linear(x.shape[1], t.shape[1]).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    lossf = nn.BCEWithLogitsLoss()
    n = x.shape[0]
    bs = 4096
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, bs):
            b = perm[i:i + bs]
            opt.zero_grad()
            lossf(head(x[b]), t[b]).backward()
            opt.step()
    return head, mu, sd


@torch.no_grad()
def probe_map(head, mu, sd, f, y, train_support, device):
    x = torch.from_numpy((f - mu) / sd).float().to(device)
    s = head(x).sigmoid().cpu().numpy()
    # A class with no positives in the evaluation group has undefined AP, and a
    # class the probe never saw positives for cannot be judged either.
    keep = [c for c in range(y.shape[1])
            if y[:, c].sum() > 0 and train_support[c] > 0]
    ap = average_precision_score(y[:, keep], s[:, keep], average=None)
    return float(np.mean(ap)), len(keep)


def main():
    ap_ = argparse.ArgumentParser()
    ap_.add_argument('--checkpoints', nargs='+', default=[
        'experiments/uni_full/checkpoints/best.pt',
        'experiments/uni_no_pasa/checkpoints/best.pt'])
    ap_.add_argument('--labels', nargs='+', default=['with_pasa', 'without_pasa'])
    ap_.add_argument('--n-train', type=int, default=30000)
    ap_.add_argument('--n-eval', type=int, default=8000)
    ap_.add_argument('--batch-size', type=int, default=96)
    ap_.add_argument('--num-workers', type=int, default=10)
    ap_.add_argument('--n-seeds', type=int, default=5,
                     help='Probe trainings per checkpoint. Seed-to-seed spread '
                          'is comparable to the between-model differences, so a '
                          'single seed cannot support a comparison.')
    ap_.add_argument('--train-group', default='central', choices=tuple(GROUPS),
                     help='Region the probe is fitted on. Training outward from a '
                          'different group tests whether the transfer gap is a '
                          'property of geography or of one convenient source '
                          'region.')
    ap_.add_argument('--device', default='cuda')
    ap_.add_argument('--cache-dir', default='experiments/ben_features')
    ap_.add_argument('--out', default='experiments/icvgip_results/ben_cross_region.json')
    args = ap_.parse_args()

    print("building tile inventory (train split)", flush=True)
    ds_tr, grp_tr, tiles_tr = group_indices('train', args.n_train)
    print("building tile inventory (test split)", flush=True)
    ds_te, grp_te, tiles_te = group_indices('test', args.n_eval)

    print("\nMGRS zone-band inventory (train / test paired patches):")
    for k in sorted(set(tiles_tr) | set(tiles_te)):
        g = TILE_TO_GROUP.get(k, '-')
        print(f"  {k}  {g:>9}  {tiles_tr.get(k, 0):>7} / {tiles_te.get(k, 0):>7}")
    print("\nselected per group:")
    for g in GROUPS:
        print(f"  {g:>9}  train {len(grp_tr.get(g, [])):>6}  eval {len(grp_te.get(g, [])):>6}")

    train_group = args.train_group
    cross_groups = [g for g in GROUPS if g != train_group]
    if train_group not in grp_tr or len(grp_tr[train_group]) == 0:
        print(f"no {train_group}-group training data; aborting", file=sys.stderr)
        sys.exit(1)
    print(f"\nprobe fitted on '{train_group}', held out: "
          f"{', '.join(cross_groups)}")

    results = {}
    for ckpt, label in zip(args.checkpoints, args.labels):
        print(f"\n=== {label}  ({ckpt}) ===", flush=True)
        wrapper, _ = load_model_for_eval(ckpt, device=args.device)
        stem = os.path.basename(os.path.dirname(os.path.dirname(ckpt)))

        f_tr, y_tr = features_for(
            wrapper, ds_tr, grp_tr[train_group], args.batch_size,
            args.num_workers, args.device,
            os.path.join(args.cache_dir, f'{stem}_train_{train_group}.npz'))
        if not np.isfinite(f_tr).all():
            print("  non-finite features; checkpoint likely needs BN repair",
                  file=sys.stderr)
            sys.exit(1)
        print(f"  probe train: {f_tr.shape}", flush=True)

        support = y_tr.sum(0)

        # Evaluation features are loaded once and scored under every probe seed,
        # so the seeds differ only in the probe and not in what it sees.
        eval_sets = {}
        for g in GROUPS:
            if g not in grp_te or len(grp_te[g]) == 0:
                continue
            eval_sets[g] = features_for(
                wrapper, ds_te, grp_te[g], args.batch_size, args.num_workers,
                args.device, os.path.join(args.cache_dir, f'{stem}_test_{g}.npz'))

        per_seed = {g: [] for g in eval_sets}
        drops = []
        for seed in range(args.n_seeds):
            head, mu, sd = train_probe(f_tr, y_tr, args.device, seed=seed)
            vals = {}
            for g, (f_e, y_e) in eval_sets.items():
                m, nc = probe_map(head, mu, sd, f_e, y_e, support, args.device)
                per_seed[g].append(m)
                vals[g] = m
            cross = [vals[g] for g in cross_groups if g in vals]
            if train_group in vals and cross:
                drops.append((vals[train_group] - np.mean(cross)) * 100)

        row = {}
        for g, ms in per_seed.items():
            row[g] = {'map': float(np.mean(ms)), 'map_std': float(np.std(ms)),
                      'n': int(len(eval_sets[g][0])), 'seeds': args.n_seeds}
            kind = 'in-region' if g == train_group else 'cross-region'
            print(f"  {g:>9} ({kind:>12}): mAP={100 * np.mean(ms):.2f} "
                  f"+/- {100 * np.std(ms):.2f}  n={len(eval_sets[g][0])}",
                  flush=True)
        row['drop_mean'] = float(np.mean(drops))
        row['drop_std'] = float(np.std(drops))
        print(f"  {'drop':>9} {' ' * 14}: {np.mean(drops):.2f} "
              f"+/- {np.std(drops):.2f}", flush=True)
        results[label] = row

    print("\n" + "=" * 72)
    order = [train_group] + cross_groups
    print(f"{'model':>14}" + ''.join(f"{g:>14}" for g in order) + f"{'drop':>14}")
    for label, row in results.items():
        cells = ''.join(
            f"{100 * row[g]['map']:>9.2f}+-{100 * row[g]['map_std']:<3.2f}"
            if g in row else f"{'-':>14}"
            for g in order)
        print(f"{label:>14}{cells}"
              f"{row['drop_mean']:>9.2f}+-{row['drop_std']:<3.2f}")

    # Whether any difference between models survives probe noise is the only
    # question worth answering, so state it in those terms rather than quoting a
    # difference that may be smaller than the seed-to-seed spread.
    spread = max(r['drop_std'] for r in results.values())
    drops = {l: r['drop_mean'] for l, r in results.items()}
    span = max(drops.values()) - min(drops.values())
    print(f"\nspread across models: {span:.2f} points; "
          f"largest seed-to-seed std: {spread:.2f} points")
    if span <= 2 * spread:
        print("=> differences between models are within probe noise; "
              "no variant transfers measurably better")
    else:
        best = min(drops, key=drops.get)
        print(f"=> {best} has the smallest drop by a margin exceeding probe noise")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump({'groups': {k: list(v) for k, v in GROUPS.items()},
                   'train_group': train_group, 'n_seeds': args.n_seeds,
                   'results': results}, f, indent=2)
    print(f"wrote {args.out}")


if __name__ == '__main__':
    main()
