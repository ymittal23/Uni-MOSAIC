#!/usr/bin/env python
"""
Does the fusion gate respond to optical degradation?

The gate is this architecture's interpretability claim: as cloud thickens, the
optical weight should fall and the SAR weight rise. The cloud sweep found it
flat, and training directly against continuous cloud moved it by less than
0.001. Both of those are aggregate numbers, so this script measures the thing
itself: the gate as a function of cloud coverage, on identical scenes.

Real cloud alpha and radiance from the bank are composited onto held-out scenes
at increasing coverage. Each coverage bin sees the same scenes, so any movement
in the gate is caused by the cloud and not by scene composition.

Two reference points bracket the curve:

missing   optical replaced by the learned [MISSING_OPT] embedding. This is the
          only degradation modality dropout ever showed the model, so it is the
          strongest response the gate could have learned to produce.

sar-free  optical intact. The clear-sky operating point.

A curve that stays flat from clear sky to total overcast means the gate carries
no information about optical quality, and any interpretation of its value as
"how much the model trusts optical" is unsupported.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.sen12ms_cached import create_cached_dataloaders
from src.eval.features import load_model_for_eval


class Bank:
    """Cloud fields grouped into coverage bins."""

    def __init__(self, path, device, split='all'):
        d = np.load(path)
        alpha, rad, cov = d['alpha'], d['radiance'], d['coverage']
        if split != 'all':
            order = np.argsort(cov)
            take = order[0::2] if split == 'train' else order[1::2]
            alpha, rad, cov = alpha[take], rad[take], cov[take]
        self.alpha = torch.from_numpy(alpha.astype(np.float32)).to(device)
        self.rad = torch.from_numpy(rad.astype(np.float32)).to(device)
        self.cov = cov
        self.device = device

    def bin_indices(self, lo, hi):
        return np.where((self.cov >= lo) & (self.cov < hi))[0]

    def composite(self, optical, idx, rng):
        """Overlay randomly chosen fields from `idx` onto every sample."""
        pick = torch.from_numpy(rng.choice(idx, size=optical.shape[0])).to(self.device)
        a = self.alpha[pick].unsqueeze(1)
        r = self.rad[pick]
        if a.shape[-1] != optical.shape[-1]:
            a = F.interpolate(a, size=optical.shape[-2:], mode='bilinear',
                              align_corners=False)
            r = F.interpolate(r, size=optical.shape[-2:], mode='bilinear',
                              align_corners=False)
        return (a * r + (1 - a) * optical).clamp(0, 1)


@torch.no_grad()
def gate_of(model, sar, optical, missing=False):
    opt_tok = (model.missing_optical.expand_as(model.optical_encoder(optical))
               if missing else model.optical_encoder(optical))
    sar_tok = model.sar_encoder(sar)
    _, gate = model.fusion(opt_tok, sar_tok)
    return gate[:, 0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoints', nargs='+',
                    default=['experiments/uni_full/checkpoints/best_bnfix.pt'])
    ap.add_argument('--labels', nargs='+', default=None)
    ap.add_argument('--bank', default='experiments/cloud_bank/cloud_bank.npz')
    ap.add_argument('--bank-split', default='eval',
                    choices=('all', 'train', 'eval'))
    ap.add_argument('--cache-dir', default='data/sen12ms_cache')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--n-batches', type=int, default=6)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out',
                    default='experiments/icvgip_results/gate_response.json')
    args = ap.parse_args()

    labels = args.labels or [os.path.basename(os.path.dirname(
        os.path.dirname(c))) for c in args.checkpoints]

    bank = Bank(args.bank, args.device, args.bank_split)
    loaders = create_cached_dataloaders(
        cache_dir=args.cache_dir, batch_size=args.batch_size,
        num_workers=2, splits=('val',))
    batches = []
    it = iter(loaders['val'])
    for _ in range(args.n_batches):
        b = next(it)
        batches.append((b['sar'].to(args.device), b['optical'].to(args.device)))

    edges = [(0.0, 0.001), (0.001, 0.15), (0.15, 0.35), (0.35, 0.55),
             (0.55, 0.75), (0.75, 0.95), (0.95, 1.01)]

    results = {}
    for ckpt, label in zip(args.checkpoints, labels):
        wrapper, _ = load_model_for_eval(ckpt, device=args.device)
        model = wrapper.model
        model.eval()
        rng = np.random.RandomState(0)

        curve = []
        for lo, hi in edges:
            idx = bank.bin_indices(lo, hi)
            vals = []
            for sar, optical in batches:
                if lo <= 0.001:
                    g = gate_of(model, sar, optical)
                elif len(idx) == 0:
                    continue
                else:
                    g = gate_of(model, sar,
                                bank.composite(optical, idx, rng))
                vals.append(g.mean().item())
            if vals:
                curve.append({'coverage_lo': lo, 'coverage_hi': hi,
                              'n_fields': int(len(idx)),
                              'gate_optical': float(np.mean(vals))})

        miss = float(np.mean([gate_of(model, s, o, missing=True).mean().item()
                              for s, o in batches]))
        results[label] = {'checkpoint': ckpt, 'curve': curve,
                          'gate_missing_optical': miss}

        print(f"\n=== {label} ===")
        print(f"  {'coverage':>14}  {'gate_opt':>9}  fields")
        for row in curve:
            print(f"  {row['coverage_lo']:.2f}-{row['coverage_hi']:.2f}"
                  f"   {row['gate_optical']:9.4f}  {row['n_fields']:>4}")
        print(f"  optical absent (learned token)  {miss:.4f}")
        clear = curve[0]['gate_optical']
        heavy = curve[-1]['gate_optical']
        print(f"  swing clear -> overcast: {clear:.4f} -> {heavy:.4f} "
              f"({heavy - clear:+.4f})")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == '__main__':
    main()
