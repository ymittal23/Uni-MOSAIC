"""
Matched-protocol comparison against CROMA.

CROMA is the closest published competitor to Uni-MOSAIC: a SAR-optical
foundation model that also accepts optical-only, SAR-only or paired input.
Published CROMA numbers cannot be placed beside ours directly, because they come
from a different corpus, resolution and probe. This script instead runs the
released CROMA weights through *our* protocol: the same paired EuroSAT split,
the same frozen-encoder feature extraction and the same cosine kNN.

Two details keep the comparison honest rather than merely convenient.

Normalization. CROMA was trained on inputs normalized by the 2-sigma per-channel
rule it inherits from SatMAE and SeCo, which is not the scaling our own loader
applies. Feeding CROMA our scaling would understate it, so we score it under
both and report the better. Statistics are estimated on the train split only.

Single-modality inputs. The torchgeo forward builds the joint encoding whenever
the checkpoint carries both modalities, so it raises on optical-only or SAR-only
calls. We therefore call the modality encoders directly, which is what CROMA's
own reference code does for unimodal features.

Output: experiments/icvgip_results/croma_baseline.json
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.eurosat_paired import EuroSATPairedDataset
from src.eval.features import extract_paired_features
from src.eval.probes import evaluate_features


class ChannelNorm:
    """CROMA's 2-sigma per-channel rule, with statistics fixed on train."""

    def __init__(self, mean, std):
        self.lo = (mean - 2 * std).view(1, -1, 1, 1)
        self.hi = (mean + 2 * std).view(1, -1, 1, 1)

    def to(self, device):
        self.lo, self.hi = self.lo.to(device), self.hi.to(device)
        return self

    def __call__(self, x):
        return ((x - self.lo) / (self.hi - self.lo + 1e-8)).clamp(0.0, 1.0)


def channel_stats(loader, key, n_batches=40):
    """Per-channel mean and std over the train split."""
    tot = sq = cnt = None
    for i, batch in enumerate(loader):
        if i >= n_batches:
            break
        x = batch[key].float()
        s = x.sum(dim=(0, 2, 3))
        s2 = (x ** 2).sum(dim=(0, 2, 3))
        n = x.shape[0] * x.shape[2] * x.shape[3]
        tot = s if tot is None else tot + s
        sq = s2 if sq is None else sq + s2
        cnt = n if cnt is None else cnt + n
    mean = tot / cnt
    var = (sq / cnt) - mean ** 2
    return mean, var.clamp_min(0).sqrt()


class CromaWrapper(torch.nn.Module):
    """Exposes CROMA through the same .features() call our own models use."""

    def __init__(self, model, size=120, opt_norm=None, sar_norm=None):
        super().__init__()
        self.model = model
        self.size = size
        self.opt_norm = opt_norm
        self.sar_norm = sar_norm

    def _prep(self, x, norm):
        if x.shape[-1] != self.size:
            x = F.interpolate(x.float(), size=(self.size, self.size),
                              mode='bilinear', align_corners=False)
        return norm(x) if norm is not None else x

    @torch.no_grad()
    def features(self, sar=None, optical=None, modality='optical',
                 representation='auto'):
        m = self.model
        if modality in ('optical', 'both'):
            o = self._prep(optical, self.opt_norm)
        if modality in ('sar', 'both'):
            s = self._prep(sar, self.sar_norm)

        if modality == 'optical':
            enc = m.s2_encoder(imgs=o, attn_bias=m.attn_bias)
            f = m.s2_GAP_FFN(enc.mean(dim=1))
        elif modality == 'sar':
            enc = m.s1_encoder(imgs=s, attn_bias=m.attn_bias)
            f = m.s1_GAP_FFN(enc.mean(dim=1))
        else:
            f = m(x_sar=s, x_optical=o)['joint_GAP']
        return f.float().cpu()


def build_loaders(args):
    loaders = {}
    for split in ('train', 'test'):
        ds = EuroSATPairedDataset(
            ms_root=args.ms_root, sar_root=args.sar_root, split=split,
            image_size=224, optical_channels=12, with_display=False,
        )
        loaders[split] = torch.utils.data.DataLoader(
            ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        print(f"  {split}: {len(ds)} paired scenes", flush=True)
    return loaders


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ms-root', default='data/eurosat/EuroSAT_MS')
    ap.add_argument('--sar-root',
                    default='data/eurosat_sar/EuroSAT-SAR')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--num-workers', type=int, default=6)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--size', type=int, default=120,
                    help="CROMA's pretraining resolution")
    ap.add_argument('--skip-linear', action='store_true')
    ap.add_argument('--out',
                    default='experiments/icvgip_results/croma_baseline.json')
    args = ap.parse_args()

    from torchgeo.models import CROMABase_Weights, croma_base

    print("Building paired EuroSAT loaders", flush=True)
    loaders = build_loaders(args)

    print("Loading CROMA base (SSL4EO pretrained)", flush=True)
    croma = croma_base(weights=CROMABase_Weights.CROMA_VIT).to(args.device).eval()

    print("Estimating CROMA channel statistics on train", flush=True)
    o_mean, o_std = channel_stats(loaders['train'], 'optical')
    s_mean, s_std = channel_stats(loaders['train'], 'sar')
    print(f"  optical mean[0:3]={o_mean[:3].tolist()}")
    print(f"  sar mean={s_mean.tolist()}")

    schemes = {
        'croma_2sigma': (ChannelNorm(o_mean, o_std).to(args.device),
                         ChannelNorm(s_mean, s_std).to(args.device)),
        'as_ours': (None, None),
    }

    results = {'model': 'CROMA-base (ViT-B, SSL4EO)', 'size': args.size,
               'schemes': {}}

    for scheme, (onorm, snorm) in schemes.items():
        print(f"\n=== normalization: {scheme} ===", flush=True)
        wrapper = CromaWrapper(croma, size=args.size,
                               opt_norm=onorm, sar_norm=snorm)
        entry = {}
        for modality in ('optical', 'sar', 'both'):
            print(f"  {modality}", flush=True)
            tr_f, tr_y = extract_paired_features(
                wrapper, loaders['train'], modality, 'auto', args.device)
            te_f, te_y = extract_paired_features(
                wrapper, loaders['test'], modality, 'auto', args.device)
            r = evaluate_features(tr_f, tr_y, te_f, te_y,
                                  do_linear=not args.skip_linear)
            entry[modality] = r
            print(f"    knn_5={r.get('knn_5'):.4f} "
                  f"knn_best={r.get('knn_best'):.4f} "
                  f"dim={r.get('feature_dim')}", flush=True)
        results['schemes'][scheme] = entry

    # Report the scheme that treats CROMA most favourably.
    best = max(results['schemes'],
               key=lambda s: results['schemes'][s]['both']['knn_5'])
    results['reported_scheme'] = best
    results['reported'] = {m: results['schemes'][best][m]['knn_5']
                           for m in ('optical', 'sar', 'both')}

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(results, fh, indent=2)

    print(f"\nWrote {args.out}")
    print(f"Reported scheme: {best}")
    for m, v in results['reported'].items():
        print(f"  {m:8s} knn_5={v:.4f}")


if __name__ == '__main__':
    main()
