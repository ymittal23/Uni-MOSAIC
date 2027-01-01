"""
Cloud-degradation sweep - the centerpiece experiment.

Measures how classification accuracy degrades as optical input is progressively
obscured by cloud, for models that must decide how much to trust each sensor.

Design
------
Clouds are transplanted from Sen12MS-CR onto EuroSAT rather than simulated.
Sen12MS-CR provides cloudy and cloud-free versions of the same scene, so both
the cloud alpha and the cloud radiance are measured, not invented. Selecting
bank entries by their measured coverage gives a controlled x-axis while
preserving real cloud morphology.

Compositing is done on the same [0, 1] reflectance scale used by both datasets
(raw DN / 10000), so the pasted radiance is physically commensurate with the
EuroSAT scene underneath.

Models compared:
  uni       Uni-MOSAIC, gated fusion, sees optical + SAR
  fixed     the same features with the gate forced to a constant 50/50 split,
            isolating whether the *adaptivity* of the gate matters rather than
            merely the presence of SAR
  sar_only  a cloud-invariant floor
  optical   the cloud-sensitive ceiling at 0% cloud

Usage:
    python -m src.eval.cloud_sweep --checkpoint <path> --output <json>
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.eurosat_paired import EuroSATPairedDataset
from src.eval.features import extract_paired_features, load_model_for_eval
from src.eval.probes import evaluate_features


class CloudCorruptor:
    """
    Composites real cloud alpha/radiance onto a batch of optical scenes.

    A fixed RNG seed per coverage level keeps the same cloud assigned to the
    same scene across models, so differences between models are not noise from
    a different cloud draw.
    """

    def __init__(self, bank_path: str, device: str = 'cuda', split: str = 'all'):
        """
        split: 'all' uses every field. 'eval' uses the half withheld from cloud
        augmented training, which is required whenever a model was trained with
        clouds: otherwise it is scored on the very fields it learned from. The
        halves are taken alternately after sorting by coverage, matching
        src.data.cloud_aug, so each spans the full coverage range.
        """
        data = np.load(bank_path)
        alpha = data['alpha'].astype(np.float32)
        radiance = data['radiance'].astype(np.float32)
        coverage = data['coverage'].astype(np.float32)

        if split != 'all':
            order = np.argsort(coverage)
            take = order[0::2] if split == 'train' else order[1::2]
            alpha, radiance, coverage = alpha[take], radiance[take], coverage[take]

        self.alpha = torch.from_numpy(alpha)
        self.radiance = torch.from_numpy(radiance)
        self.coverage = coverage
        self.device = device
        print(f"  cloud bank: {len(self.coverage)} entries (split={split}), "
              f"coverage {self.coverage.min():.2f}-{self.coverage.max():.2f}")

    def indices_for(self, target: float, n: int, seed: int) -> np.ndarray:
        """Pick bank entries whose measured coverage is closest to the target."""
        order = np.argsort(np.abs(self.coverage - target))
        # Draw from the closest 10% of the bank so different scenes still get
        # different clouds at the same nominal coverage
        pool = order[:max(4, len(order) // 10)]
        rng = np.random.RandomState(seed)
        return rng.choice(pool, size=n, replace=True)

    def make_fn(self, target: float, seed: int = 1234):
        counter = {'offset': 0}

        def fn(optical, batch):
            b = optical.shape[0]
            idx = self.indices_for(target, b, seed + counter['offset'])
            counter['offset'] += 1
            a = self.alpha[idx].to(optical.device).unsqueeze(1)   # (B,1,H,W)
            r = self.radiance[idx].to(optical.device)             # (B,12,H,W)
            if a.shape[-1] != optical.shape[-1]:
                a = torch.nn.functional.interpolate(
                    a, size=optical.shape[-2:], mode='bilinear', align_corners=False)
                r = torch.nn.functional.interpolate(
                    r, size=optical.shape[-2:], mode='bilinear', align_corners=False)
            return (a * r + (1.0 - a) * optical).clamp(0.0, 1.0)

        return fn

    def effective_coverage(self, target: float) -> float:
        idx = self.indices_for(target, 512, seed=99)
        return float(self.coverage[idx].mean())


def force_uniform_gate(model):
    """
    Replace the learned gate with a constant 50/50 split.

    This is the 'fixed fusion' control: same architecture, same weights, same
    inputs - only the ability to reweight sensors is removed. Any gap between
    this and the full model is attributable to gate adaptivity alone.
    """
    fusion = model.fusion
    original = fusion.forward

    def uniform_forward(optical_tokens, sar_tokens):
        opt_n = fusion.norm_opt(optical_tokens)
        sar_n = fusion.norm_sar(sar_tokens)
        opt_ctx, _ = fusion.opt_attends_sar(query=opt_n, key=sar_n, value=sar_n,
                                            need_weights=False)
        sar_ctx, _ = fusion.sar_attends_opt(query=sar_n, key=opt_n, value=opt_n,
                                            need_weights=False)
        opt_out = optical_tokens + opt_ctx
        sar_out = sar_tokens + sar_ctx
        opt_cls, sar_cls = opt_out[:, 0], sar_out[:, 0]
        opt_mean, sar_mean = opt_out[:, 1:].mean(dim=1), sar_out[:, 1:].mean(dim=1)

        gate = torch.full((optical_tokens.shape[0], 2), 0.5,
                          device=optical_tokens.device, dtype=opt_cls.dtype)
        fused_cls = 0.5 * opt_cls + 0.5 * sar_cls
        fused_mean = 0.5 * opt_mean + 0.5 * sar_mean
        fused_cls = fused_cls + fusion.mlp(fusion.norm_mlp(fused_cls))
        fused = torch.cat([fusion.norm_out(fused_cls), fusion.norm_mean(fused_mean)], dim=-1)
        return fused, gate

    fusion.forward = uniform_forward
    return original


@torch.no_grad()
def mean_gate(wrapper, loader, corrupt_fn, device, max_batches=20):
    """Average optical gate weight, for the gate-vs-cloud figure."""
    vals = []
    for i, batch in enumerate(loader):
        if i >= max_batches:
            break
        optical = batch['optical'].to(device)
        sar = batch['sar'].to(device)
        if corrupt_fn is not None:
            optical = corrupt_fn(optical, batch)
        with torch.autocast('cuda', enabled=(device == 'cuda')):
            out = wrapper.model.encode(sar=sar, optical=optical, modality='both')
        vals.append(out['gate'][:, 0].float().mean().item())
    return float(np.mean(vals)) if vals else float('nan')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--bank', default='experiments/cloud_bank/cloud_bank.npz')
    ap.add_argument('--bank-split', default='all', choices=('all', 'train', 'eval'),
                    help="'eval' scores on cloud fields withheld from cloud "
                         "augmented training; required for those models")
    ap.add_argument('--ms-root', default='data/eurosat/EuroSAT_MS')
    ap.add_argument('--sar-root', default='data/eurosat_sar/EuroSAT-SAR')
    ap.add_argument('--levels', default='0.0,0.1,0.25,0.5,0.75,0.9,1.0')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--num-workers', type=int, default=8)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--output', default='experiments/icvgip_results/cloud_sweep.json')
    ap.add_argument('--skip-linear', action='store_true')
    ap.add_argument('--baseline-label', default=None,
                    help='Name for the baseline curve; defaults to its '
                         'experiment directory')
    ap.add_argument('--baseline-checkpoint', default=None,
                    help='Optional MOSAIC checkpoint for the no-fusion comparison')
    args = ap.parse_args()

    levels = [float(x) for x in args.levels.split(',')]

    print(f"Loading {args.checkpoint}")
    wrapper, meta = load_model_for_eval(args.checkpoint, device=args.device)
    if not meta['is_uni']:
        raise SystemExit("cloud_sweep expects a UniMOSAIC checkpoint")

    print("Loading cloud bank")
    corruptor = CloudCorruptor(args.bank, args.device, split=args.bank_split)

    loaders = {}
    for split in ('train', 'test'):
        ds = EuroSATPairedDataset(
            ms_root=args.ms_root, sar_root=args.sar_root, split=split,
            image_size=224, optical_channels=12, with_display=False)
        loaders[split] = torch.utils.data.DataLoader(
            ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True)
    print(f"  train {len(loaders['train'].dataset)}, test {len(loaders['test'].dataset)}")

    results = {'meta': meta, 'levels': levels, 'curves': {}}

    def run_curve(name, modality, representation, apply_cloud=True, wrap=None):
        w = wrap or wrapper
        curve = []
        for lv in levels:
            fn = corruptor.make_fn(lv) if (apply_cloud and lv > 0) else None
            tr_f, tr_l = extract_paired_features(
                w, loaders['train'], modality, representation, args.device,
                corrupt_fn=fn, progress_every=0)
            te_f, te_l = extract_paired_features(
                w, loaders['test'], modality, representation, args.device,
                corrupt_fn=fn, progress_every=0)
            res = evaluate_features(tr_f, tr_l, te_f, te_l,
                                    do_linear=not args.skip_linear)
            entry = {
                'level': lv,
                'effective_coverage': corruptor.effective_coverage(lv) if lv > 0 else 0.0,
                'knn': res['knn_best'],
                'linear': res.get('linear'),
            }
            if modality == 'both' and w.is_uni:
                entry['gate_optical'] = mean_gate(w, loaders['test'], fn, args.device)
            curve.append(entry)
            lin = '-' if args.skip_linear else f"{res['linear'] * 100:.2f}"
            gate = entry.get('gate_optical')
            gate_s = f" gate_opt={gate:.3f}" if gate is not None else ""
            print(f"  [{name}] cloud={lv:.2f}: kNN={res['knn_best'] * 100:.2f} "
                  f"linear={lin}{gate_s}", flush=True)
        results['curves'][name] = curve

    print("\n=== Uni-MOSAIC (adaptive gate, optical+SAR) ===")
    run_curve('uni_joint', 'both', 'auto')

    print("\n=== Optical-only (cloud-sensitive reference) ===")
    run_curve('optical_only', 'optical', 'auto')

    print("\n=== SAR-only (cloud-invariant floor) ===")
    run_curve('sar_only', 'sar', 'auto', apply_cloud=False)

    print("\n=== Fixed 50/50 fusion (gate adaptivity removed) ===")
    original = force_uniform_gate(wrapper.model)
    run_curve('fixed_fusion', 'both', 'auto')
    wrapper.model.fusion.forward = original

    if args.baseline_checkpoint:
        # Named after the checkpoint rather than a fixed string: this slot has
        # held both the DSAA parent and the dropout-only Uni-MOSAIC, and a
        # hardcoded label silently misattributes whichever one was not meant.
        base_name = args.baseline_label or os.path.basename(
            os.path.dirname(os.path.dirname(args.baseline_checkpoint)))
        print(f"\n=== baseline: {base_name} ===")
        base_wrapper, _ = load_model_for_eval(args.baseline_checkpoint, device=args.device)
        run_curve(base_name, 'both', 'auto', wrap=base_wrapper)

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)

    print("\n" + "=" * 78)
    header = f"{'cloud':>7}" + ''.join(f"{k:>16}" for k in results['curves'])
    print(header)
    print("-" * 78)
    for i, lv in enumerate(levels):
        row = f"{lv:>7.2f}"
        for k in results['curves']:
            row += f"{results['curves'][k][i]['knn'] * 100:>16.2f}"
        print(row)
    print("=" * 78)
    print(f"\nWrote {args.output}")


if __name__ == '__main__':
    main()
