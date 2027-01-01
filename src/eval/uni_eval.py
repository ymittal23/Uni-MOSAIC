"""
Missing-modality evaluation for Uni-MOSAIC.

Scores one checkpoint under optical-only, SAR-only and joint inference on the
coregistered EuroSAT split. Because all three settings use the same paired
scenes, the differences isolate what the model can do with fewer sensors
rather than reflecting a change of test set.

Also supports the zero-imputation control: feed literal zeros for the absent
sensor instead of the learned [MISSING_*] token, which is what a model without
explicit missing-modality training is forced to do.

Usage:
    python -m src.eval.uni_eval --checkpoint <path> --output <json>
"""

import argparse
import json
import os
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.eurosat_paired import EuroSATPairedDataset
from src.eval.features import extract_paired_features, load_model_for_eval
from src.eval.probes import evaluate_features


def build_loaders(args):
    loaders = {}
    for split in ('train', 'test'):
        ds = EuroSATPairedDataset(
            ms_root=args.ms_root,
            sar_root=args.sar_root,
            split=split,
            image_size=224,
            optical_channels=12,
            with_display=False,
        )
        loaders[split] = torch.utils.data.DataLoader(
            ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True,
        )
        print(f"  {split}: {len(ds)} paired scenes")
    return loaders


def zero_imputation_corrupt(which: str):
    """Replace the named modality with zeros rather than a learned token."""
    def fn(optical, batch):
        return torch.zeros_like(optical) if which == 'optical' else optical
    return fn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--ms-root', default='data/eurosat/EuroSAT_MS')
    ap.add_argument('--sar-root', default='data/eurosat_sar/EuroSAT-SAR')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--num-workers', type=int, default=8)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--output', default=None)
    ap.add_argument('--skip-linear', action='store_true',
                    help='kNN only; used for fast model selection')
    ap.add_argument('--zero-imputation', action='store_true',
                    help='Additionally score the zeros-for-absent-sensor control')
    ap.add_argument('--pooling', default='cls_patchmean',
                    choices=['cls', 'cls_patchmean'],
                    help='Encoder pooling; cls_patchmean matches the published protocol')
    args = ap.parse_args()

    print(f"Loading {args.checkpoint}")
    wrapper, meta = load_model_for_eval(args.checkpoint, device=args.device,
                                        pooling=args.pooling)
    print(f"  type={'UniMOSAIC' if meta['is_uni'] else 'MOSAIC'} "
          f"epoch={meta['epoch']} tag={meta['tag']} gamma={meta['gamma']}")

    print("\nBuilding paired EuroSAT loaders")
    loaders = build_loaders(args)

    settings = [
        ('optical_only', 'optical', 'auto'),
        ('sar_only', 'sar', 'auto'),
        ('joint', 'both', 'auto'),
    ]
    # For UniMOSAIC also report the raw encoder features, so the comparison
    # against the DSAA baseline is like-for-like (encoder CLS vs encoder CLS)
    # and any change there is attributable to continual pretraining alone.
    if meta['is_uni']:
        settings += [
            ('optical_encoder_only', 'optical', 'unimodal'),
            ('sar_encoder_only', 'sar', 'unimodal'),
        ]

    results = {'meta': meta, 'settings': {}}

    for name, modality, representation in settings:
        print(f"\n=== {name} (modality={modality}, repr={representation}) ===")
        tr_f, tr_l = extract_paired_features(
            wrapper, loaders['train'], modality, representation, args.device)
        te_f, te_l = extract_paired_features(
            wrapper, loaders['test'], modality, representation, args.device)
        print(f"  features: train {tr_f.shape}, test {te_f.shape}")

        res = evaluate_features(tr_f, tr_l, te_f, te_l,
                                do_linear=not args.skip_linear)
        results['settings'][name] = res
        print(f"  kNN(best k={res['knn_best_k']}): {res['knn_best'] * 100:.2f}%"
              + ("" if args.skip_linear else f"   linear: {res['linear'] * 100:.2f}%"))

    if args.zero_imputation and meta['is_uni']:
        print("\n=== zero_imputation_optical (control) ===")
        corrupt = zero_imputation_corrupt('optical')
        tr_f, tr_l = extract_paired_features(
            wrapper, loaders['train'], 'both', 'auto', args.device, corrupt_fn=corrupt)
        te_f, te_l = extract_paired_features(
            wrapper, loaders['test'], 'both', 'auto', args.device, corrupt_fn=corrupt)
        res = evaluate_features(tr_f, tr_l, te_f, te_l, do_linear=not args.skip_linear)
        results['settings']['zero_imputation_optical'] = res
        print(f"  kNN(best): {res['knn_best'] * 100:.2f}%"
              + ("" if args.skip_linear else f"   linear: {res['linear'] * 100:.2f}%"))

    print("\n" + "=" * 66)
    print(f"{'setting':<26} {'kNN':>10} {'linear':>10}")
    print("-" * 66)
    for name, res in results['settings'].items():
        lin = '-' if args.skip_linear else f"{res['linear'] * 100:.2f}"
        print(f"{name:<26} {res['knn_best'] * 100:>10.2f} {lin:>10}")
    print("=" * 66)

    out = args.output or os.path.join(
        os.path.dirname(os.path.dirname(args.checkpoint)), 'uni_eval.json')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {out}")


if __name__ == '__main__':
    main()
