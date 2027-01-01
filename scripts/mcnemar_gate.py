"""
Paired significance test for adaptive gate vs constant 50/50 gate.

The sweep reports accuracy per coverage level, and the gap there was compared
against a binomial bound computed as though the two arms were independent
samples. They are not: both arms use one checkpoint, one test set, and (because
CloudCorruptor seeds per level) the same cloud pasted onto the same scene. The
unpaired bound is therefore conservative, and it left the +1.28 at 0.75
coverage looking marginal when the paired evidence may be stronger.

McNemar's test ignores the scenes both arms get right or both get wrong and
asks only whether the discordant pairs split evenly. The exact binomial form is
used rather than the chi-square approximation because at high coverage the
discordant counts are small enough for the approximation to matter.

Usage:
    python scripts/mcnemar_gate.py --checkpoint <path> --levels 0.5,0.75,0.9,1.0
"""

import argparse
import json
import sys
from math import comb
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.eurosat_paired import EuroSATPairedDataset
from src.eval.cloud_sweep import CloudCorruptor, force_uniform_gate
from src.eval.features import extract_paired_features, load_model_for_eval

K_VALUES = (1, 5, 10, 20)


def knn_predictions(train_feats, train_labels, test_feats, k_values=K_VALUES):
    """Per-sample cosine-kNN predictions, mirroring src.eval.probes.knn_probe."""
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tr = torch.nn.functional.normalize(
        torch.from_numpy(train_feats).float().to(device), p=2, dim=1)
    te = torch.nn.functional.normalize(
        torch.from_numpy(test_feats).float().to(device), p=2, dim=1)
    tr_lab = torch.from_numpy(train_labels).long().to(device)
    num_classes = int(train_labels.max()) + 1
    max_k = max(k_values)

    preds = {k: [] for k in k_values}
    for start in range(0, te.shape[0], 2048):
        sim = te[start:start + 2048] @ tr.T
        top_sim, top_idx = sim.topk(max_k, dim=1)
        top_lab = tr_lab[top_idx]
        for k in k_values:
            votes = torch.zeros(top_lab.shape[0], num_classes, device=device)
            votes.scatter_add_(1, top_lab[:, :k],
                               top_sim[:, :k].clamp_min(0).float())
            preds[k].append(votes.argmax(dim=1).cpu())
    return {k: torch.cat(v).numpy() for k, v in preds.items()}


def mcnemar_exact(correct_a, correct_b):
    """
    Two-sided exact McNemar. Returns (b, c, p) where b counts scenes only A
    gets right and c counts scenes only B gets right.
    """
    b = int(np.sum(correct_a & ~correct_b))
    c = int(np.sum(~correct_a & correct_b))
    n = b + c
    if n == 0:
        return b, c, 1.0
    lo = min(b, c)
    tail = sum(comb(n, i) for i in range(lo + 1)) / (2 ** n)
    return b, c, min(1.0, 2.0 * tail)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint',
                    default='experiments/uni_gatesup/checkpoints/best.pt')
    ap.add_argument('--bank', default='experiments/cloud_bank/cloud_bank.npz')
    ap.add_argument('--bank-split', default='eval')
    ap.add_argument('--ms-root', default='data/eurosat/EuroSAT_MS')
    ap.add_argument('--sar-root',
                    default='data/eurosat_sar/EuroSAT-SAR')
    ap.add_argument('--levels', default='0.5,0.75,0.9,1.0')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--output',
                    default='experiments/icvgip_results/mcnemar_gate.json')
    args = ap.parse_args()

    levels = [float(x) for x in args.levels.split(',')]

    wrapper, meta = load_model_for_eval(args.checkpoint, device=args.device)
    corruptor = CloudCorruptor(args.bank, args.device, split=args.bank_split)

    loaders = {}
    for split in ('train', 'test'):
        ds = EuroSATPairedDataset(
            ms_root=args.ms_root, sar_root=args.sar_root, split=split,
            image_size=224, optical_channels=12, with_display=False)
        loaders[split] = torch.utils.data.DataLoader(
            ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True)

    def features(level, modality='both'):
        # A fresh corrupt fn per extraction so the per-batch counter restarts
        # and both arms receive an identical cloud sequence.
        fn = corruptor.make_fn(level) if level > 0 else None
        tr = extract_paired_features(wrapper, loaders['train'], modality, 'auto',
                                     args.device, corrupt_fn=fn, progress_every=0)
        fn = corruptor.make_fn(level) if level > 0 else None
        te = extract_paired_features(wrapper, loaders['test'], modality, 'auto',
                                     args.device, corrupt_fn=fn, progress_every=0)
        return tr, te

    out = {'meta': meta, 'levels': levels, 'tests': {}}

    # SAR-only is cloud-invariant, so extract it once as the reference floor.
    print("extracting SAR-only floor", flush=True)
    (str_f, str_l), (ste_f, ste_l) = features(0.0, modality='sar')
    sar_preds = knn_predictions(str_f, str_l, ste_f)

    for lv in levels:
        print(f"\n=== coverage {lv:.2f} ===", flush=True)

        print("  adaptive gate", flush=True)
        (atr_f, atr_l), (ate_f, ate_l) = features(lv)
        a_preds = knn_predictions(atr_f, atr_l, ate_f)

        print("  fixed 0.5 gate", flush=True)
        original = force_uniform_gate(wrapper.model)
        try:
            (ftr_f, ftr_l), (fte_f, fte_l) = features(lv)
        finally:
            wrapper.model.fusion.forward = original
        f_preds = knn_predictions(ftr_f, ftr_l, fte_f)

        assert np.array_equal(ate_l, fte_l), 'test label order diverged'

        entry = {}
        for k in K_VALUES:
            ca = a_preds[k] == ate_l
            cf = f_preds[k] == fte_l
            cs = sar_preds[k] == ste_l
            b, c, p = mcnemar_exact(ca, cf)
            b2, c2, p2 = mcnemar_exact(ca, cs)
            entry[str(k)] = {
                'acc_adaptive': float(ca.mean()),
                'acc_fixed': float(cf.mean()),
                'acc_sar_only': float(cs.mean()),
                'vs_fixed': {'only_adaptive': b, 'only_fixed': c, 'p': p},
                'vs_sar': {'only_adaptive': b2, 'only_sar': c2, 'p': p2},
            }
            print(f"  k={k:>2}: adaptive {ca.mean()*100:.2f} vs fixed "
                  f"{cf.mean()*100:.2f}  ({(ca.mean()-cf.mean())*100:+.2f}, "
                  f"discordant {b}/{c}, p={p:.3g})   "
                  f"| vs SAR {cs.mean()*100:.2f} p={p2:.3g}", flush=True)
        out['tests'][f"{lv:.2f}"] = entry

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {args.output}")


if __name__ == '__main__':
    main()
