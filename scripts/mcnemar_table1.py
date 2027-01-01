"""
Paired exact McNemar tests between every pair of Table 1 arms on clear EuroSAT.

Table 1 reads each arm at its own best k and compares arms with an unpaired
binomial bound. Both arms score the same 4050 test scenes, so the paired test
is the right check, and it is run at every fixed k rather than per-arm best k.

Usage:
    python scripts/mcnemar_table1.py
"""

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.mcnemar_gate import K_VALUES, knn_predictions, mcnemar_exact
from src.data.eurosat_paired import EuroSATPairedDataset
from src.eval.features import extract_paired_features, load_model_for_eval

ARMS = {
    'dropout_only': 'experiments/uni_full/checkpoints/best.pt',
    'no_pasa': 'experiments/uni_no_pasa/checkpoints/best.pt',
    'no_gial': 'experiments/uni_no_gial/checkpoints/best.pt',
    'no_fusion': 'experiments/uni_no_fusion/checkpoints/best.pt',
    'cloud_augmented': 'experiments/uni_cloudaug2/checkpoints/best.pt',
    'supervised_gate': 'experiments/uni_gatesup/checkpoints/best.pt',
}
MODALITIES = ('optical', 'both', 'sar')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ms-root', default='data/eurosat/EuroSAT_MS')
    ap.add_argument('--sar-root',
                    default='data/eurosat_sar/EuroSAT-SAR')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--output',
                    default='experiments/icvgip_results/mcnemar_table1.json')
    args = ap.parse_args()

    loaders = {}
    for split in ('train', 'test'):
        ds = EuroSATPairedDataset(
            ms_root=args.ms_root, sar_root=args.sar_root, split=split,
            image_size=224, optical_channels=12, with_display=False)
        loaders[split] = torch.utils.data.DataLoader(
            ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True)

    correct = {m: {} for m in MODALITIES}
    labels = None
    for name, path in ARMS.items():
        if not Path(path).exists():
            print(f"[skip] {name}: {path} missing", flush=True)
            continue
        wrapper, _ = load_model_for_eval(path, device=args.device)
        for m in MODALITIES:
            tr_f, tr_l = extract_paired_features(
                wrapper, loaders['train'], m, 'auto', args.device, progress_every=0)
            te_f, te_l = extract_paired_features(
                wrapper, loaders['test'], m, 'auto', args.device, progress_every=0)
            if labels is None:
                labels = te_l
            assert np.array_equal(labels, te_l), 'test label order diverged'
            preds = knn_predictions(tr_f, tr_l, te_f)
            correct[m][name] = {k: preds[k] == te_l for k in K_VALUES}
            print(f"{name:16s} {m:7s} " + " ".join(
                f"k{k}={correct[m][name][k].mean()*100:.2f}" for k in K_VALUES),
                flush=True)
        del wrapper
        torch.cuda.empty_cache()

    out = {'accuracy': {}, 'pairs': {}}
    for m in MODALITIES:
        out['accuracy'][m] = {n: {str(k): float(v[k].mean()) for k in K_VALUES}
                              for n, v in correct[m].items()}
        out['pairs'][m] = {}
        min_p = 1.0
        for a, b in itertools.combinations(correct[m], 2):
            cell = {}
            for k in K_VALUES:
                only_a, only_b, p = mcnemar_exact(correct[m][a][k], correct[m][b][k])
                cell[str(k)] = {'only_a': only_a, 'only_b': only_b, 'p': p}
                min_p = min(min_p, p)
            out['pairs'][m][f"{a}|{b}"] = cell
        n_tests = len(out['pairs'][m]) * len(K_VALUES)
        out['pairs'][m]['_min_p'] = min_p
        out['pairs'][m]['_n_tests'] = n_tests
        print(f"\n{m}: smallest paired p over {n_tests} tests = {min_p:.3g}")

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {args.output}")


if __name__ == '__main__':
    main()
