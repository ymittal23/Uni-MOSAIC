"""
Paired matched-k test of one checkpoint against another under composited cloud.

mcnemar_gate.py compares a checkpoint with its own clamped gate, which is a
within-weights comparison. The training-budget question needs the other kind:
two different checkpoints, the same scenes, the same clouds. Clouds are seeded
per (level, draw, split) exactly as in cloud_sweep_multidraw.py, so both arms
see an identical cloud on every scene and the exact McNemar test applies.

Usage:
    python scripts/mcnemar_vs_baseline.py \
        --checkpoint experiments/uni_gatesup/checkpoints/best.pt \
        --baseline experiments/uni_dropout_cont/checkpoints/best_bnfix.pt \
        --output experiments/icvgip_results/mcnemar_vs_dropcont_gatesup_s0.json
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.mcnemar_gate import K_VALUES, knn_predictions, mcnemar_exact
from src.data.eurosat_paired import EuroSATPairedDataset
from src.eval.cloud_sweep import CloudCorruptor
from src.eval.features import extract_paired_features, load_model_for_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--baseline', required=True)
    ap.add_argument('--bank', default='experiments/cloud_bank/cloud_bank.npz')
    ap.add_argument('--bank-split', default='eval')
    ap.add_argument('--ms-root', default='data/eurosat/EuroSAT_MS')
    ap.add_argument('--sar-root',
                    default='data/eurosat_sar/EuroSAT-SAR')
    ap.add_argument('--levels', default='0.0,0.5,0.75,0.9,1.0')
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--output', required=True)
    args = ap.parse_args()

    levels = [float(x) for x in args.levels.split(',')]
    arms = {}
    meta = {}
    for name, path in (('candidate', args.checkpoint), ('baseline', args.baseline)):
        arms[name], meta[name] = load_model_for_eval(path, device=args.device)
    corruptor = CloudCorruptor(args.bank, args.device, split=args.bank_split)

    loaders = {}
    for split in ('train', 'test'):
        ds = EuroSATPairedDataset(
            ms_root=args.ms_root, sar_root=args.sar_root, split=split,
            image_size=224, optical_channels=12, with_display=False)
        loaders[split] = torch.utils.data.DataLoader(
            ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True)

    def preds(w, level, draw):
        def fn(split_id):
            if level <= 0:
                return None
            seed = 1000 * draw + int(level * 100) + split_id
            return corruptor.make_fn(level, seed=seed)
        tr_f, tr_l = extract_paired_features(
            w, loaders['train'], 'both', 'auto', args.device,
            corrupt_fn=fn(0), progress_every=0)
        te_f, te_l = extract_paired_features(
            w, loaders['test'], 'both', 'auto', args.device,
            corrupt_fn=fn(1), progress_every=0)
        return knn_predictions(tr_f, tr_l, te_f), te_l

    out = {'meta': meta, 'levels': levels, 'draws': args.draws, 'tests': {}}
    for lv in levels:
        n_draws = 1 if lv <= 0 else args.draws
        cells = []
        for d in range(n_draws):
            p_c, lab_c = preds(arms['candidate'], lv, d)
            p_b, lab_b = preds(arms['baseline'], lv, d)
            assert np.array_equal(lab_c, lab_b), 'test label order diverged'
            cell = {}
            for k in K_VALUES:
                cc, cb = p_c[k] == lab_c, p_b[k] == lab_b
                b, c, p = mcnemar_exact(cc, cb)
                cell[str(k)] = {
                    'acc_candidate': float(cc.mean()),
                    'acc_baseline': float(cb.mean()),
                    'only_candidate': b, 'only_baseline': c, 'p': p,
                }
            cells.append(cell)
            k5 = cell['5']
            print(f"cloud={lv:.2f} draw={d}: k5 candidate "
                  f"{k5['acc_candidate']*100:.2f} vs baseline "
                  f"{k5['acc_baseline']*100:.2f} "
                  f"({(k5['acc_candidate']-k5['acc_baseline'])*100:+.2f}, "
                  f"p={k5['p']:.3g})", flush=True)
        out['tests'][f"{lv:.2f}"] = cells

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {args.output}")


if __name__ == '__main__':
    main()
