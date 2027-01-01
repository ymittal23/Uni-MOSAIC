"""
Cloud sweep repeated over independent cloud draws.

Two problems with the single-draw sweep motivated this.

First, src.eval.cloud_sweep builds one corruption function per coverage level
and shares it across the train extraction, the test extraction and the gate
measurement. The function's batch counter keeps advancing, so which cloud lands
on which test scene depends on how many train batches preceded it. Comparisons
within one run are still fair, since every arm inherits the same pattern, but
the same quantity moves by around a point between runs that differ only in call
order. Here the function is rebuilt per extraction from an explicit seed.

Second, a single draw gives no handle on how much of a gap between two arms is
the cloud assignment rather than the arms. Repeating each level over several
draws turns that into an error bar.

Accuracy is reported per k rather than as the best k over the grid: taking each
arm's own best k inflates differences between arms, which is what made a
non-significant gap at 0.75 coverage look like a win.

Usage:
    python scripts/cloud_sweep_multidraw.py --checkpoint <path> --draws 3
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.eurosat_paired import EuroSATPairedDataset
from src.eval.cloud_sweep import CloudCorruptor, force_uniform_gate, mean_gate
from src.eval.features import extract_paired_features, load_model_for_eval
from src.eval.probes import knn_probe

K_VALUES = (1, 5, 10, 20)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint',
                    default='experiments/uni_gatesup/checkpoints/best.pt')
    ap.add_argument('--baseline-checkpoint',
                    default='experiments/uni_full/checkpoints/best_bnfix.pt')
    ap.add_argument('--baseline-label', default='dropout_only')
    ap.add_argument('--bank', default='experiments/cloud_bank/cloud_bank.npz')
    ap.add_argument('--bank-split', default='eval')
    ap.add_argument('--ms-root', default='data/eurosat/EuroSAT_MS')
    ap.add_argument('--sar-root',
                    default='data/eurosat_sar/EuroSAT-SAR')
    ap.add_argument('--levels', default='0.0,0.1,0.25,0.5,0.75,0.9,1.0')
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--num-workers', type=int, default=4)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--output',
                    default='experiments/icvgip_results/cloud_sweep_multidraw.json')
    args = ap.parse_args()

    levels = [float(x) for x in args.levels.split(',')]

    wrapper, meta = load_model_for_eval(args.checkpoint, device=args.device)
    base_wrapper, _ = load_model_for_eval(args.baseline_checkpoint,
                                          device=args.device)
    corruptor = CloudCorruptor(args.bank, args.device, split=args.bank_split)

    loaders = {}
    for split in ('train', 'test'):
        ds = EuroSATPairedDataset(
            ms_root=args.ms_root, sar_root=args.sar_root, split=split,
            image_size=224, optical_channels=12, with_display=False)
        loaders[split] = torch.utils.data.DataLoader(
            ds, batch_size=args.batch_size, shuffle=False,
            num_workers=args.num_workers, pin_memory=True)
    print(f"  train {len(loaders['train'].dataset)}, "
          f"test {len(loaders['test'].dataset)}", flush=True)

    def score(w, modality, level, draw, want_gate=False):
        """One (arm, level, draw) cell. Fresh corruptor per extraction."""
        def fn(split_id):
            if level <= 0:
                return None
            # Seed depends on level, draw and split, so the two arms of a
            # comparison get identical clouds while different draws differ.
            seed = 1000 * draw + int(level * 100) + split_id
            return corruptor.make_fn(level, seed=seed)

        tr_f, tr_l = extract_paired_features(
            w, loaders['train'], modality, 'auto', args.device,
            corrupt_fn=fn(0), progress_every=0)
        te_f, te_l = extract_paired_features(
            w, loaders['test'], modality, 'auto', args.device,
            corrupt_fn=fn(1), progress_every=0)
        res = knn_probe(tr_f, tr_l, te_f, te_l, k_values=K_VALUES)
        cell = {f'knn_{k}': float(res[f'knn_{k}']) for k in K_VALUES}
        cell['knn_best'] = float(res['knn_best'])
        if want_gate:
            cell['gate_optical'] = mean_gate(w, loaders['test'], fn(1),
                                             args.device)
        return cell

    out = {'meta': meta, 'levels': levels, 'draws': args.draws, 'curves': {}}

    def run(name, modality, w, force_gate=False, want_gate=False):
        print(f"\n=== {name} ===", flush=True)
        out['curves'][name] = {}
        original = force_uniform_gate(w.model) if force_gate else None
        try:
            for lv in levels:
                cells = []
                for d in range(args.draws):
                    cells.append(score(w, modality, lv, d, want_gate=want_gate))
                acc = np.array([c['knn_10'] for c in cells]) * 100
                g = [c.get('gate_optical') for c in cells if 'gate_optical' in c]
                gs = f" gate={np.mean(g):.3f}" if g else ""
                print(f"  [{name}] cloud={lv:.2f}: k10={acc.mean():.2f} "
                      f"+/-{acc.std():.2f} (draws {', '.join(f'{a:.2f}' for a in acc)})"
                      f"{gs}", flush=True)
                out['curves'][name][f"{lv:.2f}"] = cells
        finally:
            if original is not None:
                w.model.fusion.forward = original

    run('uni_joint', 'both', wrapper, want_gate=True)
    run('fixed_fusion', 'both', wrapper, force_gate=True, want_gate=True)
    run('optical_only', 'optical', wrapper)
    run(args.baseline_label, 'both', base_wrapper, want_gate=True)

    # SAR is untouched by cloud, so one extraction stands for the whole curve.
    print("\n=== sar_only (cloud-invariant, single extraction) ===", flush=True)
    out['curves']['sar_only'] = {'all': [score(wrapper, 'sar', 0.0, 0)]}
    print(f"  k10={out['curves']['sar_only']['all'][0]['knn_10'] * 100:.2f}",
          flush=True)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(out, f, indent=2)
    print(f"\nWrote {args.output}")


if __name__ == '__main__':
    main()
