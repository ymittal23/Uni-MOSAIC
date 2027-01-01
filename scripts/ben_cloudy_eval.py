"""
Task accuracy on genuinely cloudy BigEarthNet patches (reviewer request).

Probe is trained on clear official-train patches and scored on held-out clear
test patches and on the 4,000 labelled cloud/shadow-listed patches. Modes per
checkpoint share one encoder pass: learned gate, clamped 0.5 gate, optical-only
and SAR-only through the fusion head.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score

sys.path.insert(0, str(Path(__file__).parent.parent))
from scripts.fusion_policy_baselines import fuse
from scripts.ben_cross_region_probe import train_probe, probe_map
from src.eval.features import load_model_for_eval

MODES = ('joint_learned', 'joint_clamped', 'optical', 'sar')


def extract(model, data, dev, bs=96):
    feats = {m: [] for m in MODES}
    gates = []
    o, s = torch.from_numpy(data['o'].astype(np.float32)), torch.from_numpy(data['s'].astype(np.float32))
    with torch.no_grad():
        for i in range(0, len(o), bs):
            opt = F.interpolate(o[i:i + bs].to(dev), size=(224, 224), mode='bilinear', align_corners=False)
            sar = F.interpolate(s[i:i + bs].to(dev), size=(224, 224), mode='bilinear', align_corners=False)
            with torch.autocast('cuda'):
                ot, st = model.optical_encoder(opt), model.sar_encoder(sar)
                f, g = fuse(model.fusion, ot, st,
                            {'joint_learned': None, 'joint_clamped': torch.full((opt.shape[0],), 0.5, device=dev)})
                f['optical'] = model.fusion(ot, model.missing_sar.expand_as(st))[0].float().cpu()
                f['sar'] = model.fusion(model.missing_optical.expand_as(ot), st)[0].float().cpu()
            for m in MODES:
                feats[m].append(f[m].numpy())
            gates.append(g.numpy())
            if i % (bs * 20) == 0:
                print(f'  {i}/{len(o)}', flush=True)
    return {m: np.concatenate(v) for m, v in feats.items()}, float(np.concatenate(gates).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoints', nargs='+', required=True)
    ap.add_argument('--labels', nargs='+', required=True)
    ap.add_argument('--n-seeds', type=int, default=5)
    ap.add_argument('--output', default='experiments/icvgip_results/ben_cloudy_accuracy.json')
    a = ap.parse_args()
    dev = 'cuda'
    data = {}
    for name in ('train', 'test_clear', 'test_cloudy'):
        d = np.load(f'experiments/ben_cloudy_cache/{name}.npz')
        data[name] = {k: d[k] for k in d.files}
        print(name, data[name]['o'].shape, 'label prevalence', data[name]['y'].mean().round(3), flush=True)
    res = {'n': {k: int(len(v['y'])) for k, v in data.items()}, 'models': {}}
    for ck, label in zip(a.checkpoints, a.labels):
        print(f'=== {label} {ck}', flush=True)
        w, _ = load_model_for_eval(ck, device=dev)
        m = w.model.eval()
        F_ = {}
        for split in data:
            F_[split], gate = extract(m, data[split], dev)
            print(f'  {split} mean optical gate {gate:.3f}', flush=True)
            F_[split]['_gate'] = gate
        R = {}
        for mode in MODES:
            ftr, ytr = F_['train'][mode], data['train']['y']
            support = ytr.sum(0)
            vals = {'test_clear': [], 'test_cloudy': []}
            for seed in range(a.n_seeds):
                head, mu, sd = train_probe(ftr, ytr, dev, seed=seed)
                for split in vals:
                    mp, nc = probe_map(head, mu, sd, F_[split][mode], data[split]['y'], support, dev)
                    vals[split].append((mp, nc))
            R[mode] = {sp: {'map': float(np.mean([v[0] for v in vv])),
                            'map_std': float(np.std([v[0] for v in vv])),
                            'n_classes': int(vv[0][1])} for sp, vv in vals.items()}
            print(f"  {mode}: clear {100 * R[mode]['test_clear']['map']:.2f} "
                  f"cloudy {100 * R[mode]['test_cloudy']['map']:.2f}", flush=True)
        R['gate'] = {sp: F_[sp]['_gate'] for sp in data}
        res['models'][label] = R
        json.dump(res, open(a.output, 'w'), indent=1)
        del w, m
        torch.cuda.empty_cache()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
