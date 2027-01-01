"""
Fusion-policy baselines comparing learned calibrated gating against oracle coverage rules and hard mask-switching.

All policies share one checkpoint, the same scenes and the same clouds, and
differ only in how the optical weight w_O is chosen:

  learned      the gate as trained
  clamped      w_O = 0.5
  cov_wX       w_O from the *known* coverage c, no learned gate:
               w(c) = X(1-c) / (X(1-c) + (1-X)), so w(0) = X.
               X=0.50 is the paper's target (1-c)/(2-c); X=0.55 weights the
               sensors by their clean EuroSAT accuracies (95.6 : 78.7);
               larger X trusts clear optical more.
  cov_w0.50_nS the X=0.50 rule with Gaussian noise (std S) on c, standing in
               for an imperfect cloud mask at inference
  optical/sar  the model's own single-sensor modes; a mask-based switch picks
               one of these two per coverage level

Clouds are seeded as in mcnemar_vs_baseline.py (batch size 64, same order), so
learned-gate numbers can be checked against the existing JSON files.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

from scripts.mcnemar_gate import knn_predictions, mcnemar_exact
from src.data.eurosat_paired import EuroSATPairedDataset
from src.eval.cloud_sweep import CloudCorruptor
from src.eval.features import load_model_for_eval

KS = (5, 20)
BS = 64


def cov_gate(c, x):
    a = x * (1.0 - c)
    return a / (a + (1.0 - x))


def fuse(fusion, opt, sar, policies):
    """Fused features for several gate policies from one cross-attention pass."""
    on, sn = fusion.norm_opt(opt), fusion.norm_sar(sar)
    oc, _ = fusion.opt_attends_sar(query=on, key=sn, value=sn, need_weights=False)
    sc, _ = fusion.sar_attends_opt(query=sn, key=on, value=on, need_weights=False)
    o, s = opt + oc, sar + sc
    ocls, scls = o[:, 0], s[:, 0]
    om, sm = o[:, 1:].mean(1), s[:, 1:].mean(1)
    learned = torch.softmax(
        fusion.gate(fusion.norm_gate(torch.cat([ocls, scls], -1))), -1)[:, :1]
    out = {}
    for name, w in policies.items():
        w = learned if w is None else w.view(-1, 1).to(ocls.dtype)
        cls = w * ocls + (1 - w) * scls
        cls = cls + fusion.mlp(fusion.norm_mlp(cls))
        mean = w * om + (1 - w) * sm
        out[name] = torch.cat(
            [fusion.norm_out(cls), fusion.norm_mean(mean)], -1).float().cpu()
    return out, learned.float().cpu()


def cache_split(split, device, limit=None):
    """Native-resolution tensors on the GPU; upsampling is done per batch.

    Threaded reads instead of DataLoader workers: forked workers deadlock
    against the already-initialised CUDA context on this machine.
    """
    from concurrent.futures import ThreadPoolExecutor
    ds = EuroSATPairedDataset(split=split, image_size=64, with_display=False)
    idx = list(range(len(ds)))
    if limit:
        idx = idx[:limit]
    with ThreadPoolExecutor(32) as ex:
        items = list(ex.map(ds.__getitem__, idx))
    o = torch.stack([b['optical'] for b in items]).to(device)
    s = torch.stack([b['sar'] for b in items]).to(device)
    y = np.array([int(b['label']) for b in items])
    print(f'  cached {split}: {o.shape}', flush=True)
    return o, s, y


def up(x):
    return F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoints', nargs='+', required=True)
    ap.add_argument('--labels', nargs='+', required=True)
    ap.add_argument('--levels', default='0.0,0.25,0.5,0.75,0.9,1.0')
    ap.add_argument('--draws', type=int, default=3)
    ap.add_argument('--limit', type=int, default=None, help='smoke test only')
    ap.add_argument('--output', required=True)
    a = ap.parse_args()
    dev = 'cuda'
    levels = [float(x) for x in a.levels.split(',')]
    cor = CloudCorruptor('experiments/cloud_bank/cloud_bank.npz', dev, split='eval')
    data = {s: cache_split(s, dev, a.limit) for s in ('train', 'test')}
    print({k: v[0].shape for k, v in data.items()}, flush=True)
    res = {'levels': levels, 'draws': a.draws, 'ks': KS, 'models': {}}

    for ck, label in zip(a.checkpoints, a.labels):
        w, _ = load_model_for_eval(ck, device=dev)
        m = w.model.eval()

        @torch.no_grad()
        def extract(split, level, draw):
            o, s, y = data[split]
            sid = 0 if split == 'train' else 1
            seed = 1000 * draw + int(level * 100) + sid
            nrng = np.random.RandomState(777 + seed)
            feats, gates = {}, []
            for bi, i in enumerate(range(0, len(y), BS)):
                opt, sar = up(o[i:i + BS]), up(s[i:i + BS])
                n = opt.shape[0]
                c = torch.zeros(n, device=dev)
                if level > 0:
                    # Same draw as CloudCorruptor.make_fn, but keep coverage.
                    idx = cor.indices_for(level, n, seed + bi)
                    al = cor.alpha[idx].to(dev).unsqueeze(1)
                    ra = cor.radiance[idx].to(dev)
                    if al.shape[-1] != 224:
                        al, ra = up(al), up(ra)
                    opt = (al * ra + (1 - al) * opt).clamp(0, 1)
                    c = torch.from_numpy(cor.coverage[idx]).to(dev).clamp(0, 1)
                pol = {'learned': None, 'clamped': torch.full((n,), 0.5, device=dev)}
                for x in (0.5, 0.55, 0.65, 0.8):
                    pol[f'cov_w{x:.2f}'] = cov_gate(c, x)
                for sd in (0.1, 0.2):
                    e = torch.from_numpy(nrng.randn(n).astype(np.float32)).to(dev)
                    pol[f'cov_w0.50_n{sd}'] = cov_gate((c + sd * e).clamp(0, 1), 0.5)
                with torch.autocast('cuda'):
                    ot, st = m.optical_encoder(opt), m.sar_encoder(sar)
                    f, g = fuse(m.fusion, ot, st, pol)
                    f['optical'] = m.fusion(ot, m.missing_sar.expand_as(st))[0].float().cpu()
                    f['sar'] = m.fusion(m.missing_optical.expand_as(ot), st)[0].float().cpu()
                for k, v in f.items():
                    feats.setdefault(k, []).append(v)
                gates.append(g)
            return ({k: torch.cat(v).numpy() for k, v in feats.items()},
                    float(torch.cat(gates).mean()))

        R = {}
        sar_ok = None
        for lv in levels:
            cells = []
            for d in range(1 if lv == 0 else a.draws):
                tr, _ = extract('train', lv, d)
                te, gate = extract('test', lv, d)
                ytr, yte = data['train'][2], data['test'][2]
                ok = {}
                for p in te:
                    pr = knn_predictions(tr[p], ytr, te[p], KS)
                    ok[p] = {k: pr[k] == yte for k in KS}
                if lv == 0:
                    sar_ok = ok['sar']
                elif sar_ok is not None:
                    ok['sar'] = sar_ok
                cell = {'gate': gate, 'acc': {}, 'learned_vs': {}}
                for p in ok:
                    cell['acc'][p] = {k: float(ok[p][k].mean()) for k in KS}
                    if p != 'learned':
                        cell['learned_vs'][p] = {
                            k: mcnemar_exact(ok['learned'][k], ok[p][k]) for k in KS}
                cells.append(cell)
                print(f"[{label}] c={lv:.2f} d={d} gate={gate:.3f} " + ' '.join(
                    f"{p}={100 * v[5]:.2f}" for p, v in cell['acc'].items()), flush=True)
            R[f'{lv:.2f}'] = cells
        res['models'][label] = R
        with open(a.output, 'w') as fh:
            json.dump(res, fh, indent=1)
        del w, m
        torch.cuda.empty_cache()
    print('DONE', flush=True)


if __name__ == '__main__':
    main()
