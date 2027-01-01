"""
Native-cloud validation of the gate.

The cloud sweep in the paper composites harvested cloud fields onto clear scenes.
That buys a controlled x-axis at the cost of realism: composited cloud shares the
scene's own acquisition, so it differs from a genuine cloudy overpass in
atmospheric scattering, adjacency effects and date. This script asks whether the
gate behaviour we report survives on *genuinely* cloudy acquisitions.

Sen12MS-CR ships a real cloudy acquisition alongside every clear scene, so no
compositing is involved here at all. Two quantities are measured per model:

  gate      the optical gate weight on the natively cloudy scene
  fidelity  cosine similarity between the fused embedding of the cloudy scene
            and the fused embedding of its own clear counterpart

Fidelity needs no labels: the clear-input embedding of the same location is the
target the model should recover when optical is obscured. The clamped control
reruns the identical weights with the gate forced to 0.5, so any difference is
attributable to gate adaptivity alone, exactly as in the composited sweep.

Both fused embeddings are computed with the same SAR scene, so a gate that
closes pulls fidelity up whether or not anything about the scene is recovered.
Two reference points bound that effect:

  fidelity_sar_only  the cloudy side replaced by the optical absence token, i.e.
                     what discarding optical outright scores
  fidelity_optical   optical encoder alone, cloudy against clear, with no SAR
                     shared between the two sides

Per-bin alpha statistics show what the lowest coverage bin actually contains:
coverage counts only pixels with alpha > 0.5, so thin haze and the date change
between the two acquisitions both land in the "clear" bin.

Contamination control: the cloud bank scanned the first files of a seed-42
shuffle of the spring cloudy patches. We reproduce that shuffle and skip a
superset of everything it touched, so no cloud field here was seen in training
or in the composited sweep.

Output: experiments/icvgip_results/native_cloud.json
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scripts.build_cloud_bank import VISIBLE, load_ms12
from src.eval.cloud_sweep import force_uniform_gate
from src.eval.features import load_model_for_eval

import tifffile


def normalize_sar(img):
    """Matches Sen12MSCRDataset._normalize_sar: dB in [-25, 0] mapped to [0, 1]."""
    return np.clip((img + 25.0) / 25.0, 0.0, 1.0)


def load_sar(path, size):
    img = tifffile.imread(path).astype(np.float32)
    if img.ndim == 2:
        img = img[None]
    if img.ndim == 3 and img.shape[2] < img.shape[0]:
        img = np.transpose(img, (2, 0, 1))
    img = img[:2]
    if img.shape[0] < 2:
        img = np.repeat(img, 2, axis=0)[:2]
    img = normalize_sar(img)
    if img.shape[1] != size:
        import cv2
        out = np.zeros((img.shape[0], size, size), dtype=np.float32)
        for c in range(img.shape[0]):
            out[c] = cv2.resize(img[c], (size, size),
                                interpolation=cv2.INTER_LINEAR)
        img = out
    return img


def build_triples(root, skip_first, limit, seed=42):
    """Held-out (cloudy, clear, sar) paths, skipping everything the bank saw."""
    cloudy_root = os.path.join(root, 'ROIs1158_spring_s2_cloudy')
    clean_root = os.path.join(root, 'ROIs1158_spring_s2')
    sar_root = os.path.join(root, 'ROIs1158_spring_s1')

    files = sorted(glob.glob(os.path.join(cloudy_root, '*', '*.tif')))
    rng = np.random.RandomState(seed)
    rng.shuffle(files)
    files = files[skip_first:]

    triples = []
    for cpath in files:
        stem = os.path.basename(cpath)
        sub = os.path.basename(os.path.dirname(cpath))
        clean_path = os.path.join(clean_root, sub.replace('s2_cloudy_', 's2_'),
                                  stem.replace('_s2_cloudy_', '_s2_'))
        sar_path = os.path.join(sar_root, sub.replace('s2_cloudy_', 's1_'),
                                stem.replace('_s2_cloudy_', '_s1_'))
        if os.path.exists(clean_path) and os.path.exists(sar_path):
            triples.append((cpath, clean_path, sar_path))
        if len(triples) >= limit:
            break
    return triples


class NativeCloudDataset(Dataset):
    def __init__(self, triples, size=224, tau=0.20):
        self.triples = triples
        self.size = size
        self.tau = tau

    def __len__(self):
        return len(self.triples)

    def __getitem__(self, i):
        cpath, clean_path, sar_path = self.triples[i]
        try:
            cloudy = load_ms12(cpath, self.size)
            clean = load_ms12(clean_path, self.size)
            sar = load_sar(sar_path, self.size)
        except Exception:
            return None

        # Ground-truth alpha from the visible-brightness increase, identical to
        # the bank builder, so native coverage is on the same scale as the
        # composited sweep's x-axis.
        alpha = np.clip((cloudy[VISIBLE].mean(0) - clean[VISIBLE].mean(0))
                        / self.tau, 0.0, 1.0)
        coverage = float((alpha > 0.5).mean())
        haze = float(((alpha > 0.0) & (alpha <= 0.5)).mean())
        # Reflectance change outside the cloud mask, across all twelve bands:
        # what the two acquisition dates differ by where no cloud is detected.
        clear_px = alpha <= 0.0
        date_shift = (float(np.abs(cloudy - clean)[:, clear_px].mean())
                      if clear_px.any() else float('nan'))

        return {
            'cloudy': torch.from_numpy(cloudy),
            'clean': torch.from_numpy(clean),
            'sar': torch.from_numpy(sar),
            'coverage': torch.tensor(coverage, dtype=torch.float32),
            'alpha_mean': torch.tensor(float(alpha.mean()), dtype=torch.float32),
            'haze_frac': torch.tensor(haze, dtype=torch.float32),
            'date_shift': torch.tensor(date_shift, dtype=torch.float32),
        }


def collate(batch):
    batch = [b for b in batch if b is not None]
    if not batch:
        return None
    return {k: torch.stack([b[k] for b in batch]) for k in batch[0]}


@torch.no_grad()
def encode(model, sar, cloudy, clean):
    """Encoder tokens, which dominate cost, so they are computed once."""
    return (model.sar_encoder(sar),
            model.optical_encoder(cloudy),
            model.optical_encoder(clean))


@torch.no_grad()
def fuse(model, sar_tok, cloudy_tok, clean_tok):
    """Gate on the cloudy scene, and fidelity of cloudy against clear fusion."""
    fused_cloudy, gate = model.fusion(cloudy_tok, sar_tok)
    fused_clean, _ = model.fusion(clean_tok, sar_tok)

    e_cloudy = F.normalize(model.fusion_projection(fused_cloudy), p=2, dim=-1)
    e_clean = F.normalize(model.fusion_projection(fused_clean), p=2, dim=-1)
    fidelity = (e_cloudy * e_clean).sum(-1)
    return gate[:, 0].float(), fidelity.float()


@torch.no_grad()
def reference_fidelities(model, sar_tok, cloudy_tok, clean_tok):
    """SAR-only and optical-encoder fidelity against the same clear target."""
    absent = torch.ones(cloudy_tok.shape[0], dtype=torch.bool,
                        device=cloudy_tok.device)
    no_opt = model._substitute(cloudy_tok, absent, model.missing_optical)
    fused_sar, _ = model.fusion(no_opt, sar_tok)
    fused_clean, _ = model.fusion(clean_tok, sar_tok)
    e_sar = F.normalize(model.fusion_projection(fused_sar), p=2, dim=-1)
    e_clean = F.normalize(model.fusion_projection(fused_clean), p=2, dim=-1)
    fid_sar = (e_sar * e_clean).sum(-1)

    o_cloudy = F.normalize(model.project_optical(cloudy_tok[:, 0]), p=2, dim=-1)
    o_clean = F.normalize(model.project_optical(clean_tok[:, 0]), p=2, dim=-1)
    fid_opt = (o_cloudy * o_clean).sum(-1)
    return fid_sar.float(), fid_opt.float()


def summarize(cov, vals, edges):
    """Per-bin mean of `vals` against native coverage."""
    out = []
    for lo, hi in edges:
        m = (cov >= lo) & (cov < hi)
        n = int(m.sum())
        out.append({
            'coverage_lo': lo, 'coverage_hi': hi, 'n': n,
            'mean': float(np.nanmean(vals[m])) if n else None,
            'std': float(np.nanstd(vals[m])) if n else None,
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='data/sen12ms_cr')
    ap.add_argument('--skip-first', type=int, default=4000,
                    help='Superset of the files the cloud bank scanned (787)')
    ap.add_argument('--limit', type=int, default=6000)
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--num-workers', type=int, default=3,
                    help='Kept low: this volume sustains only ~170 IOPS')
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out',
                    default='experiments/icvgip_results/native_cloud_v2.json')
    args = ap.parse_args()

    checkpoints = {
        'dropout_only': 'experiments/uni_full/checkpoints/best_bnfix.pt',
        'dropout_cont_20ep': 'experiments/uni_dropout_cont_s0/checkpoints/best_bnfix.pt',
        'cloud_augmented': 'experiments/uni_cloudaug2/checkpoints/best.pt',
        'gate_supervised_s0': 'experiments/uni_gatesup/checkpoints/best.pt',
        'gate_supervised_s1': 'experiments/uni_gatesup_s1/checkpoints/best.pt',
        'gate_supervised_s2': 'experiments/uni_gatesup_s2/checkpoints/best.pt',
    }

    print(f"Collecting held-out native cloudy triples "
          f"(skipping first {args.skip_first} of the seed-42 shuffle)",
          flush=True)
    triples = build_triples(args.root, args.skip_first, args.limit)
    print(f"  {len(triples)} triples", flush=True)

    ds = NativeCloudDataset(triples)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False,
                        num_workers=args.num_workers, collate_fn=collate,
                        pin_memory=True)

    edges = [(0.0, 0.001), (0.001, 0.15), (0.15, 0.35), (0.35, 0.55),
             (0.55, 0.75), (0.75, 0.95), (0.95, 1.01)]

    # One pass over disk per model would be wasteful, so cache the decoded
    # batches on the GPU-side loop instead: iterate once, score every model.
    models = {}
    for label, path in checkpoints.items():
        if not os.path.exists(path):
            print(f"  [skip] {label}: {path} missing", flush=True)
            continue
        wrapper, _ = load_model_for_eval(path, device=args.device)
        models[label] = wrapper.model.eval()
        print(f"  loaded {label}", flush=True)

    acc = {label: {'gate': [], 'fidelity': [], 'fidelity_clamped': [],
                   'fidelity_sar_only': [], 'fidelity_optical': []}
           for label in models}
    coverages = []
    scene_stats = {'alpha_mean': [], 'haze_frac': [], 'date_shift': []}

    n_seen = 0
    for bi, batch in enumerate(loader):
        if batch is None:
            continue
        sar = batch['sar'].to(args.device, non_blocking=True)
        cloudy = batch['cloudy'].to(args.device, non_blocking=True)
        clean = batch['clean'].to(args.device, non_blocking=True)
        coverages.append(batch['coverage'].numpy())
        for key in scene_stats:
            scene_stats[key].append(batch[key].numpy())

        for label, model in models.items():
            with torch.autocast('cuda', enabled=(args.device == 'cuda')):
                toks = encode(model, sar, cloudy, clean)
                gate, fid = fuse(model, *toks)
                fid_s, fid_o = reference_fidelities(model, *toks)
                # Same weights and same tokens, gate forced to 0.5, so the
                # difference isolates adaptivity.
                original = force_uniform_gate(model)
                _, fid_c = fuse(model, *toks)
                model.fusion.forward = original

            acc[label]['gate'].append(gate.cpu().numpy())
            acc[label]['fidelity'].append(fid.cpu().numpy())
            acc[label]['fidelity_clamped'].append(fid_c.cpu().numpy())
            acc[label]['fidelity_sar_only'].append(fid_s.cpu().numpy())
            acc[label]['fidelity_optical'].append(fid_o.cpu().numpy())

        n_seen += sar.shape[0]
        if (bi + 1) % 20 == 0:
            print(f"  {n_seen} scenes", flush=True)

    cov = np.concatenate(coverages)
    results = {
        'n_scenes': int(cov.shape[0]),
        'skip_first': args.skip_first,
        'coverage_histogram': np.histogram(cov, bins=np.linspace(0, 1, 11))[0].tolist(),
        'scene_stats': {key: summarize(cov, np.concatenate(v), edges)
                        for key, v in scene_stats.items()},
        'models': {},
    }
    for label in models:
        g = np.concatenate(acc[label]['gate'])
        f = np.concatenate(acc[label]['fidelity'])
        fc = np.concatenate(acc[label]['fidelity_clamped'])
        fs = np.concatenate(acc[label]['fidelity_sar_only'])
        fo = np.concatenate(acc[label]['fidelity_optical'])
        results['models'][label] = {
            'checkpoint': checkpoints[label],
            'gate_curve': summarize(cov, g, edges),
            'fidelity_curve': summarize(cov, f, edges),
            'fidelity_clamped_curve': summarize(cov, fc, edges),
            'fidelity_sar_only_curve': summarize(cov, fs, edges),
            'fidelity_optical_curve': summarize(cov, fo, edges),
            'gate_mean': float(g.mean()),
            'fidelity_mean': float(f.mean()),
            'fidelity_clamped_mean': float(fc.mean()),
            'fidelity_sar_only_mean': float(fs.mean()),
            'fidelity_optical_mean': float(fo.mean()),
            'adaptive_minus_clamped': float((f - fc).mean()),
            'adaptive_minus_sar_only': float((f - fs).mean()),
        }

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(results, fh, indent=2)

    print(f"\nWrote {args.out}")
    for label, r in results['models'].items():
        print(f"  {label:22s} gate={r['gate_mean']:.3f} "
              f"fid={r['fidelity_mean']:.4f} "
              f"clamped={r['fidelity_clamped_mean']:.4f} "
              f"sar_only={r['fidelity_sar_only_mean']:.4f} "
              f"optical={r['fidelity_optical_mean']:.4f} "
              f"delta={r['adaptive_minus_clamped']:+.4f}")
    print("\nPer-bin scene statistics (alpha mean / haze fraction / date shift):")
    for a, h, d in zip(*(results['scene_stats'][k]
                         for k in ('alpha_mean', 'haze_frac', 'date_shift'))):
        if not a['n']:
            continue
        print(f"  [{a['coverage_lo']:.3f}, {a['coverage_hi']:.3f}) n={a['n']}: "
              f"{a['mean']:.3f} / {h['mean']:.3f} / {d['mean']:.4f}")


if __name__ == '__main__':
    main()
