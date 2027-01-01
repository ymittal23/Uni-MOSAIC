"""
Build a bank of real cloud masks and cloud radiance from Sen12MS-CR.

Sen12MS-CR ships cloudy and cloud-free versions of the *same* Sentinel-2 scene,
so the cloud alpha can be derived from the difference between them rather than
from a heuristic cloud detector. That makes the resulting masks ground truth
for this data, and preserves real cloud morphology and radiance.

The bank is later composited onto EuroSAT scenes at controlled coverage, which
is what lets the cloud-degradation sweep have both a real cloud appearance and
a controlled x-axis.

Only the spring split has s2_cloudy on disk (the other seasons' cloudy archives
were never downloaded), which is ample: 29,117 matched pairs.

Output: experiments/cloud_bank/cloud_bank.npz
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import tifffile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.sen12ms import S2_BANDS_12

VISIBLE = [1, 2, 3]  # B2, B3, B4 after the 12-band selection


def load_ms12(path, size):
    img = tifffile.imread(path).astype(np.float32)
    if img.ndim == 3 and img.shape[2] < img.shape[0]:
        img = np.transpose(img, (2, 0, 1))
    if img.shape[0] >= 13:
        img = img[S2_BANDS_12]
    img = np.clip(img / 10000.0, 0, 1)
    if img.shape[1] != size:
        import cv2
        out = np.zeros((img.shape[0], size, size), dtype=np.float32)
        for c in range(img.shape[0]):
            out[c] = cv2.resize(img[c], (size, size), interpolation=cv2.INTER_LINEAR)
        img = out
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='data/sen12ms_cr')
    ap.add_argument('--size', type=int, default=224)
    ap.add_argument('--num-candidates', type=int, default=4000,
                    help='Pairs to scan when filling the coverage bins')
    ap.add_argument('--per-bin', type=int, default=24,
                    help='Entries to keep per coverage decile')
    ap.add_argument('--tau', type=float, default=0.20,
                    help='Visible-reflectance jump treated as fully opaque cloud')
    ap.add_argument('--output-dir', default='experiments/cloud_bank')
    ap.add_argument('--seed', type=int, default=42)
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    cloudy_root = os.path.join(args.root, 'ROIs1158_spring_s2_cloudy')
    clean_root = os.path.join(args.root, 'ROIs1158_spring_s2')

    cloudy_files = sorted(glob.glob(os.path.join(cloudy_root, '*', '*.tif')))
    print(f"Found {len(cloudy_files)} cloudy patches")

    rng = np.random.RandomState(args.seed)
    rng.shuffle(cloudy_files)

    # 10 coverage bins spanning 0-100% cloud
    edges = np.linspace(0.0, 1.0, 11)
    bins = {i: [] for i in range(10)}
    coverages_seen = []

    scanned = 0
    for cpath in cloudy_files:
        if scanned >= args.num_candidates:
            break
        stem = os.path.basename(cpath)
        # ROIs1158_spring_s2_cloudy_147_p494.tif -> ROIs1158_spring_s2_147_p494.tif
        clean_name = stem.replace('_s2_cloudy_', '_s2_')
        sub = os.path.basename(os.path.dirname(cpath)).replace('s2_cloudy_', 's2_')
        clean_path = os.path.join(clean_root, sub, clean_name)
        if not os.path.exists(clean_path):
            continue

        scanned += 1
        try:
            cloudy = load_ms12(cpath, args.size)
            clean = load_ms12(clean_path, args.size)
        except Exception:
            continue

        # Ground-truth alpha from the visible-brightness increase
        b_cloudy = cloudy[VISIBLE].mean(axis=0)
        b_clean = clean[VISIBLE].mean(axis=0)
        alpha = np.clip((b_cloudy - b_clean) / args.tau, 0.0, 1.0)

        coverage = float((alpha > 0.5).mean())
        coverages_seen.append(coverage)

        b = min(int(coverage * 10), 9)
        if len(bins[b]) < args.per_bin:
            bins[b].append({
                'alpha': alpha.astype(np.float16),
                'radiance': cloudy.astype(np.float16),
                'coverage': coverage,
            })

        if scanned % 500 == 0:
            filled = {k: len(v) for k, v in bins.items()}
            print(f"  scanned {scanned}: bin fill {filled}", flush=True)
        if all(len(v) >= args.per_bin for v in bins.values()):
            print(f"  all bins full after {scanned} scans")
            break

    entries = [e for b in range(10) for e in bins[b]]
    if not entries:
        raise RuntimeError("No cloud bank entries collected")

    alphas = np.stack([e['alpha'] for e in entries])
    radiances = np.stack([e['radiance'] for e in entries])
    coverages = np.array([e['coverage'] for e in entries], dtype=np.float32)

    out_path = os.path.join(args.output_dir, 'cloud_bank.npz')
    np.savez_compressed(out_path, alpha=alphas, radiance=radiances, coverage=coverages)

    hist = np.histogram(coverages_seen, bins=edges)[0].tolist()
    stats = {
        'n_entries': int(len(entries)),
        'n_scanned': int(scanned),
        'per_bin_target': args.per_bin,
        'bin_counts': {str(b): len(bins[b]) for b in range(10)},
        'tau': args.tau,
        'size': args.size,
        'coverage_min': float(coverages.min()),
        'coverage_max': float(coverages.max()),
        'coverage_mean': float(coverages.mean()),
        'scanned_coverage_histogram': hist,
        'scanned_coverage_bin_edges': edges.tolist(),
    }
    with open(os.path.join(args.output_dir, 'cloud_bank_stats.json'), 'w') as f:
        json.dump(stats, f, indent=2)

    print(f"\nBank: {len(entries)} entries, coverage "
          f"{coverages.min():.2f}-{coverages.max():.2f}")
    print(f"Per-bin counts: {stats['bin_counts']}")
    print(f"Natural coverage histogram over {scanned} scanned pairs: {hist}")
    print(f"Wrote {out_path} "
          f"({os.path.getsize(out_path) / 1e6:.0f} MB)")


if __name__ == '__main__':
    main()
