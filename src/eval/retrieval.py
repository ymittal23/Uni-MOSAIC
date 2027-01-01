"""
Cross-modal retrieval under difficulty that actually discriminates.

Retrieval on a small in-distribution gallery saturates near 100% and separates
nothing, so this evaluates three axes that keep the task hard:

  1. Gallery size. Recall is reported as the gallery grows, since R@1 against
     128 distractors and R@1 against 12,000 are very different claims.
  2. Distribution shift. EuroSAT is a different sensor pipeline, geography and
     resolution from the Sen12MS-CR pretraining data, so it measures transfer
     rather than memorization.
  3. Cloud-corrupted queries. The optical query is degraded with real cloud,
     which is the operationally realistic failure case.

Note on 'held-out': the model is pretrained on all four Sen12MS-CR seasons, so
no season is genuinely unseen. The Sen12MS-CR numbers are therefore reported
as held-out *samples* (the loader's test split), and EuroSAT provides the
genuinely out-of-distribution measurement.

Usage:
    python -m src.eval.retrieval --checkpoint <path> --output <json>
"""

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent.parent))

from src.data.eurosat_paired import EuroSATPairedDataset
from src.data.sen12ms import create_dataloaders
from src.eval.features import load_model_for_eval


@torch.no_grad()
def embed_both(wrapper, loader, device, corrupt_fn=None, max_samples=None):
    """Collect L2-normalized optical and SAR embeddings for paired scenes."""
    opt_emb, sar_emb = [], []
    seen = 0

    for batch in loader:
        optical = batch['optical'].to(device, non_blocking=True)
        sar = batch['sar'].to(device, non_blocking=True)
        if corrupt_fn is not None:
            optical = corrupt_fn(optical, batch)

        with torch.autocast('cuda', enabled=(device == 'cuda')):
            if wrapper.is_uni:
                out = wrapper.model(sar, optical, return_features=False,
                                    compute_gial=False, modality='both',
                                    apply_modality_dropout=False)
            else:
                out = wrapper.model(sar, optical, compute_miacl=False)
        opt_emb.append(F.normalize(out['optical_embeddings'].float(), dim=-1).cpu())
        sar_emb.append(F.normalize(out['sar_embeddings'].float(), dim=-1).cpu())

        seen += optical.shape[0]
        if max_samples and seen >= max_samples:
            break

    return torch.cat(opt_emb)[:max_samples], torch.cat(sar_emb)[:max_samples]


def retrieval_metrics(query: torch.Tensor, gallery: torch.Tensor,
                      ks=(1, 5, 10)) -> dict:
    """
    Recall@k and median rank for query[i] -> gallery[i].

    Ranks are computed by counting gallery entries scoring above the true
    match, which avoids materializing a full sort of the similarity matrix.
    """
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    q, g = query.to(device), gallery.to(device)

    ranks = []
    chunk = 1024
    for start in range(0, q.shape[0], chunk):
        sim = q[start:start + chunk] @ g.T
        idx = torch.arange(start, min(start + chunk, q.shape[0]), device=device)
        true_score = sim[torch.arange(sim.shape[0], device=device), idx].unsqueeze(1)
        ranks.append((sim > true_score).sum(dim=1) + 1)
    ranks = torch.cat(ranks).float()

    out = {f'R@{k}': float((ranks <= k).float().mean()) for k in ks}
    out['median_rank'] = float(ranks.median())
    out['mean_rank'] = float(ranks.mean())
    out['gallery_size'] = int(g.shape[0])
    return out


def sweep_gallery(opt_emb, sar_emb, sizes, seed=42) -> dict:
    """Recall as a function of gallery size, averaged over disjoint subsets."""
    n = opt_emb.shape[0]
    rng = np.random.RandomState(seed)
    results = {}

    for size in sizes:
        size = min(size, n)
        # Average over several disjoint draws so a small gallery is not a
        # single lucky subset
        n_trials = max(1, min(10, n // size))
        perm = rng.permutation(n)
        o2s, s2o = [], []
        for t in range(n_trials):
            sel = perm[t * size:(t + 1) * size]
            if len(sel) < size:
                break
            o = opt_emb[sel]
            s = sar_emb[sel]
            o2s.append(retrieval_metrics(o, s))
            s2o.append(retrieval_metrics(s, o))
        if not o2s:
            continue
        results[str(size)] = {
            'optical_to_sar': {k: float(np.mean([r[k] for r in o2s])) for k in o2s[0]},
            'sar_to_optical': {k: float(np.mean([r[k] for r in s2o])) for k in s2o[0]},
            'n_trials': len(o2s),
        }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--bank', default='experiments/cloud_bank/cloud_bank.npz')
    ap.add_argument('--ms-root', default='data/eurosat/EuroSAT_MS')
    ap.add_argument('--sar-root', default='data/eurosat_sar/EuroSAT-SAR')
    ap.add_argument('--sen12ms-root', default='data/sen12ms_cr')
    ap.add_argument('--gallery-sizes', default='128,512,2048,8192')
    ap.add_argument('--max-samples', type=int, default=8192)
    ap.add_argument('--cloud-levels', default='0.25,0.5,0.75,1.0')
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--num-workers', type=int, default=8)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--output', default='experiments/icvgip_results/retrieval.json')
    args = ap.parse_args()

    sizes = [int(x) for x in args.gallery_sizes.split(',')]
    cloud_levels = [float(x) for x in args.cloud_levels.split(',') if x]

    print(f"Loading {args.checkpoint}")
    wrapper, meta = load_model_for_eval(args.checkpoint, device=args.device)
    results = {'meta': meta, 'gallery_sizes': sizes}

    # --- In-distribution: Sen12MS-CR held-out samples ---
    print("\n=== Sen12MS-CR test split (held-out samples, in-distribution) ===")
    loaders = create_dataloaders(
        root_dir=args.sen12ms_root, batch_size=args.batch_size,
        image_size=224, num_workers=args.num_workers,
        task='pretrain', optical_channels=12, season='all')
    o, s = embed_both(wrapper, loaders['test'], args.device,
                      max_samples=args.max_samples)
    print(f"  embedded {o.shape[0]} pairs")
    results['sen12ms_test'] = sweep_gallery(o, s, sizes)
    for size, r in results['sen12ms_test'].items():
        print(f"  gallery {size:>5}: O->S R@1={r['optical_to_sar']['R@1'] * 100:.2f} "
              f"S->O R@1={r['sar_to_optical']['R@1'] * 100:.2f}")

    # --- Out-of-distribution: EuroSAT ---
    print("\n=== EuroSAT paired (out-of-distribution) ===")
    ds = EuroSATPairedDataset(
        ms_root=args.ms_root, sar_root=args.sar_root, split='test',
        image_size=224, optical_channels=12, with_display=False)
    eurosat_loader = torch.utils.data.DataLoader(
        ds, batch_size=args.batch_size, shuffle=False,
        num_workers=args.num_workers, pin_memory=True)
    o_e, s_e = embed_both(wrapper, eurosat_loader, args.device)
    print(f"  embedded {o_e.shape[0]} pairs")
    results['eurosat'] = sweep_gallery(o_e, s_e, sizes)
    for size, r in results['eurosat'].items():
        print(f"  gallery {size:>5}: O->S R@1={r['optical_to_sar']['R@1'] * 100:.2f} "
              f"S->O R@1={r['sar_to_optical']['R@1'] * 100:.2f}")

    # --- Cloud-corrupted optical queries ---
    if cloud_levels and os.path.exists(args.bank):
        from src.eval.cloud_sweep import CloudCorruptor
        print("\n=== Cloud-corrupted optical queries (EuroSAT) ===")
        corruptor = CloudCorruptor(args.bank, args.device)
        results['eurosat_cloudy'] = {}
        for lv in cloud_levels:
            o_c, s_c = embed_both(wrapper, eurosat_loader, args.device,
                                  corrupt_fn=corruptor.make_fn(lv))
            sweep = sweep_gallery(o_c, s_c, sizes)
            results['eurosat_cloudy'][str(lv)] = sweep
            biggest = str(min(max(sizes), o_c.shape[0]))
            if biggest in sweep:
                r = sweep[biggest]
                print(f"  cloud={lv:.2f} gallery {biggest}: "
                      f"O->S R@1={r['optical_to_sar']['R@1'] * 100:.2f} "
                      f"S->O R@1={r['sar_to_optical']['R@1'] * 100:.2f}")
    else:
        print("\n(skipping cloud-corrupted queries: no bank)")

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w') as f:
        json.dump(results, f, indent=2)
    print(f"\nWrote {args.output}")


if __name__ == '__main__':
    main()
