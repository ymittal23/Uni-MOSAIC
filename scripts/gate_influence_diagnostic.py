#!/usr/bin/env python
"""
Does the fusion gate actually control how much each modality contributes?

The gate is the interpretability claim of this architecture: under cloud the
optical weight is supposed to fall and the SAR weight to rise. Our cloud sweep
found it inert, and training it directly did not help. Before attributing that
to the objective we check whether the gate can control modality reliance at all.

It probably cannot, because of one line in the fusion block:

    sar_out = sar_tokens + sar_attends_opt(query=sar, key=opt, value=opt)

The SAR stream is a residual sum that already contains optical content, and the
optical stream symmetrically contains SAR. The gate then mixes those two
streams. So w_opt is not "how much optical"; it selects between two streams that
both carry both modalities, and optical reaches the output through the SAR
stream no matter what the gate does.

Three measurements, all on the same batch so they are directly comparable:

gate swing        cosine between the fused embedding with the gate forced fully
                  to optical and fully to SAR. If the gate mattered, these would
                  be nearly unrelated representations and the cosine would be
                  low.

optical leakage   with the gate forced fully to SAR, replace the optical input
                  with another scene's and measure how much the fused embedding
                  moves. If w_opt=0 truly removed optical, the embedding would
                  not move at all and the cosine would be 1.

absence contrast  the same substitution using the model's learned [MISSING_OPT]
                  embedding, which is what genuine absence looks like at
                  inference. This separates "the gate ignores optical" from
                  "optical was replaced by something similar".
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.sen12ms_cached import create_cached_dataloaders
from src.eval.features import load_model_for_eval


def fuse_with_gate(fusion, optical_tokens, sar_tokens, forced=None):
    """
    Re-implementation of GatedFusionHead.forward that allows the gate to be
    overridden. Kept deliberately line-for-line with the original so the
    measurement reflects the deployed model and not an approximation of it.
    """
    opt_n = fusion.norm_opt(optical_tokens)
    sar_n = fusion.norm_sar(sar_tokens)

    opt_ctx, _ = fusion.opt_attends_sar(query=opt_n, key=sar_n, value=sar_n,
                                        need_weights=False)
    sar_ctx, _ = fusion.sar_attends_opt(query=sar_n, key=opt_n, value=opt_n,
                                        need_weights=False)

    opt_out = optical_tokens + opt_ctx
    sar_out = sar_tokens + sar_ctx

    opt_cls, sar_cls = opt_out[:, 0], sar_out[:, 0]
    opt_mean, sar_mean = opt_out[:, 1:].mean(dim=1), sar_out[:, 1:].mean(dim=1)

    gate = torch.softmax(fusion.gate(fusion.norm_gate(
        torch.cat([opt_cls, sar_cls], dim=-1))), dim=-1)
    if forced is not None:
        gate = torch.tensor(forced, device=gate.device, dtype=gate.dtype)
        gate = gate.unsqueeze(0).expand(opt_cls.shape[0], -1)
    w_opt, w_sar = gate[:, 0:1], gate[:, 1:2]

    fused_cls = w_opt * opt_cls + w_sar * sar_cls
    fused_mean = w_opt * opt_mean + w_sar * sar_mean
    fused_cls = fused_cls + fusion.mlp(fusion.norm_mlp(fused_cls))
    fused = torch.cat([fusion.norm_out(fused_cls),
                       fusion.norm_mean(fused_mean)], dim=-1)
    return fused, gate


@torch.no_grad()
def run(model, batch, device):
    sar = batch['sar'].to(device)
    optical = batch['optical'].to(device)

    opt_tok = model.optical_encoder(optical)
    sar_tok = model.sar_encoder(sar)

    def emb(o, s, forced=None):
        f, g = fuse_with_gate(model.fusion, o, s, forced)
        return F.normalize(model.fusion_projection(f), p=2, dim=-1), g

    e_learned, g = emb(opt_tok, sar_tok)
    e_opt_only, _ = emb(opt_tok, sar_tok, forced=[1.0, 0.0])
    e_sar_only, _ = emb(opt_tok, sar_tok, forced=[0.0, 1.0])

    # A different scene's optical, same SAR. Rolling by one keeps the batch
    # statistics identical, so any movement is due to scene content.
    opt_shuf = torch.roll(opt_tok, shifts=1, dims=0)
    e_shuf_gated, _ = emb(opt_shuf, sar_tok, forced=[0.0, 1.0])
    e_shuf_learned, _ = emb(opt_shuf, sar_tok)

    # What genuine absence looks like: the learned placeholder broadcast over
    # every optical token, exactly as _substitute does at inference.
    miss = model.missing_optical.expand_as(opt_tok)
    e_miss_gated, _ = emb(miss, sar_tok, forced=[0.0, 1.0])

    cos = lambda a, b: (a * b).sum(-1)
    return {
        'gate_optical_learned': g[:, 0].mean().item(),
        'gate_swing_cos': cos(e_opt_only, e_sar_only).mean().item(),
        'leak_shuffled_gate_sar': cos(e_sar_only, e_shuf_gated).mean().item(),
        'leak_shuffled_gate_learned': cos(e_learned, e_shuf_learned).mean().item(),
        'leak_missing_gate_sar': cos(e_sar_only, e_miss_gated).mean().item(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint',
                    default='experiments/uni_full/checkpoints/best_bnfix.pt')
    ap.add_argument('--cache-dir', default='data/sen12ms_cache')
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--n-batches', type=int, default=8)
    ap.add_argument('--device', default='cuda')
    ap.add_argument('--out',
                    default='experiments/icvgip_results/gate_influence.json')
    args = ap.parse_args()

    wrapper, _ = load_model_for_eval(args.checkpoint, device=args.device)
    model = wrapper.model
    model.eval()

    loaders = create_cached_dataloaders(
        cache_dir=args.cache_dir, batch_size=args.batch_size,
        num_workers=2, splits=('val',))

    rows = []
    it = iter(loaders['val'])
    for _ in range(args.n_batches):
        rows.append(run(model, next(it), args.device))

    agg = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    agg['checkpoint'] = args.checkpoint
    agg['batches'] = args.n_batches

    print(f"\ncheckpoint: {args.checkpoint}")
    print(f"  learned optical gate weight        {agg['gate_optical_learned']:.4f}")
    print(f"  gate swing, cos(all-opt, all-SAR)  {agg['gate_swing_cos']:+.4f}"
          "   (low means the gate matters)")
    print(f"  optical swapped, gate forced SAR   {agg['leak_shuffled_gate_sar']:+.4f}"
          "   (1.0 means no leakage)")
    print(f"  optical swapped, learned gate      {agg['leak_shuffled_gate_learned']:+.4f}")
    print(f"  optical absent, gate forced SAR    {agg['leak_missing_gate_sar']:+.4f}")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(agg, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == '__main__':
    main()
