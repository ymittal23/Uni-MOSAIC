#!/usr/bin/env python
"""
Aggregate the cloud-augmented replicates into numbers with error bars.

Two claims in the paper depend on a single training run each, and both are
reported to three decimal places. This script replaces them with a mean and a
spread over seeds so that a reader can tell which digits mean anything.

  gate swing      the optical gate at clear sky minus the optical gate at
                  near-total overcast, on held-out cloud fields. The paper's
                  central figure. Reported per seed and aggregated.

  accuracy gain   cloud-augmented k-NN accuracy minus the dropout-only
                  baseline's, at each coverage level. This is the claim that the
                  repaired gate buys something, so it is the one most worth
                  knowing the variance of.

We deliberately do not average the two arms of the interpretability comparison
(learned gate against a gate clamped to a constant). That comparison is between
configurations of the *same* weights, so it is unaffected by training seed and
its sign was consistent everywhere we measured it.
"""

import argparse
import json
import os

import numpy as np


def load(path):
    if not os.path.exists(path):
        print(f"[skip] missing {path}")
        return None
    with open(path) as f:
        return json.load(f)


def gate_swings(gate_json):
    """Clear-sky gate, overcast gate and their difference, per label."""
    out = {}
    for label, row in gate_json.items():
        curve = row.get('curve') or []
        if len(curve) < 2:
            continue
        clear = curve[0]['gate_optical']
        overcast = curve[-1]['gate_optical']
        out[label] = {
            'clear': clear,
            'overcast': overcast,
            'swing': overcast - clear,
            'missing_token': row.get('gate_missing_optical'),
            # Monotonicity is the qualitative claim, so check it rather than
            # inferring it from the endpoints: a curve could share endpoints with
            # a monotone one while wandering in between.
            'monotone_decreasing': all(
                b['gate_optical'] <= a['gate_optical'] + 1e-6
                for a, b in zip(curve, curve[1:])),
        }
    return out


def sweep_gains(sweeps):
    """Per-level accuracy of the fused model, and its gain over the baseline."""
    per_seed = {}
    for path, d in sweeps:
        if d is None:
            continue
        curves = d.get('curves', {})
        model = curves.get('uni_joint')
        base = curves.get('dropout_only') or curves.get('dsaa_late_concat')
        if model is None:
            continue
        seed_row = {}
        for i, pt in enumerate(model):
            lvl = pt['level']
            acc = 100 * pt['knn']
            row = {'knn': acc, 'gate_optical': pt.get('gate_optical')}
            if base is not None and i < len(base):
                row['baseline_knn'] = 100 * base[i]['knn']
                row['gain'] = acc - 100 * base[i]['knn']
            seed_row[lvl] = row
        per_seed[os.path.basename(path)] = seed_row
    return per_seed


def summarize(per_seed, field):
    """mean/std across seeds at each coverage level."""
    levels = sorted({l for r in per_seed.values() for l in r})
    out = {}
    for l in levels:
        vals = [r[l][field] for r in per_seed.values()
                if l in r and r[l].get(field) is not None]
        if vals:
            out[l] = {'mean': float(np.mean(vals)), 'std': float(np.std(vals)),
                      'n': len(vals), 'values': [float(v) for v in vals]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate', default='experiments/icvgip_results/gate_response_seeds.json')
    ap.add_argument('--sweeps', nargs='+', default=[])
    ap.add_argument('--out', default='experiments/icvgip_results/seed_aggregate.json')
    args = ap.parse_args()

    result = {}

    gate = load(args.gate)
    if gate:
        sw = gate_swings(gate)
        result['gate'] = sw
        print("=== gate response, held-out cloud fields ===")
        print(f"  {'label':>18}  {'clear':>7}  {'overcast':>9}  {'swing':>8}  mono")
        for label, r in sw.items():
            print(f"  {label:>18}  {r['clear']:7.4f}  {r['overcast']:9.4f}  "
                  f"{r['swing']:+8.4f}  {'yes' if r['monotone_decreasing'] else 'no'}")

        seeds = {k: v['swing'] for k, v in sw.items() if k.startswith('cloud_aug')}
        if len(seeds) > 1:
            vals = list(seeds.values())
            result['gate_swing_across_seeds'] = {
                'mean': float(np.mean(vals)), 'std': float(np.std(vals)),
                'n': len(vals), 'per_seed': seeds}
            print(f"\n  cloud-augmented swing across {len(vals)} seeds: "
                  f"{np.mean(vals):+.4f} +/- {np.std(vals):.4f}")
            print(f"  (dropout-only baseline: "
                  f"{sw.get('dropout_only', {}).get('swing', float('nan')):+.4f})")

    sweeps = [(p, load(p)) for p in args.sweeps]
    per_seed = sweep_gains(sweeps)
    if per_seed:
        acc = summarize(per_seed, 'knn')
        gain = summarize(per_seed, 'gain')
        result['cloud_accuracy'] = acc
        result['cloud_gain_over_dropout'] = gain
        print(f"\n=== accuracy vs cloud coverage, {len(per_seed)} seed(s) ===")
        print(f"  {'cloud':>6}  {'knn %':>14}  {'gain over dropout':>20}")
        for l in sorted(acc):
            a = acc[l]
            g = gain.get(l)
            gs = (f"{g['mean']:+6.2f} +/- {g['std']:.2f}" if g else '-')
            print(f"  {l:6.2f}  {a['mean']:6.2f} +/- {a['std']:.2f}  {gs:>20}")

        # The headline accuracy claim is the gain at heavy cloud, so flag whether
        # it survives its own spread rather than leaving that to the reader.
        heavy = [g for l, g in gain.items() if l >= 0.75]
        if heavy:
            m = float(np.mean([h['mean'] for h in heavy]))
            s = float(np.mean([h['std'] for h in heavy]))
            result['heavy_cloud_gain'] = {'mean': m, 'std': s}
            verdict = ('survives' if m > 2 * s and s > 0 else
                       'within noise' if s > 0 else 'single seed')
            print(f"\n  gain at coverage >= 0.75: {m:+.2f} +/- {s:.2f}  ({verdict})")

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=2)
    print(f"\nwrote {args.out}")


if __name__ == '__main__':
    main()
