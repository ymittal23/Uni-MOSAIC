"""
Recompute every quantity the paper states about the gate, straight from the
result JSONs.

The rewrite pulled numbers from several places at once: three McNemar runs, a
three-seed gate-response set and a multi-draw sweep. A transposed digit in any
of them is invisible in the PDF and fatal in review, so this prints the paper's
claim next to the recomputed value and flags disagreements.
"""

import json
from pathlib import Path

import numpy as np

R = Path('experiments/icvgip_results')
LEVELS = ('0.50', '0.75', '0.90', '1.00')
K = '5'


def load(name):
    p = R / name
    return json.load(open(p)) if p.exists() else None


def check(label, claimed, actual, tol=0.02):
    ok = actual is not None and abs(claimed - actual) <= tol
    flag = 'ok ' if ok else 'MISMATCH'
    got = f"{actual:.3f}" if actual is not None else "missing"
    print(f"  [{flag}] {label:<46} paper={claimed:>8.3f}  actual={got:>8}")
    return ok


print("=" * 78)
print("GATE RESPONSE: swing from clear to overcast")
print("=" * 78)

swings = []
for f in ('gate_response_gatesup.json', 'gate_response_gatesup_s1.json',
          'gate_response_gatesup_s2.json'):
    d = load(f)
    if not d:
        print(f"  missing {f}")
        continue
    key = next(k for k in d if k.startswith('gate_supervised'))
    c = d[key]['curve']
    swings.append(c[-1]['gate_optical'] - c[0]['gate_optical'])
    print(f"  {f:<38} {c[0]['gate_optical']:.4f} -> "
          f"{c[-1]['gate_optical']:.4f}  ({swings[-1]:+.4f})")

if swings:
    print(f"\n  supervised swing mean={np.mean(swings):.4f} "
          f"std={np.std(swings):.4f}")
    check('supervised swing', -0.463, float(np.mean(swings)), tol=0.006)
    check('supervised swing std', 0.005, float(np.std(swings)), tol=0.004)

d0 = load('gate_response_gatesup.json')
if d0:
    key = next(k for k in d0 if k.startswith('gate_supervised'))
    c = d0[key]['curve']
    # The paper quotes the three-seed mean at both ends so that the endpoints
    # and the swing it reports between them are consistent with each other.
    clear = float(np.mean([load(f)[next(k for k in load(f)
                                        if k.startswith('gate_supervised'))]
                           ['curve'][0]['gate_optical']
                           for f in ('gate_response_gatesup.json',
                                     'gate_response_gatesup_s1.json',
                                     'gate_response_gatesup_s2.json')]))
    overcast = float(np.mean([load(f)[next(k for k in load(f)
                                           if k.startswith('gate_supervised'))]
                              ['curve'][-1]['gate_optical']
                              for f in ('gate_response_gatesup.json',
                                        'gate_response_gatesup_s1.json',
                                        'gate_response_gatesup_s2.json')]))
    check('supervised gate at clear', 0.511, clear, tol=0.001)
    check('supervised gate at overcast', 0.048, overcast, tol=0.001)
    check('endpoints agree with the quoted swing', -0.463, overcast - clear,
          tol=0.001)

print()
print("=" * 78)
print(f"PAIRED McNEMAR at matched k={K}: adaptive minus clamped")
print("=" * 78)


def gaps(files):
    """Per-level (mean, std, worst p) of adaptive-minus-fixed over seeds."""
    out = {}
    for lv in LEVELS:
        vals, ps = [], []
        for fn in files:
            d = load(fn)
            if not d or lv not in d['tests']:
                continue
            e = d['tests'][lv][K]
            vals.append((e['acc_adaptive'] - e['acc_fixed']) * 100)
            ps.append(e['vs_fixed']['p'])
        if vals:
            out[lv] = (float(np.mean(vals)), float(np.std(vals)),
                       max(ps), len(vals))
    return out


sup_files = ['mcnemar_gate.json', 'mcnemar_gatesup_s1.json',
             'mcnemar_gatesup_s2.json']
sup = gaps(sup_files)
print("\nSupervised gate (3 seeds):")
for lv, (m, s, p, n) in sup.items():
    print(f"  coverage {lv}: {m:+.2f} +/- {s:.2f}  (n={n}, worst p={p:.3g})")

print("\n  paper claims:")
if '0.90' in sup:
    check('+1.62 +/- 0.18 at 0.90', 1.62, sup['0.90'][0], tol=0.05)
    check('  std at 0.90', 0.18, sup['0.90'][1], tol=0.05)
if '1.00' in sup:
    check('+3.80 +/- 0.12 at 1.00', 3.80, sup['1.00'][0], tol=0.05)
    check('  std at 1.00', 0.12, sup['1.00'][1], tol=0.05)
if '0.50' in sup:
    check('-1.02 +/- 0.31 at 0.50', -1.02, sup['0.50'][0], tol=0.05)

cloud_files = [f for f in ('mcnemar_cloudaug.json', 'mcnemar_cloudaug_s1.json',
                           'mcnemar_cloudaug_s2.json') if (R / f).exists()]
cloud = gaps(cloud_files)
print(f"\nCloud-augmented gate ({len(cloud_files)} seed(s)):")
for lv, (m, s, p, n) in cloud.items():
    spread = f" +/- {s:.2f}" if n > 1 else ""
    print(f"  coverage {lv}: {m:+.2f}{spread}  (n={n}, worst p={p:.3g})")
print("\n  paper claims (three-seed means):")
for lv, claim in (('0.50', -2.26), ('0.75', -0.76), ('0.90', -0.72),
                  ('1.00', -1.63)):
    if lv in cloud:
        check(f'cloud-aug gap at {lv}', claim, cloud[lv][0], tol=0.05)

# The paper says the responsive gate loses at every level; that is a sign claim
# rather than a magnitude, so check it as one.
if cloud and all(v[0] < 0 for v in cloud.values()):
    print("  [ok ] responsive gate is worse than clamped at every level")
elif cloud:
    print("  [MISMATCH] some level favours the responsive gate; paper says none do")

print()
print("=" * 78)
print("MULTI-DRAW SWEEP (3 cloud draws, k=5)")
print("=" * 78)

md = load('cloud_sweep_multidraw.json')
if md:
    cur = md['curves']

    def acc(arm, lv):
        cells = cur[arm][lv]
        return np.array([c[f'knn_{K}'] for c in cells]) * 100

    print(f"\n  {'cov':>5} {'adaptive':>16} {'clamped':>16} "
          f"{'dropout':>16} {'gap adapt-clamp':>16}")
    for lv in sorted(cur['uni_joint']):
        a, f = acc('uni_joint', lv), acc('fixed_fusion', lv)
        b = acc('dropout_only', lv)
        print(f"  {lv:>5} {a.mean():>8.2f}+/-{a.std():<5.2f} "
              f"{f.mean():>8.2f}+/-{f.std():<5.2f} "
              f"{b.mean():>8.2f}+/-{b.std():<5.2f} "
              f"{a.mean() - f.mean():>+15.2f}")
    s = cur['sar_only']['all'][0][f'knn_{K}'] * 100
    print(f"  SAR-only (cloud-invariant): {s:.2f}")

    print("\n  paper claims:")
    check('multidraw gap at 0.90', 2.16,
          float(acc('uni_joint', '0.90').mean() - acc('fixed_fusion', '0.90').mean()))
    check('multidraw gap at 1.00', 4.53,
          float(acc('uni_joint', '1.00').mean() - acc('fixed_fusion', '1.00').mean()))
    for lv, claim in (('0.10', 2.32), ('0.25', 3.84), ('0.50', 2.55),
                      ('0.75', 3.30), ('0.90', 1.41)):
        check(f'supervised over dropout at {lv}', claim,
              float(acc('uni_joint', lv).mean() - acc('dropout_only', lv).mean()))
    # The paper states the 10-90% range rather than a pair of endpoints, since
    # the gain is not monotone in coverage and 90% is its weakest point.
    over_dropout = [float(acc('uni_joint', lv).mean()
                          - acc('dropout_only', lv).mean())
                    for lv in ('0.10', '0.25', '0.50', '0.75', '0.90')]
    check('weakest gain over dropout, 10-90%', 1.41, min(over_dropout))
    check('strongest gain over dropout, 10-90%', 3.84, max(over_dropout))
    check('clean supervised', 95.93, float(acc('uni_joint', '0.00').mean()))
    check('clean dropout', 95.65, float(acc('dropout_only', '0.00').mean()))
    check('overcast supervised', 76.8, float(acc('uni_joint', '1.00').mean()), tol=0.1)
    check('overcast clamped', 72.3, float(acc('fixed_fusion', '1.00').mean()), tol=0.1)
    check('overcast dropout', 76.8, float(acc('dropout_only', '1.00').mean()), tol=0.1)
    check('SAR-only floor', 77.7, s, tol=0.1)

    # The paper says the calibrated gate trails SAR-only at overcast; that
    # deficit is quoted with a spread, so recompute it from the seeds.
    sar_gap = [s - acc('uni_joint', '1.00').mean()]
    print(f"\n  SAR-only minus adaptive at overcast: {sar_gap[0]:+.2f}")
