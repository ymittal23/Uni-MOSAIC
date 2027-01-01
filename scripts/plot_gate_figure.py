#!/usr/bin/env python
"""
The paper's one figure: what the gate does, and whether it buys anything.

Left, the mechanism. Optical gate weight against cloud coverage on held-out
cloud fields. Modality dropout produces a flat, slightly rising curve: the gate
is inert under degradation even though it responds decisively to a substituted
placeholder, marked as a horizontal reference. Cloud exposure makes the curve
monotone; supervising it on the known cloud fraction makes it track the analytic
target, drawn as a thin dashed line so a reader can see how close it gets.

Right, the consequence. k-NN accuracy against coverage. Accuracy is read at a
fixed k=10 rather than each arm's own best k, because per-arm k selection
inflates differences between arms. Bands span independent cloud draws, which
matters here: the draw alone moves a point by around one accuracy point, so
gaps narrower than that are not interpretable.
"""

import argparse
import json
import os

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def midpoints(curve):
    """Bin centres, with the clear-sky bin pinned at zero coverage."""
    xs = []
    for row in curve:
        lo, hi = row['coverage_lo'], row['coverage_hi']
        xs.append(0.0 if hi <= 0.01 else 0.5 * (lo + min(hi, 1.0)))
    return np.array(xs)


def load_json(path):
    if not os.path.exists(path):
        print(f"[skip] missing {path}")
        return None
    with open(path) as f:
        return json.load(f)


def band(ax, x, ys, color, label, marker, linestyle='-'):
    """Mean line with a min-max band across seeds or draws."""
    ys = np.asarray(ys, dtype=float)
    m = ys.mean(axis=0)
    ax.plot(x, m, color=color, label=label, marker=marker, markersize=4.5,
            linewidth=1.8, linestyle=linestyle, zorder=3)
    if ys.shape[0] > 1:
        ax.fill_between(x, ys.min(axis=0), ys.max(axis=0), color=color,
                        alpha=0.18, linewidth=0, zorder=2)
    return m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--gate-seeds',
                    default='experiments/icvgip_results/gate_response_seeds.json')
    ap.add_argument('--gate-supervised', nargs='+', default=[
        'experiments/icvgip_results/gate_response_gatesup.json',
        'experiments/icvgip_results/gate_response_gatesup_s1.json',
        'experiments/icvgip_results/gate_response_gatesup_s2.json'])
    ap.add_argument('--sweep',
                    default='experiments/icvgip_results/cloud_sweep_multidraw.json')
    ap.add_argument('--sweep-cloudaug',
                    default='experiments/icvgip_results/cloud_sweep_multidraw_cloudaug.json',
                    help='Multidraw sweep of the cloud-augmented checkpoint')
    ap.add_argument('--k', default='5', help='k for the accuracy panel')
    ap.add_argument('--out', default='paper_icvgip/figures/gate_response.pdf')
    args = ap.parse_args()

    plt.rcParams.update({
        'font.size': 8.5, 'axes.labelsize': 8.5, 'legend.fontsize': 6.8,
        'xtick.labelsize': 8.0, 'ytick.labelsize': 8.0,
        'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.5,
        'axes.spines.top': False, 'axes.spines.right': False,
        'figure.dpi': 200, 'pdf.fonttype': 42,
    })

    C_DROP, C_CLOUD, C_SUP, C_FIXED = '#c0392b', '#1f6fb2', '#7d3c98', '#7f8c8d'

    fig, (axL, axR) = plt.subplots(1, 2, figsize=(7.2, 2.30))

    # ------------------------------------------------------------ left panel --
    seeds = load_json(args.gate_seeds)
    sup_files = [f for f in (load_json(p) for p in args.gate_supervised) if f]
    x = midpoints(seeds['dropout_only']['curve'])

    band(axL, x, [[r['gate_optical'] for r in seeds['dropout_only']['curve']]],
         C_DROP, 'Modality dropout only', 'o')

    aug_labels = sorted(k for k in seeds if k.startswith('cloud_aug'))
    aug = [[r['gate_optical'] for r in seeds[k]['curve']] for k in aug_labels]
    band(axL, x, aug, C_CLOUD,
         f'+ cloud augmentation ({len(aug_labels)} seeds)', 's')

    sup_curves = []
    for f in sup_files:
        key = next((k for k in f if k.startswith('gate_supervised')), None)
        if key:
            sup_curves.append([r['gate_optical'] for r in f[key]['curve']])
    if sup_curves:
        band(axL, x, sup_curves, C_SUP,
             f'+ supervised gate ({len(sup_curves)} seeds)', 'D')
        # The analytic target the supervised arm regresses on. Drawn faintly so
        # the reader can judge tracking without it competing with the data.
        xt = np.linspace(0, 1, 100)
        axL.plot(xt, (1 - xt) / (2 - xt), color='k', linestyle=(0, (1, 2)),
                 linewidth=1.0, zorder=1, label=r'target $(1-c)/(2-c)$')

    miss = seeds['dropout_only']['gate_missing_optical']
    axL.axhline(miss, color=C_DROP, linestyle=':', linewidth=1.2, zorder=1)
    # Place in the clear band above the dotted line on the right (x > 0.45),
    # well below the dropout curve (~0.60) and above the descending curves.
    axL.annotate('dropout-only gate,\noptical replaced by absence token',
                 xy=(0.99, miss + 0.025), color=C_DROP, fontsize=6.4,
                 ha='right', va='bottom', linespacing=1.15)

    axL.set_xlabel('Cloud coverage of optical input')
    axL.set_ylabel('Optical gate weight $w_O$')
    axL.set_title('(a) Dropout teaches presence; supervision teaches quality',
                  fontsize=8.2, pad=6)
    axL.set_xlim(-0.03, 1.02)
    axL.set_ylim(-0.02, 0.90)
    axL.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8])
    axL.legend(loc='upper right', frameon=True, facecolor='white',
               framealpha=0.92, edgecolor='none', borderpad=0.3,
               labelspacing=0.28)

    # ----------------------------------------------------------- right panel --
    sweep = load_json(args.sweep)
    if sweep:
        kk = f'knn_{args.k}'
        lv = np.array(sweep['levels'], dtype=float)

        def series(key, src=sweep):
            """One row per draw, so the band spans cloud draws."""
            c = src['curves'].get(key)
            if c is None:
                return []
            n = len(next(iter(c.values())))
            return [[100 * c[f'{l:.2f}'][d][kk] for l in lv] for d in range(n)]

        base = series('dropout_only')
        if base:
            band(axR, lv, base, C_DROP, 'Modality dropout only', 'o')
        sweep_aug = load_json(args.sweep_cloudaug)
        if sweep_aug:
            band(axR, lv, series('uni_joint', sweep_aug), C_CLOUD,
                 'Cloud-augmented, learned gate', 's')
        band(axR, lv, series('fixed_fusion'), C_FIXED,
             'Supervised, gate clamped to $0.5$', '^')
        band(axR, lv, series('uni_joint'), C_SUP,
             'Supervised, learned gate', 'D')

        sar = sweep['curves'].get('sar_only')
        if sar:
            y = 100 * sar['all'][0][kk]
            axR.axhline(y, color='#27ae60', linestyle='--', linewidth=1.1,
                        zorder=1, label='SAR only (optical ignored)')

        axR.set_xlabel('Cloud coverage of optical input')
        axR.set_ylabel(f'EuroSAT $k$-NN acc. (%), $k={args.k}$')
        axR.set_title('(b) Calibration is what makes the gate pay off',
                      fontsize=8.2, pad=6)
        axR.set_xlim(-0.03, 1.02)
        axR.set_ylim(70.5, 101.0)
        axR.set_yticks([75, 80, 85, 90, 95])
        axR.legend(loc='upper right', fontsize=6.4, frameon=True,
                   facecolor='white', framealpha=0.92, edgecolor='none',
                   borderpad=0.25, labelspacing=0.22, handlelength=1.8)

    fig.tight_layout(pad=0.4, w_pad=1.4)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    fig.savefig(args.out, bbox_inches='tight')
    print(f"wrote {args.out}")

    # Echo the numbers the figure asserts, so the caption cannot drift from it.
    print("\nleft panel, clear -> overcast:")
    arms = [('dropout_only', seeds[  'dropout_only']['curve'])]
    arms += [(k, seeds[k]['curve']) for k in aug_labels]
    for f in sup_files:
        key = next((k for k in f if k.startswith('gate_supervised')), None)
        if key:
            arms.append((key, f[key]['curve']))
    for k, c in arms:
        print(f"  {k:>18}: {c[0]['gate_optical']:.4f} -> {c[-1]['gate_optical']:.4f}"
              f"  ({c[-1]['gate_optical'] - c[0]['gate_optical']:+.4f})")

    if sweep:
        print(f"\nright panel ({kk}), mean over draws:")
        for key in ('dropout_only', 'fixed_fusion', 'uni_joint'):
            s = np.array(series(key))
            if s.size:
                print(f"  {key:>14}: " +
                      "  ".join(f"{l:.2f}={v:.2f}" for l, v in zip(lv, s.mean(axis=0))))


if __name__ == '__main__':
    main()
