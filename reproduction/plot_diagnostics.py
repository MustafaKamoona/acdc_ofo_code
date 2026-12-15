"""Diagnostic figure from the results of run_study.py (optional; needs matplotlib).

    python plot_diagnostics.py

(a) article-aligned OFO, fixed policy: change of P_MV0 over the iterations at 20:00
    with respect to the first iteration, and whether the monitored limits are met.
(b) one-day energy saving with respect to the Base Case for each method and policy
    (mean and range over seeds where the method is random; hollow marker = at least
    one run exceeds a voltage or feeder-current limit during the day).

Output: ../results/reproduction/diagnostics.png
"""
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

import common as C  # noqa: E402

COLORS = ['#257de0', '#f47230', '#00b894']          # Case 0, 1, 2
INK, INK2, GRID = '#1f1f1f', '#6b6b6b', '#e4e4e4'
METHODS = [('historical_fixed', 'Historical OFO, fixed'),
           ('historical_hourly', 'Historical OFO, hourly'),
           ('article_fixed', 'Article-aligned OFO, fixed'),
           ('article_hourly', 'Article-aligned OFO, hourly'),
           ('pso_2x15_fixed', 'PSO 2x15, fixed'),
           ('pso_15x50_fixed', 'PSO 15x50, fixed')]


def load(tag, case):
    f = os.path.join(C.RESULTS, f'{tag}_case{case}.json')
    return json.load(open(f)) if os.path.exists(f) else None


def style(ax):
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'):
        ax.spines[s].set_color(INK2)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={'width_ratios': [1, 1.25]})

    for case in range(3):
        d = load('article_fixed', case)
        if d is None:
            continue
        h = d['runs'][0]['runs_info'][0]['history']
        it = [r['iteration'] for r in h]
        dp = np.array([r['p_MV0_kW'] for r in h]) - h[0]['p_MV0_kW']
        ok = np.array([r['violation_norm'] == 0 for r in h])
        a1.plot(it, dp, color=COLORS[case], linewidth=2, label=f'Case {case}')
        a1.scatter(np.array(it)[ok], dp[ok], s=36, color=COLORS[case], edgecolors='white', linewidths=1.5, zorder=3)
        a1.scatter(np.array(it)[~ok], dp[~ok], s=36, facecolors='white', edgecolors=COLORS[case],
                   linewidths=1.5, zorder=3)
        a1.annotate(f'Case {case}', (it[-1], dp[-1]), xytext=(6, 0), textcoords='offset points',
                    va='center', color=INK, fontsize=9)
    a1.set_xlabel('Iteration (loads of 20:00)', color=INK)
    a1.set_ylabel('P$_{MV0}$ change from iteration 1 (kW)', color=INK)
    a1.set_title('(a) Article-aligned OFO at 20:00\nfilled: limits met, hollow: limit exceeded',
                 loc='left', fontsize=10, color=INK)
    a1.set_xlim(0.5, 17.5)
    style(a1)

    y = np.arange(len(METHODS))
    for case in range(3):
        for k, (tag, _) in enumerate(METHODS):
            d = load(tag, case)
            if d is None:
                continue
            s = np.array([r['vs_base']['saving_kWh'] for r in d['runs']])
            feas = all(r['day']['feasible_all_day'] for r in d['runs'])
            yy = y[k] + (case - 1) * 0.22
            if s.size > 1:
                a2.plot([s.min(), s.max()], [yy, yy], color=COLORS[case], linewidth=2, alpha=0.6)
            a2.scatter(s.mean(), yy, s=44, zorder=3, linewidths=1.5,
                       facecolors=COLORS[case] if feas else 'white', edgecolors=COLORS[case])
    for case in range(3):
        a2.scatter([], [], s=44, color=COLORS[case], label=f'Case {case}')
    a2.axvline(0, color=INK2, linewidth=1)
    a2.set_yticks(y)
    a2.set_yticklabels([m[1] for m in METHODS], color=INK)
    a2.invert_yaxis()
    a2.set_xlabel('One-day energy saving vs Base Case (kWh)', color=INK)
    a2.set_title('(b) Hours 0-23; dot = mean, line = range over seeds\nhollow: a limit is exceeded in some run',
                 loc='left', fontsize=10, color=INK)
    a2.legend(frameon=False, loc='lower left', fontsize=9)
    style(a2)

    fig.tight_layout()
    out = os.path.join(C.RESULTS, 'diagnostics.png')
    fig.savefig(out, dpi=150)
    print(out)


if __name__ == '__main__':
    main()
