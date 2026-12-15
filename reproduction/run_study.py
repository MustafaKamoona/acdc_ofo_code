"""Run an optimisation method for Cases 0-2 and evaluate it over one 24-hour day.

    python run_study.py --method historical --policy fixed  [--cases 0,1,2] [--seeds 20 | --unseeded]
    python run_study.py --method historical --policy hourly
    python run_study.py --method article    --policy fixed
    python run_study.py --method article    --policy hourly
    python run_study.py --method pso        [--particles 2 --iterations 15]
    python run_study.py --method pso        --particles 15 --iterations 50

Methods
  historical  EnhancedOFO of the notebooks (enhanced_ofo.py), which produced the published OFO results
  article     formulation stated in the article (article_aligned_ofo.py); new implementation
  pso         TraditionalPSOHour of the notebooks (pso.py)

Execution policies (evaluated independently)
  fixed   the method is run once with the loads of hour 20, starting from the default
          references; the result is held for the whole day (protocol of the notebooks).
  hourly  the method is run for every hour h = 0..23 with the loads of hour h; the
          result is applied during hour h. The OFO starts each hour from the setpoints
          of the previous hour (hour 0: default references); duals, slacks and beta are
          reset every hour. Each hourly result is an ideal steady-state value; the
          transients during the iterations are not evaluated.

Seeds: the historical OFO and the PSO draw from NumPy's global generator. By default
each run is repeated with np.random.seed(s), s = 0..N-1 (seeded once per day for the
hourly policy). --unseeded performs a single run without seeding (original behaviour).
The article-aligned OFO is deterministic (one run).

Every run is evaluated with evaluation.py: hourly steady states 0-23, energies with
one-hour steps, compliance at all LV buses and phases and at the feeder heads.

Output: ../results/reproduction/<method>[_<particles>x<iterations>]_<policy>_case<k>.json and _summary.csv
"""
import argparse
import json
import os
import time

import numpy as np

import common as C
import evaluation as E
from article_aligned_ofo import ArticleAlignedOFO
from cigre_acdc_uds import model as Model
from enhanced_ofo import EnhancedOFO
from pso import TraditionalPSOHour

STORED = {'historical': {0: 'optimized_params_Case0.json', 1: 'optimized_params_Case1.json',
                         2: 'optimized_params_Case_2.json'},
          'pso_2x15': {k: f'optimized_params_PSO_phase_current_Case{k}.json' for k in range(3)},
          'pso_15x50': {k: f'optimized_params_PSO_phase_current_Case{k}_50Iter.json' for k in range(3)}}


def stored_setpoints(fname):
    """Setpoint vector u (pu) from a parameter file saved by the notebooks."""
    p = json.load(open(os.path.join(C.ORIGINAL['pso' if 'PSO' in fname else 'ofo'], fname)))
    return np.array([v for vsc in C.VSCS for v in
                     (sum(p[f'p_vsc_{ph}_ref_{vsc["name"]}'] for ph in 'abc') / vsc['S_max'],
                      sum(p[f'q_vsc_{ph}_{vsc["name"]}'] for ph in 'abc') / vsc['S_max'])])


def run_once(m, L, a, hour, u0):
    """One optimisation with the loads of `hour`; returns (u, info)."""
    if a.method == 'historical':
        ofo = EnhancedOFO(m, C.base_params(), C.VSCS, L)
        if u0 is not None:
            ofo.u = np.array(u0, dtype=float)
        u, _ = ofo.solve(zeta=hour)
        return u.ravel(), {'history': ofo.history}
    if a.method == 'article':
        ofo = ArticleAlignedOFO(m, C.base_params(), C.VSCS, L, sensitivity=a.sensitivity)
        u = ofo.solve(hour, u0)
        return u, {'history': ofo.history, 'evaluations': ofo.n_evals}
    pso = TraditionalPSOHour(m, C.base_params(), C.VSCS, L, a.particles, a.iterations, hour)
    u = pso.optimize().ravel()
    return u, {'best_score': float(pso.best_overall['score']), 'evaluations': pso.n_evals,
               'history': pso.history}


def run_day(m, L, a):
    if a.policy == 'fixed':
        u, info = run_once(m, L, a, 20, None)
        return u, [info]
    U, infos, u_prev = [], [], None
    for h in range(24):
        u, info = run_once(m, L, a, h, u_prev if a.method != 'pso' else None)
        U.append(u)
        infos.append({k: v for k, v in info.items() if k != 'history'})   # keep the files small
        u_prev = u
    return np.array(U), infos


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--method', choices=('historical', 'article', 'pso'), required=True)
    ap.add_argument('--policy', choices=('fixed', 'hourly'), default='fixed')
    ap.add_argument('--cases', default='0,1,2')
    ap.add_argument('--seeds', type=int, default=20)
    ap.add_argument('--unseeded', action='store_true')
    ap.add_argument('--particles', type=int, default=2)
    ap.add_argument('--iterations', type=int, default=15)
    ap.add_argument('--sensitivity', choices=('full', 'active'), default='full')
    a = ap.parse_args()

    tag = a.method
    if a.method == 'pso':
        tag += f'_{a.particles}x{a.iterations}'
    if a.method == 'article' and a.sensitivity != 'full':
        tag += f'_{a.sensitivity}'
    tag += f'_{a.policy}'
    if a.method == 'article':
        seeds = [None]
    else:
        seeds = [None] if a.unseeded else list(range(a.seeds))
    os.makedirs(C.RESULTS, exist_ok=True)

    m = Model()
    csv = ['case,run,seed,saving_kWh,saving_pct,reactive_net_reduction_pct,'
           'reactive_abs_integral_reduction_pct,v_min_pu,v_max_pu,max_loading_R01_pct,'
           'max_loading_I01_pct,max_loading_C01_pct,hours_voltage_violation,'
           'hours_current_violation,feasible_all_day,runtime_s']

    def row(case, kind, seed, d, vb, rt=''):
        fl = d['max_feeder_loading_pct']
        return (f"{case},{kind},{'' if seed is None else seed},{vb['saving_kWh']:.3f},{vb['saving_pct']:.4f},"
                f"{vb['reactive_net_reduction_pct']:.3f},{vb['reactive_abs_integral_reduction_pct']:.3f},"
                f"{d['v_min_pu']:.5f},{d['v_max_pu']:.5f},{fl['R01']:.2f},{fl['I01']:.2f},{fl['C01']:.2f},"
                f"{d['hours_voltage_violation']},{d['hours_current_violation']},{d['feasible_all_day']},{rt}")

    for case in [int(c) for c in a.cases.split(',')]:
        L = C.loads(case)
        base = E.evaluate(m, L, C.U_BASE_CASE)
        out = {'case': case, 'method': a.method, 'policy': a.policy, 'tag': tag,
               'base_case': base, 'runs': []}
        csv.append(row(case, 'base', None, base, E.compare(base, base)))

        skey = a.method if a.method != 'pso' else f'pso_{a.particles}x{a.iterations}'
        if skey in STORED:                    # setpoints saved by the notebooks (fixed policy)
            us = stored_setpoints(STORED[skey][case])
            d = E.evaluate(m, L, us)
            out['stored_setpoints'] = {'file': STORED[skey][case], 'u': us.tolist(), 'day': d,
                                       'vs_base': E.compare(base, d)}
            csv.append(row(case, 'stored', None, d, out['stored_setpoints']['vs_base']))

        for seed in seeds:
            if seed is not None:
                np.random.seed(seed)
            t0 = time.time()
            U, infos = run_day(m, L, a)
            rt = time.time() - t0
            d = E.evaluate(m, L, U)
            vb = E.compare(base, d)
            out['runs'].append({'seed': seed, 'u': U.tolist(), 'runtime_s': rt,
                                'runs_info': infos, 'day': d, 'vs_base': vb})
            csv.append(row(case, 'run', seed, d, vb, f'{rt:.1f}'))
            print(f'{tag} case {case} seed {seed}: saving {vb["saving_kWh"]:7.2f} kWh '
                  f'({vb["saving_pct"]:.2f} %), feasible {d["feasible_all_day"]}, '
                  f'max feeder {max(d["max_feeder_loading_pct"].values()):.1f} %, {rt:.1f} s', flush=True)
        json.dump(out, open(os.path.join(C.RESULTS, f'{tag}_case{case}.json'), 'w'), indent=1)

    open(os.path.join(C.RESULTS, f'{tag}_summary.csv'), 'w').write('\n'.join(csv) + '\n')


if __name__ == '__main__':
    main()
