"""Robustness tests of the article (Tables 3 and 7).

    python robustness.py [--method historical|article] [--seeds 20]

--method historical (default): OFO of the notebooks (enhanced_ofo.py).
--method article: article-aligned formulation (article_aligned_ofo.py). It is
    deterministic, so settings without noise or random initialisation are run once.

Case-1 (workbook sheet 'Case 1'), loads of hour 20, 15 iterations, as in the article.
Every setting is run with NumPy seeds 0..N-1 (the OFO has a random term).

Table 7: initial controls drawn uniformly within the control bounds of the method
         (historical: q in [-0.7, 0.7] pu; article: q in [-0.4, 0.4] pu; p in [-1, 1] pu)
         instead of the default references.
Table 3: finite-difference step delta, penalty rho, and multiplicative Gaussian
         measurement noise sigma on each of the ten measurements, y (1 + sigma e).
         The 'adaptive beta' schedule of Table 3 is not defined in the article or
         in the notebooks and is not run.

Reported per run: feasibility of the returned setpoints (all monitored constraints
met), first iteration with all monitored constraints met, iteration at which the
returned setpoints were found, and the noise-free p_MV0 at hour 20 with the
returned setpoints (the article-aligned OFO returns its last iterate). Feasibility uses
the quantities measured by each controller (historical: phase-a currents; article:
largest phase current).

Output: ../results/reproduction/robustness[_article].json and robustness[_article]_summary.csv
"""
import argparse
import json
import os

import numpy as np

import common as C
from cigre_acdc_uds import model as Model
from article_aligned_ofo import ArticleAlignedOFO
from enhanced_ofo import EnhancedOFO


class NoisyOFO(EnhancedOFO):
    sigma = 0.0
    rng = None

    def get_measurements(self):
        v, i, p = super().get_measurements()
        if self.sigma > 0:
            v = v * (1 + self.sigma * self.rng.standard_normal(v.shape))
            i = i * (1 + self.sigma * self.rng.standard_normal(i.shape))
            p = p * (1 + self.sigma * self.rng.standard_normal())
        return v, i, p


def run(m, L, seed, method='historical', delta=0.01, rho=7.9e-5, sigma=0.0, random_init=False):
    q_max = 0.7 if method == 'historical' else 0.4
    u0 = C.U_BASE_CASE.copy()
    if random_init:
        r = np.random.default_rng(20_000 + seed)
        u0[0::2] = r.uniform(-1.0, 1.0, u0.size // 2)
        u0[1::2] = r.uniform(-q_max, q_max, u0.size // 2)
    if method == 'historical':
        np.random.seed(seed)
        ofo = NoisyOFO(m, C.base_params(), C.VSCS, L)
        ofo.delta, ofo.rho, ofo.sigma = delta, rho, sigma
        ofo.rng = np.random.default_rng(10_000 + seed)
        ofo.u = u0.copy()
        u, _ = ofo.solve(zeta=20)
        u = u.ravel()
    else:
        ofo = ArticleAlignedOFO(m, C.base_params(), C.VSCS, L, delta=delta, rho=rho,
                                noise_sigma=sigma, rng=np.random.default_rng(10_000 + seed))
        u = ofo.solve(20, u0)
    # noise-free evaluation of the returned setpoints at hour 20
    params = C.base_params()
    params.update(C.setpoint_params(u))
    L.set_loads(20, params)
    m.ini(params)
    v = np.array([m.get_value(f'v_anm_{b}') / C.V_BASE for b in C.MONITORED])
    if method == 'historical':      # constraints measured by each controller: phase a / largest phase
        i = np.array([m.get_value(f'i_t_MV0_{f}_2_0_m') for f in ('R01', 'I01', 'C01')])
    else:
        i = m.feeder_currents().max(axis=1)
    feasible = bool(np.all(v >= C.V_MIN) and np.all(v <= C.V_MAX) and np.all(i <= C.I_LIM))
    hist = ofo.history
    viol = [h['violation'] if 'violation' in h else h['violation_norm'] for h in hist]
    first_ok = next((h['iteration'] for h, vv in zip(hist, viol) if vv == 0), None)
    found = next((h['iteration'] for h in hist if np.allclose(h['u'], u)), len(hist) + 1)
    return {'seed': seed, 'u0': u0.tolist(), 'u': u.tolist(), 'feasible': feasible,
            'first_feasible_iteration': first_ok, 'iteration_of_returned_setpoints': found,
            'p_MV0_kW': m.get_value('p_MV0') / 1e3,
            'p_MV0_trajectory_kW': [h['p_MV0_kW'] for h in hist],
            'violation_trajectory': viol}


def summary(rows):
    p = np.array([r['p_MV0_kW'] for r in rows])
    ff = [r['first_feasible_iteration'] for r in rows if r['first_feasible_iteration']]
    it = np.array([r['iteration_of_returned_setpoints'] for r in rows])
    return {'runs': len(rows), 'feasible_runs': sum(r['feasible'] for r in rows),
            'p_MV0_mean_kW': float(p.mean()), 'p_MV0_std_kW': float(p.std(ddof=1)) if p.size > 1 else 0.0,
            'p_MV0_min_kW': float(p.min()), 'p_MV0_max_kW': float(p.max()),
            'first_feasible_iteration_mean': float(np.mean(ff)) if ff else None,
            'first_feasible_iteration_range': [int(min(ff)), int(max(ff))] if ff else None,
            'iteration_of_returned_mean': float(it.mean()),
            'iteration_of_returned_range': [int(it.min()), int(it.max())]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--method', choices=('historical', 'article'), default='historical')
    ap.add_argument('--seeds', type=int, default=20)
    a = ap.parse_args()
    suffix = '' if a.method == 'historical' else '_article'
    m = Model()
    L = C.loads(1)

    # Base Case at hour 20 (default references)
    params = C.base_params()
    params.update(C.setpoint_params(C.U_BASE_CASE))
    L.set_loads(20, params)
    m.ini(params)
    out = {'base_case_p_MV0_h20_kW': m.get_value('p_MV0') / 1e3, 'settings': {}}

    settings = [('default', {})]
    settings += [('table7_random_init', {'random_init': True})]
    settings += [(f'delta={d}', {'delta': d}) for d in (0.005, 0.01, 0.02, 0.05)]
    settings += [(f'rho={r:g}', {'rho': r}) for r in (1e-5, 7.9e-5, 1e-3, 1e-2)]
    settings += [(f'sigma={s:g}%', {'sigma': s / 100}) for s in (0.0, 0.5, 1.0, 2.0)]
    csv = ['setting,runs,feasible_runs,p_MV0_mean_kW,p_MV0_std_kW,p_MV0_min_kW,p_MV0_max_kW,'
           'first_feasible_iteration_mean,iteration_of_returned_mean,iteration_of_returned_min,'
           'iteration_of_returned_max']
    for name, kw in settings:
        stochastic = a.method == 'historical' or kw.get('random_init') or kw.get('sigma', 0) > 0
        rows = [run(m, L, s, a.method, **kw) for s in range(a.seeds if stochastic else 1)]
        sm = summary(rows)
        out['settings'][name] = {'kwargs': kw, 'summary': sm, 'runs': rows}
        ffm = sm['first_feasible_iteration_mean']
        csv.append(f"{name},{sm['runs']},{sm['feasible_runs']},{sm['p_MV0_mean_kW']:.3f},"
                   f"{sm['p_MV0_std_kW']:.3f},{sm['p_MV0_min_kW']:.3f},{sm['p_MV0_max_kW']:.3f},"
                   f"{'' if ffm is None else f'{ffm:.2f}'},{sm['iteration_of_returned_mean']:.2f},"
                   f"{sm['iteration_of_returned_range'][0]},{sm['iteration_of_returned_range'][1]}")
        print(csv[-1], flush=True)

    os.makedirs(C.RESULTS, exist_ok=True)
    json.dump(out, open(os.path.join(C.RESULTS, f'robustness{suffix}.json'), 'w'), indent=1)
    open(os.path.join(C.RESULTS, f'robustness{suffix}_summary.csv'), 'w').write('\n'.join(csv) + '\n')
    print(f"Base Case p_MV0 at hour 20: {out['base_case_p_MV0_h20_kW']:.2f} kW")


if __name__ == '__main__':
    main()
