"""Energy and reactive-energy figures of the article recomputed from the saved arrays.

    python published_energy_check.py

Inputs (repository root, written by the notebooks with the original model):
    OFO_simulation_{time,p_MV0,q_MV0}_Case{0,1,2}.npy   (OFO, *_New notebooks)
    PSO_simulation_{time,p_MV0,q_MV0}_Case{0,1,2}.npy   (PSO, 2 particles x 15 iterations)
    PSO_simulation_{time,p_MV0,q_MV0}_Case2_50Iter.npy  (PSO, 15 particles x 50 iterations)
    q_base_W_Case*.npy                                  (Base Case reactive power)

The Base Case is recomputed with the pydae-uds model. In the notebooks it is
simulated over times_large = 0, 1, ..., 31 h: at each hour t the loads of hour
(t mod 24) are set and the model is advanced 2 s, so the stored sample k holds the
steady state of hour (k - 1) mod 24 (sample 0: hour 0). The same sampling is
rebuilt here and checked against the saved q_base_W_Case*.npy.

Two quantities are reported:
  1. the notebook procedure behind the published figures: trapezoidal integration
     of p_MV0 and |q_MV0| over the whole simulated run, 0 to 31 h. The notebooks
     contain two variants of the active-energy formula, both reported:
       'interp' : Base Case interpolated onto the run's time grid (OFO notebooks,
                  the published OFO figures);
       'direct' : each series integrated on its own time grid (PSO notebooks, the
                  published PSO figures);
  2. one 24-hour day: the hourly steady states of hours 0-23 (each held for one
     hour). In the saved OFO run the loads of hour h are set at t = 3600 h and the
     output follows from the next stored sample, t = 3600 h + 722 s, until the next
     change; the value of hour h is taken there (constancy within the hour is checked).
"""
import json
import os

import numpy as np
from scipy import interpolate

trapz = getattr(np, 'trapezoid', None) or np.trapz

import common as C
from cigre_acdc_uds import model as Model

PUBLISHED = {('OFO', 0): dict(saving_kWh=125.5, saving_pct=1.2, dQ_kvarh=118.2, dQ_pct=2.5),
             ('OFO', 1): dict(saving_kWh=161.2, saving_pct=1.1, dQ_kvarh=4437.2, dQ_pct=68.2),
             ('OFO', 2): dict(saving_kWh=121.0, saving_pct=0.8, dQ_kvarh=1304.6, dQ_pct=26.0),
             ('PSO', 0): dict(saving_kWh=105.4, saving_pct=1.0),
             ('PSO', 1): dict(saving_kWh=74.7, saving_pct=0.5),
             ('PSO', 2): dict(saving_kWh=73.7, saving_pct=0.5),
             ('PSO_50Iter', 2): dict(saving_kWh=122.68, saving_pct=0.8)}
RUNS = [('OFO', 0, 'OFO_simulation_{}_Case0.npy'), ('OFO', 1, 'OFO_simulation_{}_Case1.npy'),
        ('OFO', 2, 'OFO_simulation_{}_Case2.npy'), ('PSO', 0, 'PSO_simulation_{}_Case0.npy'),
        ('PSO', 1, 'PSO_simulation_{}_Case1.npy'), ('PSO', 2, 'PSO_simulation_{}_Case2.npy'),
        ('PSO_50Iter', 2, 'PSO_simulation_{}_Case2_50Iter.npy')]

m = Model()
times_large = np.arange(0, 32 * 3600, 3600)
res = {}
base_cache = {}
for method, case, pattern in RUNS:
    if case not in base_cache:
        base_cache[case] = C.evaluate_day(m, C.loads(case), C.U_BASE_CASE)
    day = base_cache[case]
    Pd, Qd = day['p'], day['q']                       # Base Case, hours 0-23
    k_hour = [0] + [(k - 1) % 24 for k in range(1, 32)]
    pb, qb = Pd[k_hour], Qd[k_hour]                   # notebook sampling, 32 samples
    q_saved = np.load(os.path.join(C.ORIGINAL['base_case'], f'q_base_W_Case{case}.npy')).ravel()
    base_check = float(np.max(np.abs(qb - q_saved)))

    folder = C.ORIGINAL['ofo' if method == 'OFO' else 'pso']
    T, P, Q = [np.load(os.path.join(folder, pattern.format(k))).ravel() for k in ('time', 'p_MV0', 'q_MV0')]

    # 1. article procedure, 0-31 h
    th = T / 3600 * 24 / 25 - 4.5
    ts = (th + 4.5) * 3600 * 25 / 24
    bi = interpolate.interp1d(times_large / 3600 * 24 / 25 - 4.5, pb,
                              bounds_error=False, fill_value='extrapolate')
    Eb, Eo = trapz(bi(th), x=ts) / 3.6e6, trapz(P, x=ts) / 3.6e6
    Ebd, Eod = trapz(pb, x=times_large) / 3.6e6, trapz(P, x=T) / 3.6e6
    EQb, EQo = trapz(np.abs(qb), x=times_large) / 3.6e6, trapz(np.abs(Q), x=T) / 3.6e6

    # 2. one 24-hour day
    idx = [int(np.argmin(np.abs(T - (3600 * h + 722.0)))) for h in range(24)]
    nxt = [int(np.argmin(np.abs(T - (3600 * (h + 1) + 2.0)))) for h in range(24)]
    assert max(abs(T[i] - (3600 * h + 722.0)) for h, i in enumerate(idx)) < 1e-6
    flat = max(max(abs(P[j] - P[i]), abs(Q[j] - Q[i])) for i, j in zip(idx, nxt))
    assert flat < 1e-3, flat
    Po, Qo = P[idx], Q[idx]
    E24b, E24o = Pd.sum() / 1e3, Po.sum() / 1e3
    Qab, Qao = np.abs(Qd).sum() / 1e3, np.abs(Qo).sum() / 1e3
    Qnb, Qno = Qd.sum() / 1e3, Qo.sum() / 1e3

    key = f'{method} Case {case}'
    res[key] = dict(
        base_case_check_max_dq_var=base_check,
        simulated_span_h=float(T[-1] / 3600),
        published=PUBLISHED[(method, case)],
        notebook_procedure_0_31h=dict(
            E_base_kWh=Eb, E_method_kWh=Eo, saving_kWh=Eb - Eo, saving_pct=100 * (Eb - Eo) / Eb,
            direct_E_base_kWh=Ebd, direct_E_method_kWh=Eod, direct_saving_kWh=Ebd - Eod,
            direct_saving_pct=100 * (Ebd - Eod) / Ebd,
            EQabs_base_kvarh=EQb, EQabs_method_kvarh=EQo, dQ_kvarh=EQb - EQo,
            dQ_pct=100 * (EQb - EQo) / EQb),
        day_24h=dict(
            E_base_kWh=E24b, E_method_kWh=E24o, saving_kWh=E24b - E24o,
            saving_pct=100 * (E24b - E24o) / E24b,
            EQabs_base_kvarh=Qab, EQabs_method_kvarh=Qao, dQabs_kvarh=Qab - Qao,
            dQabs_pct=100 * (Qab - Qao) / Qab,
            EQnet_base_kvarh=Qnb, EQnet_method_kvarh=Qno, dQnet_kvarh=Qnb - Qno,
            dQnet_pct=100 * (Qnb - Qno) / Qnb),
        hourly_kW=dict(base=(Pd / 1e3).round(3).tolist(), method=(Po / 1e3).round(3).tolist()),
        hourly_kvar=dict(base=(Qd / 1e3).round(3).tolist(), method=(Qo / 1e3).round(3).tolist()))
    a, d, p = res[key]['notebook_procedure_0_31h'], res[key]['day_24h'], PUBLISHED[(method, case)]
    print(f"{key}: Base-Case check max|dq| = {base_check:.3f} var; saved run spans 0-{T[-1]/3600:.2f} h")
    print(f"  published             : {p['saving_kWh']:7.2f} kWh ({p['saving_pct']} %)"
          + (f", |Q| {p['dQ_kvarh']} kvarh ({p['dQ_pct']} %)" if 'dQ_kvarh' in p else ''))
    print(f"  notebook 0-31 h       : interp {a['saving_kWh']:7.2f} kWh ({a['saving_pct']:.2f} %), "
          f"direct {a['direct_saving_kWh']:7.2f} kWh ({a['direct_saving_pct']:.2f} %), "
          f"|Q| {a['dQ_kvarh']:.1f} kvarh ({a['dQ_pct']:.2f} %)")
    print(f"  one 24-h day          : {d['saving_kWh']:7.2f} kWh ({d['saving_pct']:.2f} %) of "
          f"{d['E_base_kWh']:.1f} kWh; |Q| {d['dQabs_kvarh']:.1f} kvarh ({d['dQabs_pct']:.2f} %), "
          f"net Q {d['dQnet_kvarh']:.1f} kvarh ({d['dQnet_pct']:.2f} %)")

os.makedirs(C.RESULTS, exist_ok=True)
json.dump(res, open(os.path.join(C.RESULTS, 'published_energy_check.json'), 'w'), indent=1)
