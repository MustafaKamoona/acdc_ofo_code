"""24-hour evaluation of a setpoint policy on the pydae-uds model.

A policy is either one setpoint vector u (16 values, held for the whole day) or a
24 x 16 array (one vector per hour). For every hour h = 0..23 the loads of hour h
are applied and the steady state is computed. The loads are constant within each
hour, so each steady state holds for exactly one hour of physical time and

    E   = sum_h P_MV0(h) * 1 h                      active energy imported (kWh)
    Qn  = sum_h Q_MV0(h) * 1 h                      net reactive energy (kvarh)
    Qa  = sum_h |Q_MV0(h)| * 1 h                    integral of |Q_MV0| (kvarh); not a net energy

Constraint checks (performance evaluation, independent of what a controller measures):
    voltages : phase-to-neutral voltage of every LV AC bus, phases a, b, c, 0.95-1.05 pu
    currents : feeder-head phase currents R01, I01, C01, phases a, b, c, limits I_LIM
    setpoints: inside the bounds of the method (checked by the caller)
    converter loading |S|/S_max of the eight droop converters, with P the actual
               converter power (reference plus droop action) and Q the setpoint; reported
               for information (no method of the article constrains it).
"""
import numpy as np

import common as C


def _hour(model, load, u, h):
    params = C.base_params()
    params.update(C.setpoint_params(u))
    load.set_loads(h, params)
    model.ini(params)
    vpu = model.phase_voltages_pu()
    cur = model.feeder_currents()
    s_load = []
    for i, vsc in enumerate(C.VSCS):
        n = vsc['name']
        p = sum(model.get_value(f'p_vsc_{ph}_{n}') for ph in 'abc')
        q = sum(model.get_value(f'q_vsc_{ph}_{n}') for ph in 'abc')
        s_load.append(np.hypot(p, q) / vsc['S_max'])
    return {'p': model.get_value('p_MV0'), 'q': model.get_value('q_MV0'),
            'v_min': float(vpu.min()), 'v_max': float(vpu.max()),
            'cur': cur.ravel(), 'conv_loading': np.array(s_load)}


def evaluate_day(model, load, policy):
    """Hourly steady states for a fixed vector (16,) or an hourly policy (24, 16)."""
    U = np.asarray(policy, dtype=float)
    hourly = U.ndim == 2
    rows = [_hour(model, load, U[h] if hourly else U, h) for h in range(24)]
    return {k: np.array([r[k] for r in rows]) for k in rows[0]}


def metrics(d):
    loading = d['cur'] / np.repeat(C.I_LIM, 3)                      # 24 x 9
    v_bad = (d['v_min'] < C.V_MIN) | (d['v_max'] > C.V_MAX)
    i_bad = loading.max(axis=1) > 1.0
    return {
        'energy_kWh': float(d['p'].sum() / 1e3),
        'reactive_net_kvarh': float(d['q'].sum() / 1e3),
        'reactive_abs_integral_kvarh': float(np.abs(d['q']).sum() / 1e3),
        'v_min_pu': float(d['v_min'].min()), 'v_max_pu': float(d['v_max'].max()),
        'max_feeder_loading_pct': {f: float(100 * loading[:, 3 * i:3 * i + 3].max())
                                   for i, f in enumerate(('R01', 'I01', 'C01'))},
        'hours_voltage_violation': int(v_bad.sum()),
        'hours_current_violation': int(i_bad.sum()),
        'feasible_all_day': bool(not v_bad.any() and not i_bad.any()),
        'max_converter_loading_pct': {v['name']: float(100 * d['conv_loading'][:, i].max())
                                      for i, v in enumerate(C.VSCS)},
        'hourly_p_kW': (d['p'] / 1e3).round(4).tolist(),
        'hourly_q_kvar': (d['q'] / 1e3).round(4).tolist(),
        'hourly_max_feeder_loading_pct': (100 * loading.max(axis=1)).round(3).tolist(),
    }


def compare(base, other):
    """Savings of `other` relative to `base` (positive = lower import / lower reactive energy)."""
    def red(key):
        return base[key] - other[key], 100 * (base[key] - other[key]) / abs(base[key])
    e, ep = red('energy_kWh')
    qn, qnp = red('reactive_net_kvarh')
    qa, qap = red('reactive_abs_integral_kvarh')
    return {'saving_kWh': e, 'saving_pct': ep,
            'reactive_net_reduction_kvarh': qn, 'reactive_net_reduction_pct': qnp,
            'reactive_abs_integral_reduction_kvarh': qa, 'reactive_abs_integral_reduction_pct': qap}


def evaluate(model, load, policy):
    return metrics(evaluate_day(model, load, policy))
