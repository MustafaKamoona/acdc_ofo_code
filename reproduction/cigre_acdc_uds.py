"""Hybrid AC/DC CIGRE European LV network built with pydae-uds (CasADi backend).

This module replaces the compiled model of the original notebooks
(cigre_eu_lv_acdc.py + solver_ini/solver_run, generated with pydae 0.53.5 and the
former pydae.urisi builder, Windows only) by a portable model built at run time
from the same network file, ../model/cigre_eu_lv_acdc.hjson.

The network is algebraic (the only dynamic state is the frequency integrator of
the MV source), so each operating point is the steady state of the DAE system,
solved with a sparse Newton method on the CasADi residual and Jacobian.

The class `model` offers the subset of the original model interface used by the
OFO code (ini, run, get_value), so the original EnhancedOFO class runs unchanged:

    ini(params)     steady state for the parameters/inputs in `params`
    run(t, params)  same steady state (the original run() integrates in time and
                    reaches this steady state, as the network has no dynamics)
    get_value(name) algebraic variable, parameter, input or output by name;
                    'v_{a,b,c}nm_<bus>' returns the phase-to-neutral voltage
                    magnitude (V), as in the original model.

Converters are lossless (A = B = C = 0 in the hjson), as in the original model.
"""
import json
import os
import re

import casadi as ca
import hjson
import numpy as np
import scipy.sparse.linalg as spla

HERE = os.path.dirname(os.path.abspath(__file__))
HJSON = os.path.join(HERE, '..', 'model', 'cigre_eu_lv_acdc.hjson')

V_BASE = 400.0 / np.sqrt(3)
# droop-controlled converters (AC bus, rating S_max in VA) of the article (Table 2)
DROOP_VSCS = ['R01', 'R10', 'R14', 'I02', 'C01', 'C09', 'C11', 'C16']


class model:

    def __init__(self, hjson_file=HJSON, name='cigre_acdc_uds'):
        from pydae.uds import UdsBuilder
        from pydae.core.builder import CasadiBuilder

        data = json.loads(json.dumps(hjson.load(open(hjson_file))))
        grid = UdsBuilder(data, use_casadi=True)
        grid.uz_jacs = False
        grid.verbose = False
        grid.construct(name)
        sd = CasadiBuilder(grid.sys_dict).build().sys_dict
        self.sys_dict = sd

        v_sym = ca.vertcat(*sd['x_list'], *sd['y_ini_list'])
        q_sym = ca.vertcat(*sd['p_list'], *sd['u_ini_list'])
        f_sym = ca.vertcat(*sd['f_list'], *sd['g_list'])
        self.v_names = [s.name() for s in sd['x_list'] + sd['y_ini_list']]
        self.q_names = [s.name() for s in sd['p_list'] + sd['u_ini_list']]
        self.v_idx = {n: i for i, n in enumerate(self.v_names)}
        self.q_idx = {n: i for i, n in enumerate(self.q_names)}
        self.F = ca.Function('F', [v_sym, q_sym], [f_sym])
        self.J = ca.Function('J', [v_sym, q_sym], [ca.jacobian(f_sym, v_sym)])

        # outputs of the model (powers, currents, ...)
        self.h_names = list(sd['h_dict'].keys())
        self.H = ca.Function('H', [v_sym, q_sym], [ca.vertcat(*sd['h_dict'].values())])
        self.h_idx = {n: i for i, n in enumerate(self.h_names)}

        # AC buses with a neutral conductor (all LV AC buses)
        self.ac_buses = [b['name'] for b in grid.data['buses']
                         if b['name'] != 'MV0' and f"V_{b['name']}_3_r" in self.v_idx]

        q0 = {**sd['params_dict'], **sd['u_ini_dict']}
        self.q0 = np.array([float(q0.get(n, 0.0)) for n in self.q_names])
        v0 = np.zeros(len(self.v_names))
        for n, val in sd['xy_0_dict'].items():
            if n in self.v_idx:
                v0[self.v_idx[n]] = val
        self.v_flat = v0
        self.v = None
        self.q = self.q0.copy()
        self._h = None
        self.n_solves = 0

    # ------------------------------------------------------------------ inputs
    def _q_vector(self, params):
        q = self.q0.copy()
        for k, val in params.items():
            if k in self.q_idx:
                q[self.q_idx[k]] = val
            else:
                raise KeyError(f'unknown parameter or input: {k}')
        return q

    # ------------------------------------------------------------------ solver
    def _newton(self, v, q, max_it=40, tol=1e-7):
        for _ in range(max_it):
            r = np.array(self.F(v, q)).ravel()
            if not np.all(np.isfinite(r)):
                return v, False
            if np.max(np.abs(r)) < tol:
                return v, True
            v = v + spla.spsolve(self.J(v, q).sparse().tocsc(), -r)
        return v, False

    def _solve(self, q):
        """Steady state: warm start from the last solution, otherwise a flat start
        with continuation on the droop gains."""
        self.n_solves += 1
        if self.v is not None:
            v, ok = self._newton(self.v.copy(), q)
            if ok:
                return v
        k_idx = [i for n, i in self.q_idx.items() if re.fullmatch(r'K_acdc_[A-Z]\d\d', n)]
        k_target = q[k_idx].copy()
        v = self.v_flat.copy()
        for s in (0.0, 0.01, 0.1, 0.3, 1.0):
            qs = q.copy()
            qs[k_idx] = s * k_target
            v, ok = self._newton(v, qs)
            if not ok:
                raise RuntimeError(f'steady state not found (continuation step {s})')
        return v

    def ini(self, params, xy_0=None):
        """Steady state for `params` (xy_0 is accepted for compatibility and ignored)."""
        q = self._q_vector(params)
        self.v = self._solve(q)
        self.q = q
        self._h = None
        return True

    def run(self, t, params):
        return self.ini(params)

    # ------------------------------------------------------------------ outputs
    def get_value(self, name):
        if name in self.v_idx:
            return float(self.v[self.v_idx[name]])
        if name in self.h_idx:
            if self._h is None:
                self._h = np.array(self.H(self.v, self.q)).ravel()
            return float(self._h[self.h_idx[name]])
        m = re.fullmatch(r'v_([abc])nm_(\w+)', name)
        if m:
            ph, bus = 'abc'.index(m.group(1)), m.group(2)
            return float(abs(self._phasor(bus, ph) - self._phasor(bus, 3)))
        if name in self.q_idx:
            return float(self.q[self.q_idx[name]])
        raise KeyError(name)

    def _phasor(self, bus, k):
        return self.v[self.v_idx[f'V_{bus}_{k}_r']] + 1j * self.v[self.v_idx[f'V_{bus}_{k}_i']]

    def phase_voltages_pu(self):
        """Phase-to-neutral voltage magnitudes (pu of 230.94 V) of every LV AC bus,
        shape (n_buses, 3), rows ordered as self.ac_buses."""
        out = np.zeros((len(self.ac_buses), 3))
        for i, b in enumerate(self.ac_buses):
            vn = self._phasor(b, 3)
            for ph in range(3):
                out[i, ph] = abs(self._phasor(b, ph) - vn) / V_BASE
        return out

    def feeder_currents(self):
        """Phase currents (A) on the LV side of the three MV/LV transformers,
        shape (3 feeders R01, I01, C01, 3 phases)."""
        return np.array([[self.get_value(f'i_t_MV0_{f}_2_{ph}_m') for ph in range(3)]
                         for f in ('R01', 'I01', 'C01')])
