"""Article-aligned OFO: post-publication implementation of the formulation stated in
the article (Eqs. 17-34, Algorithm 2). It did NOT produce the published results;
those come from the historical algorithm (enhanced_ofo.py).

Stated formulation implemented
------------------------------
u  in R^16, u = [P1, Q1, ..., P8, Q8] (pu of each converter rating)          Eq. 17
y  = [V_R10, V_R14, V_I02, V_C09, V_C11, V_C16, I_RES, I_IND, I_COM, P_MV0]  Eq. 19
L  = beta P_MV0 + (1 - beta)(v - v_ref)' W_v (v - v_ref)
     + mu'(g + s) + rho/2 ||g + s||^2                                         Eq. 29
g  = [v - V_max; V_min - v; i - I_max] (signed, <= 0 when feasible)           Eqs. 24-27
s  = max(0, -mu/rho - g)                                                      Eq. 30
H  = dy/du estimated column by column, (y(u + delta e_j) - y(u)) / delta      Eq. 33
grad_u = H' grad_y  (chain rule)                                              Eq. 22
u <- Proj(u - D_alpha grad_u), D_alpha = diag(alpha_p, alpha_q, ...)         Eq. 21
mu <- max(0, mu + rho (g + s))                                                Eq. 31 / Alg. 2
beta <- max(0, beta - 0.1) after every iteration that meets all constraints   Sec. 4.2
alpha_p = 25, alpha_q = 15, rho = 7.9e-5, delta = 0.01 pu, 15 iterations,
bounds P in [-1, 1], Q in [-0.4, 0.4] ("same as for PSO", Algorithm 2).

Interpretations (not specified in the article; documented in REPRODUCIBILITY.md)
-----------------------------------------------------------------------------
1. grad_y is the gradient of Eq. 29 with respect to y:
       beta e_P + 2 (1 - beta) W_v (v - v_ref) + (dg/dy)' (mu + rho (g + s)).
   Eq. 23 as printed omits the beta e_P term of its own objective; it is included.
2. Sign of s in the dual update: with s from Eq. 30, mu + rho (g + s) =
   max(0, mu + rho g) is the standard multiplier update for g + s = 0, s >= 0, and
   matches Eq. 29 and Algorithm 2 (line 20). Eq. 31 prints g - s; not used.
3. v_ref = 1.0 pu and W_v = identity (values not given).
4. Units: v in pu of 230.94 V (phase a, as the original implementation), feeder
   currents in A (the limits of the article are given in A), P_MV0 in MW (pu of
   1 MVA). The article states no scaling of P_MV0; MW makes the step sizes
   alpha_p, alpha_q act on gradients of order 1e-3..1e-2 pu/pu.
5. Feeder current I_RES, I_IND, I_COM = largest of the three phase currents,
   so that the per-phase limits of Algorithm 2 are enforced with n_i = 3 (Eq. 19).
6. Sensitivities: Eq. 34 perturbs only the active-power inputs, which leaves the
   reactive-power gradient undefined. Default sensitivity='full' estimates all 16
   columns (Eq. 33); sensitivity='active' uses the 8 active-power columns and keeps
   Q at its initial value. At an upper bound the difference is taken backwards.
7. The gradient is computed at every iteration. Algorithm 2 computes it only when
   beta < 0.5 and gives no update rule otherwise; that gating is not applied.
8. The result is the last iterate u_K (online feedback: the controller applies its
   current setpoint), with mu, s, beta kept internal to one run.
"""
import numpy as np

import common as C

V_REF = 1.0
P_SCALE = 1e-6          # W -> MW


class ArticleAlignedOFO:

    def __init__(self, model, params, vscs, load, alpha_p=25.0, alpha_q=15.0, rho=7.9e-5,
                 delta=0.01, max_iter=15, beta0=1.0, beta_step=0.1, sensitivity='full',
                 q_bound=0.4, noise_sigma=0.0, rng=None):
        self.model, self.params, self.vscs, self.load = model, params.copy(), vscs, load
        self.N = len(vscs)
        self.alpha = np.array([alpha_p, alpha_q] * self.N)
        self.rho, self.delta, self.max_iter = rho, delta, max_iter
        self.beta0, self.beta_step = beta0, beta_step
        self.sensitivity = sensitivity
        self.lo = np.array([-1.0, -q_bound] * self.N)
        self.hi = np.array([1.0, q_bound] * self.N)
        self.noise_sigma = noise_sigma
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.u = np.array([v for vsc in vscs for v in (vsc['p_pu'], 0.0)])
        self.n_evals = 0

    # ------------------------------------------------------------ plant interface
    def measure(self, u, hour):
        params = self.params.copy()
        params.update(C.setpoint_params(u))
        self.load.set_loads(hour, params)
        self.model.ini(params)
        self.n_evals += 1
        m = self.model
        v = np.array([m.get_value(f'v_anm_{b}') / C.V_BASE for b in C.MONITORED])
        i = m.feeder_currents().max(axis=1)                     # R01, I01, C01
        p = m.get_value('p_MV0') * P_SCALE
        y = np.concatenate([v, i, [p]])
        if self.noise_sigma > 0:
            y = y * (1 + self.noise_sigma * self.rng.standard_normal(y.size))
        return y

    @staticmethod
    def constraints(y):
        v, i = y[:6], y[6:9]
        return np.concatenate([v - C.V_MAX, C.V_MIN - v, i - C.I_LIM])

    def sensitivity_matrix(self, u, y0, hour):
        cols = range(2 * self.N) if self.sensitivity == 'full' else range(0, 2 * self.N, 2)
        H = np.zeros((y0.size, 2 * self.N))
        for j in cols:
            d = self.delta if u[j] + self.delta <= self.hi[j] else -self.delta
            up = u.copy()
            up[j] += d
            H[:, j] = (self.measure(up, hour) - y0) / d
        return H

    # ------------------------------------------------------------ algorithm
    def solve(self, hour=20, u0=None):
        u = self.u.copy() if u0 is None else np.clip(np.asarray(u0, float), self.lo, self.hi)
        mu = np.zeros(15)
        beta = self.beta0
        dg_dy = np.zeros((15, 10))                               # g = A y + b
        dg_dy[0:6, 0:6] = np.eye(6)
        dg_dy[6:12, 0:6] = -np.eye(6)
        dg_dy[12:15, 6:9] = np.eye(3)
        history = []
        for k in range(self.max_iter):
            y = self.measure(u, hour)
            g = self.constraints(y)
            s = np.maximum(0.0, -mu / self.rho - g)                          # Eq. 30
            lam = mu + self.rho * (g + s)                                    # = max(0, mu + rho g)
            grad_y = np.zeros(10)
            grad_y[9] = beta
            grad_y[:6] += 2 * (1 - beta) * (y[:6] - V_REF)
            grad_y += dg_dy.T @ lam
            H = self.sensitivity_matrix(u, y, hour)
            grad_u = H.T @ grad_y                                            # Eq. 22
            u_new = np.clip(u - self.alpha * grad_u, self.lo, self.hi)       # Eq. 21
            mu = lam                                                         # Eq. 31 (+s)
            feasible = bool(np.all(g <= 0))
            history.append({'iteration': k + 1, 'beta': beta, 'p_MV0_kW': y[9] / P_SCALE / 1e3,
                            'v_min_pu': float(y[:6].min()), 'v_max_pu': float(y[:6].max()),
                            'currents_A': y[6:9].tolist(),
                            'violation_norm': float(np.linalg.norm(np.maximum(g, 0))),
                            'step_norm': float(np.linalg.norm(u_new - u)), 'u': u.tolist()})
            if feasible:
                beta = max(0.0, beta - self.beta_step)
            u = u_new
        self.u, self.history = u, history
        return u
