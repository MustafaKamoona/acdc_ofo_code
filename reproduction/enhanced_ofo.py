"""Measurement-driven OFO of the article (Algorithm 2), as implemented in the
notebooks cigre_eu_lv_acdc_base_CONST_OFO_Droops_Case_{0,1,2}_New.ipynb.

The class below is the EnhancedOFO class of those notebooks. The numerical
operations, parameter values and update order are unchanged. The only
differences are:
  - the load object is passed to the constructor instead of being a global
    variable of the notebook;
  - the finite-difference step (0.01 pu) is the attribute `delta`, with the
    same default value;
  - the solve() method records the iteration history (`self.history`) and
    no longer prints it unless verbose=True.

The random term used while beta >= 0.5 draws from NumPy's global generator, as in
the notebooks; set np.random.seed() before solve() for a reproducible run.

Measurements: phase-a voltage of buses R10, R14, I02, C09, C11, C16 and the
phase-a current of the three feeder heads (LV side of the MV/LV transformers).
Controls: u = [p_R01, q_R01, ..., p_C16, q_C16] in pu of each converter rating.
"""
import numpy as np


class EnhancedOFO:

    def __init__(self, model, params, vscs, load):
        self.model = model
        self.params = params.copy()
        self.vscs = vscs
        self.load = load
        self.V_base = 400.0/np.sqrt(3)
        self.N_vsc = len(vscs)

        # OFO parameters
        self.alpha_p = 25    # step size, active power
        self.alpha_q = 15    # step size, reactive power
        self.rho = 0.000079  # penalty parameter
        self.max_iter = 15   # iteration budget
        self.delta = 0.01    # finite-difference step for the sensitivity of p_MV0 (pu)

        # beta schedule: reduced by beta_step after every feasible iteration
        self.beta = 1.0
        self.beta_step = 0.1

        # constraints
        self.V_min = 0.95    # pu
        self.V_max = 1.05    # pu
        self.current_limits = np.array([
            500e3/690,   # residential feeder (724.6 A)
            160e3/690,   # industrial feeder (231.9 A)
            300e3/690    # commercial feeder (434.8 A)
        ])

        # initial controls: default references, zero reactive power
        self.u = np.zeros(2 * self.N_vsc)
        for i, vsc in enumerate(vscs):
            self.u[2*i] = vsc['p_pu']
            self.u[2*i+1] = 0.0

        # dual and slack variables
        self.mu_v_upper = np.zeros(6)
        self.mu_v_lower = np.zeros(6)
        self.mu_i = np.zeros(3)
        self.s_v_upper = np.zeros(6)
        self.s_v_lower = np.zeros(6)
        self.s_i = np.zeros(3)

        self.history = []

    def get_measurements(self):
        voltages = np.array([
            self.model.get_value('v_anm_R10')/self.V_base,
            self.model.get_value('v_anm_R14')/self.V_base,
            self.model.get_value('v_anm_I02')/self.V_base,
            self.model.get_value('v_anm_C09')/self.V_base,
            self.model.get_value('v_anm_C11')/self.V_base,
            self.model.get_value('v_anm_C16')/self.V_base
        ])

        currents = np.array([
            np.sqrt(self.model.get_value('i_t_MV0_R01_2_0_r')**2 +
                    self.model.get_value('i_t_MV0_R01_2_0_i')**2),
            np.sqrt(self.model.get_value('i_t_MV0_I01_2_0_r')**2 +
                    self.model.get_value('i_t_MV0_I01_2_0_i')**2),
            np.sqrt(self.model.get_value('i_t_MV0_C01_2_0_r')**2 +
                    self.model.get_value('i_t_MV0_C01_2_0_i')**2)
        ])

        p_MV0 = self.model.get_value('p_MV0')
        return voltages, currents, p_MV0

    def apply_controls(self, u):
        params = self.params.copy()
        for i, vsc in enumerate(self.vscs):
            p = u[2*i] * vsc['S_max']
            q = u[2*i+1] * vsc['S_max']
            params.update({
                f'p_vsc_a_ref_{vsc["name"]}': p/3,
                f'p_vsc_b_ref_{vsc["name"]}': p/3,
                f'p_vsc_c_ref_{vsc["name"]}': p/3,
                f'q_vsc_a_{vsc["name"]}': q/3,
                f'q_vsc_b_{vsc["name"]}': q/3,
                f'q_vsc_c_{vsc["name"]}': q/3
            })
        self.optimized_params = params.copy()
        self.model.ini(params, 'xy_0.json')
        self.model.run(1.0, params)
        return params

    def solve(self, alpha=15, par=33, zeta=20, verbose=False):
        """Run the OFO with the loads of hour `zeta` (alpha and par are unused,
        kept from the original signature)."""
        self.load.set_loads(zeta, self.params)
        self.model.ini(self.params, 'xy_0.json')

        best_u = None
        best_p = float('inf')
        best_violation = float('inf')

        for iteration in range(self.max_iter):
            # apply controls and measure
            self.apply_controls(self.u)
            voltages, currents, p_MV0 = self.get_measurements()

            # beta schedule
            if iteration > 0 and np.all(voltages >= self.V_min) and \
               np.all(voltages <= self.V_max) and \
               np.all(currents <= self.current_limits):
                self.beta = max(0.0, self.beta - self.beta_step)

            # constraint violations
            voltage_violations_upper = np.maximum(0, voltages - self.V_max)
            voltage_violations_lower = np.maximum(0, self.V_min - voltages)
            current_violations = np.maximum(0, currents - self.current_limits)

            total_violation = np.sum(voltage_violations_upper) + \
                np.sum(voltage_violations_lower) + \
                np.sum(current_violations)

            # best solution: lowest violation, then lowest p_MV0
            if (total_violation < best_violation) or \
               (total_violation == best_violation and p_MV0 < best_p):
                best_p = p_MV0
                best_u = self.u.copy()
                best_violation = total_violation

            self.history.append({'iteration': iteration + 1, 'beta': self.beta,
                                 'p_MV0_kW': p_MV0/1000, 'violation': float(total_violation),
                                 'v_min_pu': float(np.min(voltages)),
                                 'v_max_pu': float(np.max(voltages)),
                                 'currents_A': currents.tolist(), 'u': self.u.tolist()})

            # slack variables
            self.s_v_upper = np.maximum(0, -self.mu_v_upper/self.rho - voltage_violations_upper)
            self.s_v_lower = np.maximum(0, -self.mu_v_lower/self.rho - voltage_violations_lower)
            self.s_i = np.maximum(0, -self.mu_i/self.rho - current_violations)

            # dual variables
            self.mu_v_upper = np.maximum(0, self.mu_v_upper + self.rho*(voltage_violations_upper - self.s_v_upper))
            self.mu_v_lower = np.maximum(0, self.mu_v_lower + self.rho*(voltage_violations_lower - self.s_v_lower))
            self.mu_i = np.maximum(0, self.mu_i + self.rho*(current_violations - self.s_i))

            # gradients
            grad_p = 0.0
            grad_q = 0.0

            # finite-difference sensitivity of p_MV0 when beta < 0.5
            if self.beta < 0.5:
                current_p_MV0 = p_MV0
                perturbed_grad = np.zeros(self.N_vsc)
                for i in range(self.N_vsc):
                    u_pert = self.u.copy()
                    u_pert[2*i] += self.delta
                    self.apply_controls(u_pert)
                    _, _, p_pert = self.get_measurements()
                    perturbed_grad[i] = (p_pert - current_p_MV0)/self.delta
                grad_p += 0.1 * np.mean(perturbed_grad)
            else:
                grad_p += 0.1 * np.random.randn()

            # constraint terms
            if np.any(voltages < self.V_min):
                grad_q += -5.0 * np.sum(self.mu_v_lower * (self.V_min - voltages))
            if np.any(voltages > self.V_max):
                grad_q += 5.0 * np.sum(self.mu_v_upper * (voltages - self.V_max))
            if np.any(current_violations > 0):
                grad_p += -3.0 * np.sum(self.mu_i * current_violations)
                grad_q += -1.0 * np.sum(self.mu_i * current_violations)

            # control update and limits
            for i in range(self.N_vsc):
                self.u[2*i] -= self.alpha_p * grad_p / self.N_vsc
                self.u[2*i+1] -= self.alpha_q * grad_q / self.N_vsc

            self.u[::2] = np.clip(self.u[::2], -1, 1)
            self.u[1::2] = np.clip(self.u[1::2], -0.7, 0.7)

            if verbose:
                print(f"Iter {iteration+1}: beta={self.beta:.1f} | p_MV0={p_MV0/1000:.2f} kW | "
                      f"V=[{np.min(voltages):.3f}-{np.max(voltages):.3f}] pu | "
                      f"I=[{currents[0]:.1f},{currents[1]:.1f},{currents[2]:.1f}] A | "
                      f"Viol={total_violation:.4f}")

        # final result: best iterate
        self.u = best_u
        final_params = self.apply_controls(self.u)
        return self.u.reshape(self.N_vsc, 2), final_params
