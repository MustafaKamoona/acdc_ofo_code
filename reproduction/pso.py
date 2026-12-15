"""PSO benchmark of the article, as implemented in the notebooks
cigre_eu_lv_acdc_base_New_PSO_Main_Code_case{0,1,2}_New[_50_Iter].ipynb.

The class below is the TraditionalPSOHour class of those notebooks. Particle
initialisation, velocity and position updates, personal/global best logic, bounds,
penalties and the order of the random draws are unchanged. Differences:
  - the load object is passed to the constructor (a global variable in the notebooks);
  - the progress plots are removed and the iteration history is stored in `history`;
  - the five sub-steps of one hour are replaced by one steady-state evaluation: the
    model has no dynamic states that change the steady state within the hour, so
    all sub-steps of the notebooks return the same operating point (checked against
    the original compiled model, see validate_model.py);
  - the number of particles and iterations are constructor arguments
    (notebooks: 2 x 15 in *_New, 15 x 50 in *_New_50_Iter).

The random draws use NumPy's global generator, as in the notebooks; set
np.random.seed() before optimize() for a reproducible run.

Fitness (loads of hour 20):
    score = p_MV0 + 1e12 * sum_{15 buses, 3 phases} [max(0, v - 1.05)^2 + max(0, 0.95 - v)^2]
                  + 1e12 * sum_{R01, I01, C01; a, b, c} max(0, i - i_max)
Bounds: P in [-1, 1] pu, Q in [-0.4, 0.4] pu.
"""
import numpy as np

import common as C

MONITORED_PSO = ['R01', 'R11', 'R15', 'R16', 'R17', 'R18', 'I02',
                 'C01', 'C12', 'C13', 'C14', 'C17', 'C18', 'C19', 'C20']


class TraditionalPSOHour:

    def __init__(self, model, params, vscs, load, num_particles=2, max_iter=15, hour=20):
        self.model, self.params, self.vscs, self.load = model, params.copy(), vscs, load
        self.N_vsc = len(vscs)
        self.hour = hour
        self.num_particles = num_particles
        self.max_iter = max_iter
        self.w, self.c1, self.c2 = 0.85, 1.3, 1.3
        self.bounds = [(-1, 1), (-0.4, 0.4)] * self.N_vsc
        self.V_min, self.V_max = 0.95, 1.05
        self.voltage_penalty = 1e12
        self.current_penalty = 1e12
        self.phase_limits = {'R01': 500e3 / 690, 'I01': 160e3 / 690, 'C01': 300e3 / 690}
        self.personal_bests = {'positions': None, 'scores': np.full(num_particles, np.inf)}
        self.best_overall = {'position': None, 'score': np.inf}
        self.history = []
        self.n_evals = 0

    def evaluate(self, x):
        params = self.params.copy()
        params.update(C.setpoint_params(x))
        self.load.set_loads(self.hour, params)
        self.model.ini(params)
        self.n_evals += 1
        m = self.model
        voltage_viol = 0.0
        for bus in MONITORED_PSO:
            for ph in 'abc':
                v_pu = abs(m.get_value(f'v_{ph}nm_{bus}')) / C.V_BASE
                voltage_viol += max(0, v_pu - self.V_max) ** 2 + max(0, self.V_min - v_pu) ** 2
        phase_violations = np.zeros(9)
        cur = m.feeder_currents()                                  # R01, I01, C01 x a, b, c
        for k, area in enumerate(('R01', 'I01', 'C01')):
            for ph in range(3):
                phase_violations[3 * k + ph] = max(0.0, cur[k, ph] - self.phase_limits[area])
        current_viol = float(np.sum(phase_violations))
        p = m.get_value('p_MV0')
        return {'score': p + self.voltage_penalty * voltage_viol + self.current_penalty * current_viol,
                'p_MV0': p, 'voltage_violation': voltage_viol, 'current_violation': current_viol}

    def optimize(self):
        lo = [b[0] for b in self.bounds]
        hi = [b[1] for b in self.bounds]
        particles = np.random.uniform(low=lo, high=hi, size=(self.num_particles, 2 * self.N_vsc))
        self.personal_bests['positions'] = particles.copy()
        velocities = np.zeros_like(particles)

        r0 = self.evaluate(particles[0])
        self.best_overall = {'position': particles[0].copy(), 'score': r0['score']}

        for iteration in range(self.max_iter):
            for i in range(self.num_particles):
                res = self.evaluate(particles[i])
                if res['score'] < self.personal_bests['scores'][i]:
                    self.personal_bests['positions'][i] = particles[i].copy()
                    self.personal_bests['scores'][i] = res['score']
            best_idx = np.argmin(self.personal_bests['scores'])
            if self.personal_bests['scores'][best_idx] < self.best_overall['score']:
                self.best_overall = {'position': self.personal_bests['positions'][best_idx].copy(),
                                     'score': self.personal_bests['scores'][best_idx]}
            self.history.append({'iteration': iteration + 1,
                                 'best_score': float(self.best_overall['score']),
                                 'best_position': self.best_overall['position'].tolist()})

            r1 = np.random.random((self.num_particles, 2 * self.N_vsc))
            r2 = np.random.random((self.num_particles, 2 * self.N_vsc))
            cognitive = self.c1 * r1 * (self.personal_bests['positions'] - particles)
            social = self.c2 * r2 * (self.best_overall['position'] - particles)
            velocities = self.w * velocities + cognitive + social
            particles += velocities
            particles = np.clip(particles, lo, hi)

        return self.best_overall['position'].reshape(self.N_vsc, 2)
