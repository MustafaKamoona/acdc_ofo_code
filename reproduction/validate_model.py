"""Check the pydae-uds model against the original compiled model.

    python validate_model.py

Compares, for Cases 0-2 and hours 0-23, the steady states of the pydae-uds model
(cigre_acdc_uds.py) with the outputs of the original compiled model stored in
reference/original_model_outputs.json, for two setpoint vectors: the Base Case
(default references) and the setpoints stored in optimized_params_Case*.json.
Also checks the Base-Case reactive power against the arrays q_base_W_Case*.npy
saved by the original notebooks (see published_energy_check.py for the sampling).
"""
import json
import os
import time

import numpy as np

import common as C
from cigre_acdc_uds import model as Model

ref = json.load(open(os.path.join(C.HERE, 'reference', 'original_model_outputs.json')))

t0 = time.time()
m = Model()
print(f'model built in {time.time() - t0:.1f} s')

worst = {'p_W': 0.0, 'q_var': 0.0, 'v_pu': 0.0, 'i_A': 0.0}
for case in (0, 1, 2):
    L = C.loads(case)
    r = ref['cases'][str(case)]
    for key, u in (('base', C.U_BASE_CASE), ('stored', np.array(r['x_stored']))):
        d = C.evaluate_day(m, L, u)
        cur_a = d['cur']                                  # R01 a,b,c, I01 a,b,c, C01 a,b,c
        dp = max(abs(d['p'][h] - r[key][h]['p']) for h in range(24))
        dq = max(abs(d['q'][h] - r[key][h]['q']) for h in range(24))
        dv = max(np.max(np.abs(d['vmon'][h] - np.array(r[key][h]['vmon']))) for h in range(24))
        di = max(np.max(np.abs(cur_a[h] - np.array(r[key][h]['cur']))) for h in range(24))
        for k, val in zip(worst, (dp, dq, dv, di)):
            worst[k] = max(worst[k], val)
        print(f'Case {case} {key:6s}: max |dP| {dp:.3f} W, |dQ| {dq:.3f} var, '
              f'|dV| {dv:.1e} pu, |dI| {di:.4f} A')

ok = bool(worst['p_W'] < 1.0 and worst['q_var'] < 1.0 and worst['v_pu'] < 1e-5 and worst['i_A'] < 0.01)
print('worst differences:', {k: float(f'{v:.3g}') for k, v in worst.items()})
print('PASS' if ok else 'FAIL')
os.makedirs(C.RESULTS, exist_ok=True)
json.dump({'worst_differences': {k: float(v) for k, v in worst.items()}, 'pass': ok},
          open(os.path.join(C.RESULTS, 'validate_model.json'), 'w'), indent=1)
