"""Settings shared by the reproduction scripts: converters, operating settings,
load scenarios and the hourly steady states used by validate_model.py and
published_energy_check.py (the study itself is evaluated with evaluation.py)."""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..'))
MODEL_DIR = os.path.join(ROOT, 'model')
sys.path.insert(0, MODEL_DIR)
import cigre_eu_lv_acdc_tools as tools  # noqa: E402  (load profiles of the repository)

EXCEL = os.path.join(ROOT, 'data', 'cigre_lv.xlsx')
ORIGINAL = {k: os.path.join(ROOT, 'results', k) for k in ('ofo', 'pso', 'base_case')}  # saved by the notebooks
RESULTS = os.path.join(ROOT, 'results', 'reproduction')

# droop-controlled VSCs (article, Table 2): rating S_max (VA) and default active-power reference (pu)
VSCS = [
    {'bus_ac': 'R01', 'bus_dc': 'S01', 'K_acdc': 1e6, "name": "R01", "S_max": 150e3, "p_pu": -1},
    {'bus_ac': 'R10', 'bus_dc': 'S10', 'K_acdc': 1e6, "name": "R10", "S_max": 50e3, "p_pu": 1},
    {'bus_ac': 'R14', 'bus_dc': 'S14', 'K_acdc': 1e6, "name": "R14", "S_max": 20e3, "p_pu": 1},
    {'bus_ac': 'I02', 'bus_dc': 'H02', 'K_acdc': 1e6, "name": "I02", "S_max": 50e3, "p_pu": 0.5},
    {'bus_ac': 'C01', 'bus_dc': 'D01', 'K_acdc': 1e6, "name": "C01", "S_max": 150e3, "p_pu": -1},
    {'bus_ac': 'C09', 'bus_dc': 'D09', 'K_acdc': 1e6, "name": "C09", "S_max": 20e3, "p_pu": 0.5},
    {'bus_ac': 'C11', 'bus_dc': 'D11', 'K_acdc': 1e6, "name": "C11", "S_max": 50e3, "p_pu": 1},
    {'bus_ac': 'C16', 'bus_dc': 'D16', 'K_acdc': 1e6, "name": "C16", "S_max": 20e3, "p_pu": 1},
]
U_BASE_CASE = np.array([v for vsc in VSCS for v in (vsc['p_pu'], 0.0)])

V_BASE = 400.0 / np.sqrt(3)
V_MIN, V_MAX = 0.95, 1.05
I_LIM = np.array([500e3 / 690, 160e3 / 690, 300e3 / 690])   # R01, I01, C01 feeder heads (A)
MONITORED = ['R10', 'R14', 'I02', 'C09', 'C11', 'C16']


def base_params():
    """Operating settings of the notebooks: MV source at 1.04 pu, droop gains."""
    p = {"K_xif": 0.01,
         'e_ao_m_MV0': 1.04 * 11547.00, 'e_bo_m_MV0': 1.04 * 11547.00, 'e_co_m_MV0': 1.04 * 11547.00}
    for vsc in VSCS:
        p[f"K_acdc_{vsc['bus_ac']}"] = vsc['K_acdc']
    return p


def setpoint_params(u):
    """Per-phase converter references for u = [p_R01, q_R01, ..., p_C16, q_C16] (pu)."""
    out = {}
    for i, vsc in enumerate(VSCS):
        p, q = u[2 * i] * vsc['S_max'], u[2 * i + 1] * vsc['S_max']
        for ph in 'abc':
            out[f'p_vsc_{ph}_ref_{vsc["name"]}'] = p / 3
            out[f'q_vsc_{ph}_{vsc["name"]}'] = q / 3
    return out


def loads(case):
    """Load object of the repository for workbook sheet 'Case <case>'."""
    L = tools.loads()
    L.case = f'Case {case}'
    L.read(EXCEL)
    return L


def evaluate_day(model, load, u):
    """Hourly steady states (hours 0-23) with the fixed setpoint vector u.

    Returns hourly p_MV0 and q_MV0 (W, var), the minimum and maximum phase-to-neutral
    voltage over all LV AC buses and phases (pu), the nine feeder-head phase
    currents (A), and the measured quantities used by the OFO (phase-a voltages of
    the six monitored buses, phase-a feeder currents)."""
    rows = {k: [] for k in ('p', 'q', 'v_min', 'v_max', 'cur', 'vmon')}
    for h in range(24):
        params = base_params()
        params.update(setpoint_params(u))
        load.set_loads(h, params)
        model.ini(params)
        vpu = model.phase_voltages_pu()
        rows['p'].append(model.get_value('p_MV0'))
        rows['q'].append(model.get_value('q_MV0'))
        rows['v_min'].append(float(vpu.min()))
        rows['v_max'].append(float(vpu.max()))
        rows['cur'].append(model.feeder_currents().ravel().tolist())
        rows['vmon'].append([model.get_value(f'v_anm_{b}') / V_BASE for b in MONITORED])
    return {k: np.array(v) for k, v in rows.items()}

