# Technical notes: implementation, evaluation and reproducibility

These notes accompany the article (Results in Engineering 32 (2026) 113217). They describe the
implementations, the numerical evaluation procedures and the reproducibility of the published
results. The materials are of three kinds:

* **original research materials**: the notebooks in `notebooks/` and their saved outputs in
  `results/ofo/`, `results/pso/` and `results/base_case/` (published results) and
  `results/development/` (earlier runs);
* **historical implementations**: `reproduction/enhanced_ofo.py` (OFO) and `reproduction/pso.py`
  (PSO), ports of the classes of the notebooks to the current PyDAE, without algorithmic changes;
* **article-aligned OFO**: `reproduction/article_aligned_ofo.py`, an additional implementation of
  the equations of the article. It was not used for the published results.

The numbers below are produced by the scripts in `reproduction/` (outputs in
`results/reproduction/`) with the environment of `requirements.txt`.

## 1. Network model and PyDAE

The original model was generated with the `pydae.urisi` builder of a 2024-2025 PyDAE
development version (PyDAE 0.53.5 in the article) and compiled into a machine-specific
extension. `reproduction/cigre_acdc_uds.py` builds the same `model/cigre_eu_lv_acdc.hjson` with
pydae-uds 1.3.0 and pydae 1.10.0 (CasADi 3.8.2) and computes the steady state by Newton's method.

`validate_model.py` compares the two models over Cases 0-2, hours 0-23, with the default
and the stored OFO setpoints (`reproduction/reference/original_model_outputs.json`, outputs of the original
compiled model). Largest differences: 0.010 W and 0.016 var at MV0, 4.8e-7 pu in the monitored
voltages, 0.0045 A in the feeder-head currents. pydae 1.9.0 gives the same results as 1.10.0.
The update of PyDAE changes no published number.

## 2. Published figures recomputed from the saved arrays

`published_energy_check.py` recomputes the energy figures from the saved arrays
`results/ofo/OFO_simulation_*`, `results/pso/PSO_simulation_*` and `results/base_case/q_base_W_*`.
The Base Case rebuilt with the new model matches `q_base_W_Case*.npy` to 0.016 var.

| Quantity | Published | Notebook calculation (0-31 h) | One day (hours 0-23) |
|---|---|---|---|
| OFO energy saving, Cases 0/1/2 (kWh) | 125.5 / 161.2 / 121.0 | 125.51 / 161.17 / 120.97 | 87.00 / 111.88 / 81.82 (0.97 / 0.91 / 0.67 %) |
| OFO reactive-energy reduction, Cases 0/1/2 (%) | 2.5 / 68.2 / 26.0 | 2.54 / 68.24 / 26.02 (from \|Q\|) | net 2.10 / 71.54 / 23.66; \|Q\| 2.10 / 65.51 / 23.66 |
| PSO 2x15 energy saving, Cases 0/1/2 (kWh) | 105.4 / 74.7 / 73.7 | 105.38 / 74.71 / 73.71 | 65.91 / 44.91 / 42.66 |
| PSO 15x50 energy saving, Case 2 (kWh) | 122.68 | 61.55 | 31.63 |

* **Time window.** The saved runs span 31 h (hours 0-23 followed by hours 0-6 of the next day)
  and the published energies integrate the whole run. The night hours, where the relative
  savings are largest, are therefore counted twice. The one-day column uses hours 0-23 only:
  the loads are constant within each hour, so E = sum_h P_MV0(h) x 1 h.
* **Reactive energy.** The published reductions use the integral of \|Q_MV0\|, which is not
  the net reactive energy when Q_MV0 changes sign. In the saved OFO run of Case 1, Q_MV0 is
  negative in some hours (down to -30.5 kvar), so over one day the net reduction is 71.54 % and
  the \|Q\| reduction 65.51 %. In Cases 0 and 2 Q_MV0 stays positive and both are equal.
* **Feeder currents and voltages (Tables 4-5)** agree with the saved arrays: the OFO runs meet all
  limits; PSO exceeds the commercial-feeder limit by 16.6 A (Case 1) and 26.1 A (Case 2).
* **PSO 15x50, Case 2 (122.68 kWh)** could not be recomputed. The notebook printed this value
  from arrays that were later overwritten; the saved arrays give 61.5 kWh. The setpoints
  saved by the same notebook (`optimized_params_PSO_phase_current_Case2_50Iter.json`) give
  86.75 kWh over one day.
* `optimized_params_Case*.json` (OFO) were written by different runs than the saved
  `OFO_simulation_*` arrays; their setpoints give 128.76 / 115.84 / 95.24 kWh over one day,
  within all limits.

## 3. Historical OFO compared with the article

`enhanced_ofo.py` is the `EnhancedOFO` class of the `*_New.ipynb` notebooks, which produced the
published OFO results. It differs from Eqs. 17-34 and Algorithm 2:

* one active-power and one reactive-power step shared by all converters (P_i -= 25 grad_p / 8,
  Q_i -= 15 grad_q / 8) instead of a per-input update H^T grad_y with D_alpha;
* while beta >= 0.5 the active-power direction is a random step 0.1 N(0, 1); afterwards it is
  0.1 times the mean of the eight finite-difference sensitivities dP_MV0/dP_i;
* constraint terms with fixed coefficients (-5, 5, -3, -1); the voltage-regulation term
  (1 - beta)(v - v_ref)^T W_v (v - v_ref) is absent;
* g is the clipped violation max(0, g); the dual update follows Eq. 31 (g - s);
* phase-a voltages and currents only; Q bounds +-0.7 pu (the article states +-0.4 for both methods);
* the result is the best iterate (lowest violation, then lowest P_MV0) after 15 iterations;
* the OFO is run once with the loads of 20:00 and the setpoints are held for the day; the
  article (Section 4.5) describes an hourly execution.

## 4. Article-aligned OFO

`article_aligned_ofo.py` implements u in R^16 with individual P and Q updates, the
finite-difference sensitivity matrix, D_alpha = diag(25, 15, ...), the voltage-regulation term,
the augmented Lagrangian with slack and dual updates (rho = 7.9e-5), projection on P in [-1, 1],
Q in [-0.4, 0.4] pu, and the adaptive beta. Points the article leaves open were resolved as
follows (no parameter was tuned):

1. grad_y includes the beta e_P term of the objective, which Eq. 23 omits.
2. The dual update uses g + s (Algorithm 2, line 20, and Eq. 29); with s from Eq. 30 this is
   max(0, mu + rho g). Eq. 31 prints g - s.
3. v_ref = 1 pu, W_v = identity.
4. Units: voltages in pu, currents in A (as the limits of the article), P_MV0 in MW.
5. Feeder currents: the largest of the three phase currents.
6. Sensitivities of all 16 inputs are estimated (Eq. 33). Eq. 34 perturbs the P inputs only,
   which leaves the Q gradient undefined; `--sensitivity active` runs that variant with Q fixed.
7. The gradient is used at every iteration (Algorithm 2 computes it only for beta < 0.5 and
   gives no update otherwise).
8. The result is the last iterate.

Results at 20:00 (`run_study.py --method article --policy fixed`, deterministic):

* **Case 0**: limits met at every iteration, beta decreases from 1 to 0, P_MV0 decreases
  monotonically from 590.80 to 587.74 kW. One-day saving 100.81 kWh, within all limits.
* **Cases 1 and 2**: the Base Case exceeds the residential and commercial feeder limits at 20:00.
  The iterates alternate between the bounds (step norms 2.3-4.8 pu; in Case 2 a period-2
  cycle), the limits are never met and beta stays at 1. One-day result: -65.04 and -55.79 kWh,
  feeder loading up to 163.9 % and 122.7 %.

With the published alpha, rho and units, the constraint term rho g (g in A, current
sensitivities of hundreds of A/pu) gives steps larger than the bounds, so the stated formulation
does not converge when a current limit is active. This is a result of the formulation with the
published parameters; a scaling or step size that converges was not searched for. With
`--sensitivity active` (Q fixed at 0) Case 0 gives 96.76 kWh; Cases 1 and 2 still exceed the
feeder limits (120.2 %, 108.6 %).

## 5. Regenerated study

`run_study.py`, one-day evaluation (hours 0-23) with `evaluation.py`. Savings are relative to
the Base Case (default references, droop control); the Base Case itself exceeds a feeder
limit during 5 / 5 / 4 hours (Cases 0/1/2; up to 105.6 / 112.1 / 109.7 %). "Within limits":
voltages 0.95-1.05 pu at every LV bus and phase and all nine feeder-head phase currents within
their limits during all 24 hours. Seeded methods: mean ± standard deviation [range], seeds 0-19.

| Method, policy | Case 0 (kWh) | Case 1 (kWh) | Case 2 (kWh) | Runs within limits (C0/C1/C2) |
|---|---|---|---|---|
| Historical OFO, fixed 20:00 | 103.4 ± 51.4 [0.0, 150.6] | 101.6 ± 15.7 [65.7, 116.4] | 87.5 ± 17.1 [34.7, 107.7] | 18 / 20 / 17 of 20 |
| Historical OFO, hourly | 133.1 ± 10.0 [114.3, 148.2] | 94.3 ± 13.4 [74.5, 109.3] | 94.2 ± 12.8 [77.7, 106.8] | 20 / 9 / 20 of 20 |
| Article-aligned OFO, fixed 20:00 | 100.81 | -65.04 | -55.79 | yes / no / no |
| Article-aligned OFO, hourly | 157.59 | 116.04 | 110.97 | yes / no (112.6 %) / yes |
| PSO 2x15, fixed 20:00 | 98.1 ± 20.1 [50.8, 136.2] | 44.6 ± 31.8 [-30.6, 99.5] | 38.7 ± 30.0 [-32.3, 85.6] | 20 / 2 / 4 of 20 |
| PSO 15x50, fixed 20:00 | 146.2 ± 6.4 [126.8, 152.4] | 92.4 ± 14.9 [61.0, 109.2] | 84.9 ± 6.1 [68.8, 92.7] | 20 / 10 / 16 of 20 |

Per-run values, net and absolute reactive energy, voltage extremes, feeder loadings and
converter loadings are in `results/reproduction/<method>_<policy>_summary.csv` and the JSON
files; `plot_diagnostics.py` draws `results/reproduction/diagnostics.png`.

* **Seeds.** The historical OFO and the PSO draw from NumPy's global generator, unseeded in the
  notebooks. The published runs therefore cannot be repeated draw by draw; the seeded runs give
  the spread of the algorithms. `--unseeded` runs the original behaviour.
* **PSO port check.** The fitness of `pso.py` evaluated at the six best positions saved by the
  notebooks (`pso_results_Case*.json`) matches the saved best scores to within 0.01 W.
* **Hourly policy.** For each hour the method is run with the loads of that hour, starting from
  the setpoints of the previous hour (hour 0: default references), with duals, slacks and beta
  reset. Each hour is evaluated at the steady state of the final setpoints; the transients of the
  iterations within the hour are not included. The article does not specify these details.
* **Converter loading.** The droop control adds to the active-power references, so the
  apparent power of some converters exceeds the rating in all policies, including the Base Case
  (up to 229 / 298 / 150 % in Cases 0/1/2). No method of the article constrains it; it is
  reported for information.
* **Measured vs evaluated quantities.** The controllers act on their own measurements (historical
  OFO: phase-a voltages at six buses and phase-a feeder currents; article-aligned OFO: the six
  voltages and the largest phase current; PSO: 15 buses x 3 phases and all phase currents). The
  evaluation checks every bus and phase, so a run can meet the measured limits and still exceed
  an unmonitored one (e.g. historical OFO, hourly, Case 1: up to 1.054 pu).

## 6. Robustness (Tables 3 and 7)

The repository contains no simulation output for Tables 3 and 7 or for Figs. 13 and 14.
`robustness.py` runs the same settings (Case 1, loads of 20:00, 15 iterations;
Base Case P_MV0 = 827.92 kW):

| Setting | Historical OFO (20 seeds) | Article-aligned OFO |
|---|---|---|
| default | 825.85 ± 0.97 kW, 20/20 within monitored limits | 838.05 kW, limits not met |
| random initial setpoints (Table 7) | 828.76 ± 0.82 kW, 20/20 | 833.97 ± 6.22 kW, 4/20 |
| delta = 0.005 / 0.02 / 0.05 | no change (result found before the finite-difference stage) | 839.28 / 835.61 / 832.15 kW, not met |
| rho = 1e-5 / 1e-3 / 1e-2 | 825.21 / 828.98 / 828.98 kW, 20/20 | 825.20 kW met / 832.99 / 832.99 kW not met |
| noise sigma = 0.5 / 1 / 2 % | 827.61 / 827.93 / 828.65 kW, 20/20 | 834.15 / 833.45 / 833.29 kW, 0/20 |

Published: 820.5 kW after 8 iterations (Section 4.4) and 820.8 ± 1.2 kW (Table 7). The historical
OFO finds its returned setpoints in iterations 2-6. The "adaptive beta" row of Table 3 is not
defined precisely enough to be run.

## 7. Remaining limitations

* Not reproduced from the repository: PSO 15x50 Case 2 (122.68 kWh), Tables 3 and 7, Figs. 13 and 14, and the
  hourly execution described in Section 4.5 (the published OFO results use fixed 20:00 setpoints).
* The article states 150 function evaluations for the OFO (Table 6); one historical run uses 15
  plant evaluations plus 8 per iteration with beta < 0.5 (23-87 in the fixed-policy runs), one
  article-aligned run uses 255 (15 x 17), and one PSO run 31 (2x15) or 751 (15x50).
* Underspecified in the article: v_ref, W_v, scaling of P_MV0 and currents, Q sensitivities,
  per-phase measurements, the hourly warm start, the output iterate.
* Possible extensions: a scaled or normalised article-aligned formulation that converges
  with active current limits, converter rating constraints, and evaluation of the transients of an
  online (in-hour) implementation.
