# Model-free online feedback optimization for multi-converter hybrid AC/DC LV networks

Research code, network model, simulation data and results for the article

> M. A. Kamoona, J. M. Mauricio, A. L. Saleh, L. Számel, "Model-free online feedback
> optimization for multi-converter hybrid AC/DC low-voltage distribution networks",
> *Results in Engineering*, vol. 32, 113217, 2026. https://doi.org/10.1016/j.rineng.2026.113217

## Overview

The study coordinates the active- and reactive-power setpoints of eight voltage-source
converters (VSCs) in a hybrid AC/DC low-voltage distribution network with a measurement-driven
online feedback optimization (OFO). The objective is to reduce the active power imported from the
MV grid while keeping bus voltages and feeder currents within their limits. The OFO is compared
with particle swarm optimization (PSO) over three 24-hour load scenarios.

The repository provides

* the **original research materials**: network model, Jupyter notebooks and the saved numerical
  results and figures from which the published results were obtained;
* a **Python implementation for the current PyDAE release**: the network model, the OFO and PSO
  algorithms of the notebooks, an additional OFO implementation that follows the formulation of
  the article, and scripts for a 24-hour evaluation of the methods.

Implementation details, numerical evaluation procedures, and reproducibility notes are provided in
the accompanying [technical documentation](docs/REPRODUCIBILITY.md).

## Hybrid AC/DC network

![Hybrid AC/DC CIGRE European LV network](figures/cigre_eu_lv_acdc_paper.svg)

The network extends the residential, industrial and commercial feeders of the CIGRE European LV
benchmark with a DC network. The converter at the head of the industrial network (I01) is the DC
grid former. The eight converters R01, R10, R14, I02, C01, C09, C11 and C16 operate in AC PQ mode
with DC-voltage droop control and are the controlled inputs.

Network model (`model/cigre_eu_lv_acdc.hjson` and builder), load workbook (`data/cigre_lv.xlsx`)
and load tools (`model/cigre_eu_lv_acdc_tools.py`): Juan Manuel Mauricio.

## Simulation scenarios

* **Case 0**: base case close to the one defined in the CIGRE report, only AC loads.
* **Case 1**: AC chargers are added only in the AC network. The AC network is heavily loaded and DC network support is required.
* **Case 2**: same loading level as in Case 1, but 40% of loads and chargers are transferred to the DC network.
* **Case 3**: same loading level as in Case 1, but 70% of loads and chargers are transferred to the DC network (additional case).

![Load profiles](figures/model/loads_powers.png)

The loads of a given hour are written into a parameter dictionary:

```python
import sys
sys.path.insert(0, 'model')
import cigre_eu_lv_acdc_tools as tools

params = {}
load = tools.loads()
load.case = 'Case 1'            # 'Case 0', 'Case 1', 'Case 2' or 'Case 3'
load.read('data/cigre_lv.xlsx')
load.set_loads(20, params)      # params now holds the loads of 20:00
```

## Optimization methods

| Method | Original notebooks | Python module |
|---|---|---|
| OFO used for the published results | `notebooks/ofo/` | `reproduction/enhanced_ofo.py` |
| OFO following the formulation of the article (Eqs. 17-34, Algorithm 2) | – | `reproduction/article_aligned_ofo.py` |
| PSO benchmark, 2 particles x 15 iterations and 15 particles x 50 iterations | `notebooks/pso/` | `reproduction/pso.py` |

The OFO adjusts the 16 converter setpoints iteratively from measurements of six bus voltages,
the three feeder-head currents and the power at the MV/LV interface, using finite-difference
sensitivities and an augmented Lagrangian for the operating limits. The PSO minimizes the same
power with penalties for voltage and current violations. Both methods can be executed with the
setpoints computed at 20:00 and held for the day, or hourly.

## Software environment

The original notebooks were developed with a PyDAE development version (0.53) and a compiled
model solver. The Python implementation in `reproduction/` runs on the released packages:

* Python 3.10
* pydae 1.10.0, pydae-uds 1.3.0, CasADi 3.8.2
* NumPy, SciPy, pandas, openpyxl, hjson (versions in `requirements.txt`;
  complete tested environment in `requirements-lock.txt`)

The model built with pydae-uds reproduces the outputs of the original compiled model.

## Installation and usage

```bash
git clone https://github.com/MustafaKamoona/acdc_ofo_code.git
cd acdc_ofo_code
python -m venv venv
venv\Scripts\activate                 # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
cd reproduction
```

| Command (run in `reproduction/`) | Purpose |
|---|---|
| `python validate_model.py` | compare the model with the outputs of the original compiled model |
| `python published_energy_check.py` | energy and reactive-energy figures from the saved results |
| `python run_study.py --method historical --policy fixed` | OFO of the notebooks, Cases 0-2 |
| `python run_study.py --method historical --policy hourly` | OFO of the notebooks, hourly execution |
| `python run_study.py --method article --policy fixed` | article-aligned OFO (also `--policy hourly`) |
| `python run_study.py --method pso --particles 2 --iterations 15` | PSO (also `--particles 15 --iterations 50`) |
| `python robustness.py --method historical` | sensitivity to step size, penalty, noise and initial setpoints (also `--method article`) |
| `python plot_diagnostics.py` | summary figure (requires matplotlib) |

Options: `--cases 0,1,2`, `--seeds N` (random seeds 0..N-1, default 20) and `--unseeded`;
`python run_study.py -h` lists all options. Each run reports the energy imported over a 24-hour
day, the net and absolute reactive energy, and the voltage and current limits at all buses,
phases and feeder heads. Outputs are written to `results/reproduction/`.

The original notebooks require the PyDAE development version and the compiled solver produced by
`model/cigre_eu_lv_acdc_builder.py`; they read and write the files of `model/`, `data/`,
`results/` and `figures/` through relative paths.

## Repository structure

```text
acdc_ofo_code/
├── model/                  network definition, model builder, load tools, generated model sources
├── data/                   load workbook (cigre_lv.xlsx) and load-profile notebooks (loads/)
├── notebooks/
│   ├── ofo/                OFO simulations, Cases 0-2
│   ├── pso/                PSO simulations, Cases 0-2 (2x15 and 15x50)
│   ├── analysis/           comparison of the saved OFO and PSO results
│   └── development/        earlier versions and tests
├── results/
│   ├── ofo/                OFO time series and setpoints, Cases 0-2
│   ├── pso/                PSO time series, setpoints and optimization logs, Cases 0-2
│   ├── base_case/          Base Case reactive power and time vectors
│   ├── development/        results of earlier versions
│   └── reproduction/       results of the Python implementation
├── figures/                network diagram, network and load plots (model/), result figures (results/)
├── reproduction/           Python implementation for the current PyDAE release
├── docs/                   technical documentation
├── requirements.txt
├── requirements-lock.txt
├── LICENSE
└── README.md
```

## Available results

* `results/ofo/`, `results/pso/`, `results/base_case/`: time series of the active and reactive power
  at the MV/LV interface, bus voltages and feeder currents, and the optimized converter setpoints
  of the OFO and PSO simulations of the article (Cases 0-2).
* `figures/results/`: figures of the article and of the simulation notebooks.
* `results/reproduction/`: results of the Python implementation for all methods and execution
  policies (24-hour energy, reactive energy, voltage and current compliance, per-run setpoints),
  model validation, robustness tests and a summary figure.

## Citation

```bibtex
@article{kamoona2026ofo,
  title   = {Model-free online feedback optimization for multi-converter hybrid {AC/DC}
             low-voltage distribution networks},
  author  = {Kamoona, Mustafa A. and Mauricio, Juan Manuel and Saleh, Ameer L. and Sz{\'a}mel, L{\'a}szl{\'o}},
  journal = {Results in Engineering},
  volume  = {32},
  pages   = {113217},
  year    = {2026},
  doi     = {10.1016/j.rineng.2026.113217}
}
```

PyDAE: https://github.com/pydae/pydae

## License

This project is licensed under the MIT License; see [LICENSE](LICENSE).
