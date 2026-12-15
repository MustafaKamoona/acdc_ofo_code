# Model-free online feedback optimization for multi-converter hybrid AC/DC LV networks

Code, network model and simulation results of

> M. A. Kamoona, J. M. Mauricio, A. L. Saleh, L. Számel, "Model-free online feedback
> optimization for multi-converter hybrid AC/DC low-voltage distribution networks",
> *Results in Engineering*, vol. 32, 113217, 2026. https://doi.org/10.1016/j.rineng.2026.113217

The article coordinates the active- and reactive-power setpoints of eight voltage-source
converters (VSCs) of a hybrid AC/DC version of the CIGRE European LV benchmark with an online
feedback optimization (OFO), and compares it with particle swarm optimization (PSO) over three
24-hour load cases.

| Part | Content |
|---|---|
| repository root | original notebooks, model sources and saved results of the article (unchanged) |
| [`reproduction/`](reproduction/) | added in December 2026: the same network on the current PyDAE release, ports of the original OFO and PSO, a new implementation of the OFO formulation stated in the article, and a corrected 24-hour evaluation |

What is and is not reproduced is described in [REPRODUCIBILITY.md](REPRODUCIBILITY.md).

## Network and load cases

![CIGRE_EU_LV](cigre_eu_lv_acdc_paper.svg)

The converter at the head of the industrial network (I01) is the DC grid former. The other
eight converters (R01, R10, R14, I02, C01, C09, C11, C16) operate in AC PQ mode with a
DC-voltage droop and are the controlled inputs.

* **Case 0**: base case close to the one defined in the CIGRE report, only AC loads.
* **Case 1**: AC chargers are added only in the AC network. The AC network is heavily loaded and DC network support is required.
* **Case 2**: same loading level as in Case 1, but 40% of loads and chargers are transferred to the DC network.
* **Case 3**: same loading level as in Case 1, but 70% of loads and chargers are transferred to the DC network (not used in the article).

![loads](./figs/loads_powers.png)

```python
import cigre_eu_lv_acdc_tools as tools

params = {}
load = tools.loads()
load.case = 'Case 1'            # 'Case 0', 'Case 1', 'Case 2' or 'Case 3'
load.read('./cigre_lv.xlsx')
load.set_loads(20, params)      # params now holds the loads of 20:00
```

Network model (`cigre_eu_lv_acdc.hjson`, builder), load workbook (`cigre_lv.xlsx`) and load
tools (`cigre_eu_lv_acdc_tools.py`): Juan Manuel Mauricio.

## Original study (repository root)

| Files | Content |
|---|---|
| `cigre_eu_lv_acdc_base_CONST_OFO_Droops_Case_{0,1,2}_New.ipynb` | OFO runs of the article (`OFO_simulation_*`, `optimized_params_Case*.json`) |
| `cigre_eu_lv_acdc_base_New_PSO_Main_Code_case{0,1,2}_New.ipynb` | PSO, 2 particles x 15 iterations (`PSO_simulation_*_Case*`) |
| `cigre_eu_lv_acdc_base_New_PSO_Main_Code_case{0,1,2}_New_50_Iter.ipynb` | PSO, 15 particles x 50 iterations (`*_50Iter`) |
| `PSO_OFO_Simulation_Results_ BOX_Violation_Analysis.ipynb` | comparison figures from the saved arrays |
| `cigre_eu_lv_acdc.hjson`, `cigre_eu_lv_acdc_builder.{ipynb,py}`, `*.c`, `*.h` | network definition, builder and generated model sources |
| other notebooks | earlier versions and tests |

The notebooks were run with a 2024-2025 development version of PyDAE (`pydae.urisi`,
`pydae.plot_tools`, `pydae.grid_tools`) that is not in the released packages, and with a
machine-specific compiled solver that is not included. They are kept unchanged as the record
of the published results; use `reproduction/` to run the study.

## Reproduction package

Python 3.10 (tested on Windows 10 with Python 3.10.9):

```bash
python -m venv venv
venv\Scripts\activate                 # Linux/macOS: source venv/bin/activate
pip install -r requirements.txt       # pydae 1.10.0, pydae-uds 1.3.0, CasADi 3.8.2
cd reproduction
python validate_model.py              # new model vs the original compiled model
python published_energy_check.py      # published energy figures from the saved arrays
python run_study.py --method historical --policy fixed     # original OFO, seeds 0-19
python run_study.py --method historical --policy hourly
python run_study.py --method article --policy fixed        # article-aligned OFO
python run_study.py --method article --policy hourly
python run_study.py --method pso --particles 2 --iterations 15
python run_study.py --method pso --particles 15 --iterations 50
python robustness.py --method historical                   # Tables 3 and 7 settings
python robustness.py --method article
python plot_diagnostics.py            # optional, needs matplotlib
```

`--cases`, `--seeds N` and `--unseeded` select the cases and the random seeds;
`python run_study.py -h` lists all options. Results are written to `reproduction/results/`.
`requirements-lock.txt` lists the complete tested environment.

| File in `reproduction/` | Purpose |
|---|---|
| `cigre_acdc_uds.py` | network model built at run time from `../cigre_eu_lv_acdc.hjson` with pydae-uds (CasADi backend); `ini`, `run`, `get_value` as the original model |
| `enhanced_ofo.py` | **historical OFO**: the `EnhancedOFO` class of the notebooks, without numerical changes; it produced the published OFO results |
| `article_aligned_ofo.py` | **article-aligned OFO**: new implementation (December 2026) of Eqs. 17-34 and Algorithm 2; not used for the published results |
| `pso.py` | PSO class of the notebooks (`TraditionalPSOHour`), without algorithmic changes |
| `evaluation.py` | 24-hour evaluation: energies over hours 0-23, net and absolute reactive energy, limits at all buses, phases and feeder heads |
| `run_study.py` | runs a method with the fixed (20:00) or hourly policy, Cases 0-2 |
| `robustness.py` | finite-difference step, penalty, measurement noise and random initial setpoints (Case 1, 20:00) |
| `validate_model.py`, `published_energy_check.py` | model equivalence and recomputation of the published figures |
| `common.py`, `reference/`, `results/` | shared settings, outputs of the original model, results of the scripts |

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

MIT License, see [LICENSE](LICENSE).
