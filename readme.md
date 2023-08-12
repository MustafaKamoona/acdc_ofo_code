
## CIGRE modified Network


![CIGRE_EU_LV](cigre_eu_lv_acdc_paper.svg)

## Cases

* **Case 0**: Base case close to the one defined in CIGRE report, only AC loads.
* **Case 1**: AC chargers are added only in the AC network. AC network is very overloaded and DC network support is required.
* **Case 2**: Same loading level as in Case 1, but 40% of loads and chargers are transferred to DC network.
* **Case 3**: Same loading level as in Case 1, but 70% of loads and chargers are transferred to DC network.

![loads](./figs/loads_powers.png)


## AC/DC Converters

Converter in the head of industrial network is DC grid former. The rest of converters are in AC PQ mode.

## Model in pydae

Main files are:

* `cigre_eu_lv_acdc.hjson` : Network definition
* `cigre_eu_lv_acdc_builder.ipynb` : Notebook for building the model. In case of numerical issues replace `grid.compile_mkl('cigre_eu_lv_acdc')` by `grid.compile('cigre_eu_lv_acdc')`
* `cigre_eu_lv_acdc_builder.py` : Alternative to previous file to build without requiring jupyter.
* `cigre_lv.xlsx`: Excel file defining the network loading for each cases.
* `cigre_eu_lv_acdc_tools.py`: Module with tools that help working with the model.
* `cigre_eu_lv_2ac2dc_base.ipynb`: example using the model.


A first working approach is to run `cigre_eu_lv_acdc_builder.ipynb` and then `cigre_eu_lv_acdc_base.ipynb`