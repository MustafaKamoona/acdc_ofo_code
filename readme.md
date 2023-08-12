
## CIGRE modified Network


![CIGRE_EU_LV](cigre_eu_lv_acdc_paper.svg)

## Cases

* **Case 0**: Base case close to the one defined in CIGRE report, only AC loads.
* **Case 1**: AC chargers are added only in the AC network. AC network is very overloaded and DC network support is required.
* **Case 2**: Same loading level as in Case 1, but 40% of loads and chargers are transferred to DC network.
* **Case 3**: Same loading level as in Case 1, but 70% of loads and chargers are transferred to DC network.

![loads](./figs/loads_powers.png)

Cases loads are defined as a dictionary that is modified for a given time of the day as follows:

```
params = {}  # empty dictionary or dictionary with other parameters

excel_file = './cigre_lv.xlsx'  # path to the provided excel file with the loads definitions
load = tools.loads() 
load.case = 'Case 1'  # select the case ('Case 0', 'Case 1' or 'Case 2')
load.read(excel_file)

time_HH = 20 # this means 20:00 hs
load.set_loads(time_HH,params)   # params dictionary is updated with the new loads
```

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
