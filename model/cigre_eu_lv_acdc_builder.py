from pydae.urisi.urisi_builder import urisi
grid = urisi('cigre_eu_lv_acdc.hjson')
grid.uz_jacs = False
grid.construct('cigre_eu_lv_acdc')
grid.compile_mkl('cigre_eu_lv_acdc')