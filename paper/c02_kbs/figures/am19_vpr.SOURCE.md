# SOURCE: am19_vpr

Script: paper/c02_kbs/make_am19_figure.py (md5 189029150c76428d3df18c4d906cfd3d)

Inputs (md5):
- runs/C02-am19-analysis/h1x.json  9344eff3178b9c83abba9606de908c07
- runs/C02-fig-am17/plotted_values.csv  e58fb5534cb1ad4d93e9118009c4791f
- runs/C02-fig-h1-per-table/per_table.csv  d266355bf1467967b5403d89154d7557

Asserted: H1x class word SUPPORT, no dropped table, 13 evaluable tables, all A25 values above 0.05; A1 values equal the signed per-table file to 6 decimals; A13 values equal runs/C02-am17 per_table A13; A3 values equal the LightGBM rate of runs/C02-fig-h1-per-table/per_table.csv to 6 decimals (S41 merge of the former Figure 2).
UCI-304 has no signed TabPFN-3.5 value and no LimiX-2 unit (tier-A table dropped from H1 and H1x by the missing-arm rule): TabICLv2 only.
No intervals plotted (point values only). Plotted values: paper/c02_kbs/figures/am19_vpr_plotted_values.csv
