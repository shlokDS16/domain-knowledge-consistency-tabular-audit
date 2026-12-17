# SOURCE: am17_vpr

Script: runs/C02-fig-am17/make_fig.py (md5 2d3fd5e6a943885f3f8cefb7a39bb5b8)

Inputs (md5):
- runs/C02-am17/am17_figure.csv  aefc71945c5012467ad783e81fced889
- runs/C02-am17/am17.json  01107e10d089b7233b529ab778422b86
- runs/C02-fig-h1-per-table/per_table.csv  d266355bf1467967b5403d89154d7557

Checks asserted in script: TabICLv2 values equal am17.json per_table.A13; TabPFN-3.5 values equal per_table.csv (model == TabPFN-3.5) to 6 decimals; am17.json not_evaluable is empty (42192 included); tick labels shortened for polish_companies_bankruptcy and GiveMeSomeCredit; dagger marks AM-17 rerun tables 196, 982, 46929, 46950.
UCI-304 has no signed TabPFN-3.5 value (empty in am17_figure.csv): TabICLv2 only.
Plotted values: runs/C02-fig-am17/plotted_values.csv
No intervals plotted (point values only).
