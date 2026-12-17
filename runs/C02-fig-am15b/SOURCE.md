# SOURCE: am15b_regret

Script: runs/C02-fig-am15b/make_fig.py (md5 69c4b7cf94ec622b84505344f86de94b)

Inputs (md5):
- runs/C02-am15-rule/analysis.json  132d34209fce319ebb56089b90a35225
- runs/C02-fig-h1-per-table/per_table.csv  d266355bf1467967b5403d89154d7557

Plotted: analysis.json per_table[*].regret, always_T, always_G (9 plan tables; 982 and 46929 excluded by the plan reproduction rule); pooled rows: beside.regret / always_T / always_G (HL estimate, two-sided 0.902 interval [lo, hi]).
log(1.01) taken from thresholds.1_percent (asserted equal to math.log(1.01)). Dagger marks tables whose fixed oracle is the tree (1590, 46919).
Table names from per_table.csv. Plotted values: runs/C02-fig-am15b/plotted_values.csv
