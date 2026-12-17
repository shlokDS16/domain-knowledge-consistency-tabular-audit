# E4 predict-time multiple per repair (AM-13)

multiple = median time of the deployed predictor on the probe batch / median time of the plain base predictor on the same batch; one constrained feature (k = 1);
seed 0, outer fold 0; setup costs excluded. Numbers are citable only from the applied, hash-controlled run after statistician sign-off.
CPU measurement; the study ran TFM arms on cuda. No threshold; descriptive only. One seed, one fold, one timed feature per table.

Hardware: Intel(R) Core(TM) Ultra 9 275HX; 24 logical CPUs; env {"LOKY_MAX_CPU_COUNT": "4", "C02_THREADS": null, "OMP_NUM_THREADS": "8", "MKL_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8", "CUDA_VISIBLE_DEVICES": "-1", "C02_USS_CAP_GB": "3.5"}; torch threads 8; versions {"numpy": "2.4.2", "torch": "2.11.0+cu130", "tabpfn": "10.0.0", "lightgbm": "4.7.0", "xgboost": "3.4.1", "scikit-learn": "1.8.0"}

Headline batch B = 128 (one TFM chunk). Cells with B < 128 (tables whose test fold has fewer rows) are a separate stratum; the multiple is lower by construction there; strata are never pooled in one median here.
Drift flag: plain pre-series median vs post-series median differ by more than 1.5x (reporting flag, not a test). LightGBM-family (denominator A3) cells with drift are listed and not used in the median; TFM-family drift is stated, cell kept.

| arm | denominator | B stratum | B min-max | n_train min-max | n cells | n used | median multiple | IQR | min - max | median plain s | median repaired s | median added ms (min - max) | base-row ratio (median) | drift cells | note |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| A15a | A1 | B<128 | 61-114 | 241-456 | 4 | 4 | 31.16x | 26.28 - 35.51 | 22.11 - 38.13 | 1.244 | 39.56 | 38312.84 (18913.50 - 79606.32) | 51.00 | 0 |  |
| A15a | A1 | B>=128 | 128-128 | 763-1151 | 3 | 3 | 51.76x | 51.43 - 52.01 | 51.09 - 52.26 | 3.287 | 171.8 | 168484.12 (143047.80 - 229512.40) | 51.00 | 0 |  |
| A15b | A3 | B<128 | 61-114 | 241-456 | 4 | 4 | 24.88x | 16.56 - 44.20 | 15.68 - 78.08 | 0.0004431 | 0.01513 | 14.68 (4.01 - 20.56) | 51.00 | 0 | sub-millisecond denominator, ratio indicative only |
| A15b | A3 | B>=128 | 128-128 | 763-2400 | 10 | 7 | 29.52x | 28.08 - 36.92 | 22.64 - 46.93 | 0.0004805 | 0.01639 | 13.24 (5.97 - 30.80) | 51.00 | 3 (1590, 42192, 46932) | sub-millisecond denominator, ratio indicative only |
| A16a | A1 | B<128 | 61-114 | 241-456 | 4 | 4 | 0.69x | 0.66 - 0.70 | 0.59 - 0.73 | 1.244 | 0.8033 | -440.29 (-688.46 - -274.35) | 1.00 | 0 |  |
| A16a | A1 | B>=128 | 128-128 | 763-1151 | 3 | 3 | 0.73x | 0.72 - 0.86 | 0.71 - 0.99 | 3.287 | 3.247 | -821.60 (-1208.63 - -40.04) | 1.00 | 0 |  |
| A16b | A3 | B<128 | 61-114 | 241-456 | 4 | 4 | 0.81x | 0.67 - 1.24 | 0.49 - 2.30 | 0.0004431 | 0.0003867 | -0.10 (-0.32 - 0.34) | 1.00 | 0 | sub-millisecond denominator, ratio indicative only |
| A16b | A3 | B>=128 | 128-128 | 763-2400 | 10 | 7 | 0.88x | 0.77 - 1.02 | 0.58 - 2.31 | 0.0004805 | 0.0004222 | -0.05 (-0.28 - 0.37) | 1.00 | 3 (1590, 42192, 46932) | sub-millisecond denominator, ratio indicative only |
| A2 | A1 | B<128 | 61-114 | 241-456 | 4 | 4 | 17.29x | 15.81 - 17.85 | 12.69 - 18.23 | 1.244 | 21.97 | 20724.35 (10468.51 - 35871.00) | 21.00 | 0 |  |
| A2 | A1 | B>=128 | 128-128 | 763-1151 | 3 | 3 | 21.16x | 20.75 - 21.35 | 20.34 - 21.53 | 3.287 | 66.85 | 63565.50 (57578.58 - 92841.23) | 21.00 | 0 |  |
| A22 | A3 | B<128 | 61-114 | 241-456 | 4 | 4 | 1.82x | 0.94 - 2.73 | 0.92 - 2.86 | 0.0004431 | 0.0006481 | 0.21 (-0.05 - 0.47) | 1.00 | 0 | sub-millisecond denominator, ratio indicative only |
| A22 | A3 | B>=128 | 128-128 | 763-2400 | 9 | 6 | 1.38x | 1.16 - 2.23 | 0.89 - 3.23 | 0.0004713 | 0.0006904 | 0.21 (-0.06 - 0.64) | 1.00 | 3 (1590, 42192, 46932) | sub-millisecond denominator, ratio indicative only |
| A4 | A3 | B<128 | 61-114 | 241-456 | 4 | 4 | 1.27x | 0.97 - 1.73 | 0.60 - 2.63 | 0.0004431 | 0.0005303 | 0.09 (-0.25 - 0.43) | 1.00 | 0 | sub-millisecond denominator, ratio indicative only |
| A4 | A3 | B>=128 | 128-128 | 763-2400 | 10 | 7 | 1.11x | 0.72 - 1.67 | 0.65 - 2.12 | 0.0004805 | 0.000554 | 0.05 (-0.23 - 0.31) | 1.00 | 3 (1590, 42192, 46932) | sub-millisecond denominator, ratio indicative only |
| A5 | A3 | B<128 | 61-114 | 241-456 | 4 | 4 | 12.30x | 10.30 - 14.53 | 6.31 - 19.25 | 0.0004431 | 0.004401 | 3.96 (3.14 - 6.85) | 21.00 | 0 | sub-millisecond denominator, ratio indicative only |
| A5 | A3 | B>=128 | 128-128 | 763-2400 | 10 | 7 | 20.06x | 17.71 - 34.42 | 14.66 - 221.29 | 0.0004805 | 0.01035 | 8.98 (5.06 - 107.86) | 21.00 | 3 (1590, 42192, 46932) | sub-millisecond denominator, ratio indicative only |
| A8a | A1 | B<128 | 61-114 | 241-456 | 4 | 4 | 14.75x | 13.70 - 15.52 | 11.33 - 17.04 | 1.244 | 19.31 | 18062.48 (9252.28 - 30048.30) | 21.00 | 0 |  |
| A8a | A1 | B>=128 | 128-128 | 763-1151 | 3 | 3 | 21.59x | 19.53 - 21.97 | 17.48 - 22.34 | 3.287 | 63.81 | 60950.48 (54155.92 - 93094.62) | 21.00 | 0 |  |
| A8b | A3 | B<128 | 61-114 | 241-456 | 4 | 4 | 29.00x | 20.31 - 34.32 | 9.78 - 34.73 | 0.0004431 | 0.008875 | 8.62 (5.48 - 14.70) | 21.00 | 0 | sub-millisecond denominator, ratio indicative only |
| A8b | A3 | B>=128 | 128-128 | 763-2400 | 10 | 7 | 27.72x | 23.04 - 39.96 | 21.06 - 249.86 | 0.0004805 | 0.01307 | 13.45 (6.00 - 121.85) | 21.00 | 3 (1590, 42192, 46932) | sub-millisecond denominator, ratio indicative only |

Cells above 10x: 61 of 111; above 100x: 2 (descriptive count, no test).

Timed feature: first documented constrained feature per table (k = 1) unless the run used --features all. A16a and A16b are timed in addition to the repairs named in D0038 (A2, A8a, A15a).
TFM-family coverage: timed on 7 table(s): 1050, 1068, 1480, 1510, 196, 44972, 982.
TFM-family not timed (pre-declared memory rule, not a failure; no value extrapolated): 1590: n_train 2400 > --tfm-max-train 1200: CPU TabPFN memory (pre-declared scope, not a failure); 42192: n_train 2400 > --tfm-max-train 1200: CPU TabPFN memory (pre-declared scope, not a failure); 46919: n_train 2400 > --tfm-max-train 1200: CPU TabPFN memory (pre-declared scope, not a failure); 46929: n_train 2400 > --tfm-max-train 1200: CPU TabPFN memory (pre-declared scope, not a failure); 46932: n_train 2400 > --tfm-max-train 1200: CPU TabPFN memory (pre-declared scope, not a failure); 46950: n_train 2400 > --tfm-max-train 1200: CPU TabPFN memory (pre-declared scope, not a failure); UCI-304: n_train 2400 > --tfm-max-train 1200: CPU TabPFN memory (pre-declared scope, not a failure)

| table | task | n_train | B (requested) | timed feature(s) | TFM family timed |
|---|---|---|---|---|---|
| 1050 | clf | 1151 | 128 (128) | CYCLOMATIC_COMPLEXITY | yes |
| 1068 | clf | 763 | 128 (128) | v(g) | yes |
| 1480 | clf | 456 | 114 (128) | V3 | yes |
| 1510 | clf | 455 | 114 (128) | V1 | yes |
| 1590 | clf | 2400 | 128 (128) | capital-gain | no (n_train 2400 > --tfm-max-train 1200: CPU TabPFN memory (pre-declared scope, not a failure)) |
| 196 | reg | 318 | 80 (128) | weight | yes |
| 42192 | clf | 2400 | 128 (128) | priors_count | no (n_train 2400 > --tfm-max-train 1200: CPU TabPFN memory (pre-declared scope, not a failure)) |
| 44972 | reg | 1087 | 128 (128) | alcohol | yes |
| 46919 | clf | 2400 | 128 (128) | PAY_0 | no (n_train 2400 > --tfm-max-train 1200: CPU TabPFN memory (pre-declared scope, not a failure)) |
| 46929 | clf | 2400 | 128 (128) | NumberOfTime30-59DaysPastDueNotWorse | no (n_train 2400 > --tfm-max-train 1200: CPU TabPFN memory (pre-declared scope, not a failure)) |
| 46932 | clf | 2400 | 128 (128) | ExternalRiskEstimate | no (n_train 2400 > --tfm-max-train 1200: CPU TabPFN memory (pre-declared scope, not a failure)) |
| 46950 | clf | 2400 | 128 (128) | net_profit_to_total_assets | no (n_train 2400 > --tfm-max-train 1200: CPU TabPFN memory (pre-declared scope, not a failure)) |
| 982 | clf | 241 | 61 (128) | trestbps | yes |
| UCI-304 | reg | 2400 | 128 (128) | A51 | no (n_train 2400 > --tfm-max-train 1200: CPU TabPFN memory (pre-declared scope, not a failure)) |

Cells without a timing: UCI-304: {"A22": "TabPFN teacher labels file not found in --labels-dirs"}
