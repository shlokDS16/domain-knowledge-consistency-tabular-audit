# E4 predict-time multiple per TFM repair, GPU stratum (AM-14)

DEVICE cuda only. Nothing here is pooled with the AM-13 CPU run. LightGBM-family arms were not run (AM-13 CPU values stay the only citable ones). Same-device, same-table, same-session ratios.

Table order (fixed before the run): 1590, 982, 42192, 196, 46919, 1510, 46929, 1480, 46932, 1068, 46950, 44972, 1050, UCI-304. Rule: alternate a CPU-skipped table (n_train 2400, ascending id) with a CPU-timed table (ascending n_train: 982 241, 196 318, 1510 455, 1480 456, 1068 763, 44972 1087, 1050 1151); UCI-304 last (largest memory, highest driver-crash risk); fixed before the run, stopped by the clock only.
Complete tables (14 of 14; 10 at B = 128): 1050, 1068, 1480, 1510, 1590, 196, 42192, 44972, 46919, 46929, 46932, 46950, 982, UCI-304. Partial: none. Interrupted: none. Not run: none.
Citable by the coverage rule (>= 7 complete and >= 3 at B = 128; basis: all sessions pooled (environment fields agree); counts used 14 / 10; by session {"20261204T092807-PRP4-S28": [14, 10]}): yes.
Device assertion source per arm (cells): {"A2": {"model": 14}, "A8a": {"model": 14}, "A15a": {"model": 14}, "A16a": {"model": 14}}. A source other than `model` means: device confirmed by CUDA allocation above the resident baseline during the timed calls.
CPU-skipped tables now covered by the GPU run: 1590, 42192, 46919, 46929, 46932, 46950, UCI-304.
Environment fields agree across sessions: yes. Cell status counts: {"ok": 56}.

GPU: {"name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU", "driver": "595.71", "vram_total_gb": 11.94, "torch_version": "2.11.0+cu130", "cuda_version": "13.0", "cudnn": 91900, "torch_device_name": "NVIDIA GeForce RTX 5070 Ti Laptop GPU", "compute_capability": "12.0"}

| arm | B stratum | session | n cells | n used | median multiple | IQR | min - max | cells above 10x | drift cells | max peak GPU mem GB |
|---|---|---|---|---|---|---|---|---|---|---|
| A15a | B<128 | all | 4 | 4 | 39.19x | 31.59 - 45.93 | 26.44 - 48.50 | 4 | 0 | 1.00 |
| A15a | B>=128 | all | 10 | 10 | 51.36x | 50.55 - 51.89 | 49.36 - 55.15 | 10 | 0 | 5.42 |
| A16a | B<128 | all | 4 | 4 | 1.04x | 1.00 - 1.05 | 0.90 - 1.09 | 0 | 0 | 1.77 |
| A16a | B>=128 | all | 10 | 10 | 0.74x | 0.71 - 0.80 | 0.68 - 1.05 | 0 | 0 | 4.78 |
| A2 | B<128 | all | 4 | 4 | 16.75x | 13.44 - 19.31 | 11.04 - 19.42 | 4 | 0 | 1.00 |
| A2 | B>=128 | all | 10 | 10 | 21.09x | 20.95 - 21.24 | 20.70 - 21.85 | 10 | 0 | 5.42 |
| A8a | B<128 | all | 4 | 4 | 16.54x | 13.92 - 18.70 | 11.34 - 19.92 | 4 | 0 | 1.00 |
| A8a | B>=128 | all | 10 | 10 | 21.10x | 20.81 - 21.31 | 20.13 - 21.94 | 10 | 0 | 5.42 |

| table | order | session | task | n_train | B | plain A1 pre s | plain A1 post s | peak GPU GB | complete | contended | arms ok | failed cells | above CPU limit (1200) | plain < 50 ms (ratio indicative only) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1590 | 0 | 20261204T092807-PRP4-S28 | clf | 2400 | 128 | 0.34 | 0.34 | 2.07 | True | False | A15a,A16a,A2,A8a |  | True | False |
| 982 | 1 | 20261204T092807-PRP4-S28 | clf | 241 | 61 | 0.14 | 0.16 | 1.69 | True | False | A15a,A16a,A2,A8a |  | False | False |
| 42192 | 2 | 20261204T092807-PRP4-S28 | clf | 2400 | 128 | 0.33 | 0.32 | 2.06 | True | False | A15a,A16a,A2,A8a |  | True | False |
| 196 | 3 | 20261204T092807-PRP4-S28 | reg | 318 | 80 | 0.17 | 0.15 | 1.69 | True | False | A15a,A16a,A2,A8a |  | False | False |
| 46919 | 4 | 20261204T092807-PRP4-S28 | clf | 2400 | 128 | 0.36 | 0.36 | 2.26 | True | False | A15a,A16a,A2,A8a |  | True | False |
| 1510 | 5 | 20261204T092807-PRP4-S28 | clf | 455 | 114 | 0.14 | 0.16 | 1.81 | True | False | A15a,A16a,A2,A8a |  | False | False |
| 46929 | 6 | 20261204T092807-PRP4-S28 | clf | 2400 | 128 | 0.30 | 0.28 | 2.00 | True | False | A15a,A16a,A2,A8a |  | True | False |
| 1480 | 7 | 20261204T092807-PRP4-S28 | clf | 456 | 114 | 0.16 | 0.17 | 1.72 | True | False | A15a,A16a,A2,A8a |  | False | False |
| 46932 | 8 | 20261204T092807-PRP4-S28 | clf | 2400 | 128 | 0.38 | 0.36 | 2.26 | True | False | A15a,A16a,A2,A8a |  | True | False |
| 1068 | 9 | 20261204T092807-PRP4-S28 | clf | 763 | 128 | 0.15 | 0.18 | 1.84 | True | False | A15a,A16a,A2,A8a |  | False | False |
| 46950 | 10 | 20261204T092807-PRP4-S28 | clf | 2400 | 128 | 0.50 | 0.53 | 3.05 | True | False | A15a,A16a,A2,A8a |  | True | False |
| 44972 | 11 | 20261204T092807-PRP4-S28 | reg | 1087 | 128 | 0.18 | 0.17 | 1.83 | True | False | A15a,A16a,A2,A8a |  | False | False |
| 1050 | 12 | 20261204T092807-PRP4-S28 | clf | 1151 | 128 | 0.22 | 0.22 | 2.09 | True | False | A15a,A16a,A2,A8a |  | False | False |
| UCI-304 | 13 | 20261204T092807-PRP4-S28 | reg | 2400 | 128 | 1.09 | 1.09 | 6.24 | True | False | A15a,A16a,A2,A8a |  | True | False |

Anchors (table 196; plain A1 median s, A2 median s): 20261204T092807-PRP4-S28: start 0.12221745000351802/1.9028539999999339, end 0.14179369999692426/2.1620003999996698 
