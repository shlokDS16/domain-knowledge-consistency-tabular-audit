# C02-fig-repair-tradeoff

Loss price (E2, exploratory) against prediction-time multiple (E4, descriptive) of the post-hoc repairs of TabPFN-3.5, stratum B >= 128, CPU and GPU panels, never pooled.
Script: analysis/revamp/figures/fig_repair_tradeoff.py. Output: paper/c02_kbs/figures/repair_tradeoff.pdf and .png (300 dpi), 190 mm x 92 mm.

Inputs (md5 in MANIFEST.json): runs/C02-am11-overlay/secondary.json (H2 ranking table), runs/C02-am13-e4/e4_multiples.csv (CPU), runs/C02-am14-e4-gpu/e4_multiples_gpu.csv (GPU).
- y of an arm = stored Hodges-Lehmann median of the price Pi = L_repair / L_base - 1 with its stored exact 95% interval, over the m tables that entered the price (m = 11 for A2, A8a and A16a; 13 for A15a; 14 for A4). No statistic recomputed.
- x of an arm = median of the stored per-table multiples of the timed tables (computed here from existing values; values_per_arm.csv). CPU: 3 tables for the TFM arms (the CPU run skipped the n_train 2400 tables), 7 for A4 (3 LightGBM-family drift cells dropped, AM-13 convention); GPU: 10 tables.
- Faint markers: tables with both a stored price and a stored multiple. values_per_table.csv lists every timed table; has_price = 0 means the table was dropped from that arm's price by the missing-arm rule.
- A16a has one timing for two price variants (a01, a05); both are drawn at the same multiple.
- Display offset: A2 and A8a, and A16a a01 and a05, are shifted by -8% and +8% on the log x axis so that equal multiples stay visible. Data in the csv files are unshifted.
- A4 (native monotone LightGBM) has a multiple only against plain LightGBM (A3) and a price against unconstrained LightGBM; CPU panel only, no GPU run. A6 and A17 have no timing in runs/ and are omitted. LightGBM repairs (A5, A8b, A15b, A16b), the TabICLv2 repair (A13r) and the distillation student (A22) are outside the brief.
- Price axis is symmetric log (linear within +-1%). Per-table price values of A2, A8a, A15a, A16a on the GPU timed tables: 8 to 9 of 10 tables have a stored price.
- A4 removed 2026-12-08 per STAT_SIGNOFF_AM13 l.134 (sub-millisecond denominator, reference differs from the TabPFN arms); X0030 note unchanged, see X0031.
