# AM-15 binding analysis plan (statistician, 2026-12-08; written before any inner or re-run fit exists)

Governs AM15_RULE_PROPOSAL.md "Revision after D3". Status: EXPLORATORY, post-freeze, outer outcomes already seen. Claim words: "cross-validated selection check", "validation-based choice". Never "held-out test of the trigger", never "beats always-T".

## 1. Units and missingness
- Tables (11, H2b): 982, 1050, 1068, 1480, 1510, 1590, 42192, 44972, 46919, 46929, 46932 (runs/S31-am15-rulesim2/out.json). Frozen drops stay dropped: 196 and 46950 (all seeds), UCI-304 (seeds 0-1). Report the 11 as a conditional population (T succeeded there).
- Unit = table x seed (0,1,2) x outer fold (5). T = A2 (A1 fitted on inner-fit, grid PAVA from inner-fit rows only). G = the tree with the lower inner-val loss among A4/A6/A17 (A17 removed where the config lists it unsupported).
- A table-seed failing the reproduction check (section 2) for any of A1, A2, A4, A6, A17 is excluded and listed (arm, deviation); never patched. A table with fewer than 3 passing seeds leaves the primary (H2b rule F8); m is then below 11 and is stated. A crashed unit resumes from checkpoint with the same seed; two failures make it missing, listed. More than 30 % excluded table-seeds: the primary is labelled "partial".

## 2. Reproduction check (before any inner loss is read)
delta = |log(L_rerun / L_frozen)|; L_rerun re-pooled from the logged per-fold outer-test rows by the frozen pooling (engine.py:391-392; per-fold row counts and loss sums are logged), L_frozen the fold -1 row.
- Trees A4/A6/A17, CPU: delta <= 1e-6. The frozen models are deterministic on CPU (C02_POST_FREEZE_RECORD.md, AM-05b (b)); only re-summation round-off is allowed.
- TFM A1/A2, cuda: delta <= 1e-3. Evidence: cuda TabPFN outputs move about 1e-4 with batch size and position (same record, AM-05b, AM-07). Frozen jitter floors (runs/C02-main/floors/*.json, relative p99, a curve-level quantity that bounds a row-averaged loss loosely): 0 on 15 of 29 tables, 5e-7 to 3.4e-4 on 12, 2.1e-3 on 982 and 4.9e-3 on 44962. 1e-3 is about 10x the batch noise, equals the frozen tol_10x field, and is 10 % of log(1.01) = 0.00995, so an accepted unit cannot move the primary by more than a tenth of its bar. 982 is held to the same bound; failures are excluded, not widened.
- Reported beside: the largest accepted delta per class, and the primary recomputed admitting all units at delta <= 1e-2 (descriptive).

## 3. Rule R and oracle
- R per outer fold: split that fold's outer-training rows 80/20 (seed from table, seed, fold; stratified for classification), fit, score on inner-val with the frozen price metric, choose T if its inner-val loss <= the best tree's (ties to T), else the best tree. R is scored on that fold's own outer-test loss. Disjointness assertions (D3 item 5) must pass or the unit is invalid.
- G in every fold is the inner-selected tree, so always-G and R share the tree.
- Oracle: per table, fixed once, the action (T or the inner-selected-tree series) with the lower mean over seeds of the pooled outer loss. Not per fold: a per-fold minimum is picked on test outcomes, which is optimistic for the oracle (pessimistic for R) and unreachable by any deployable rule. The per-table minimum of two noisy means is still biased low, so regret is overstated: conservative. Descriptive sensitivity: oracle = frozen min(A4, A6, A17) versus A2.

## 4. Aggregation (fold -> seed -> table)
Fold -> seed: pool fold losses of the chosen action with the frozen pooling to L_R,s (likewise L_T,s, L_G,s, L_orc,s). Seed -> table: mean over seeds of log(L_R,s / L_orc,s), as H2b averages logs. Table -> study: exact Hodges-Lehmann (stats_exact.hl_interval); m = tables, since seeds are not independent replicates.

## 5. Sole primary
Regret_t = mean_s log(L_R,s / L_orc,s). Exact one-sided 95 % upper bound of the HL location over tables = upper end of hl_interval(level=0.90).
Reading: bound < log(1.01) gives "the validation-based choice costs less than the 1 % harm threshold (frozen E3, C02_HELDOUT_PLAN.md l.142) on these tables"; otherwise "a cost below 1 % is not shown". The estimate and bound are the headline; no p-value.
Reported beside, no reading beyond the primary: the bound against log(1.005) and log(1.02); the same quantity for always-T and always-G against the same oracle and 1 % bound (both are expected to fail; say so); selection accuracy (fold choice equals the better action on that fold's outer loss), table-level bootstrap; the per-table regret list; the descriptive stratum N < 1500 rows (small inner-val, about 91 rows at table 1510): regret and accuracy only, no interval claim, no test, no interaction test.

## 6. Secondaries
R vs T: HL of mean_s log(L_R,s / L_T,s). R vs G: same with L_G,s. Exact two-sided 95 % intervals; Holm over these two (k = 2; minimum attainable p at m = 11 is 2^-10). Stated now: they add no new H2b finding. H2b stays INCONCLUSIVE (HL -0.0163 [-0.0439, 0.0194]); R vs G restates that T is better on 8 of 11 tables; R vs T is not expected to exclude 0.

## 7. Zero, ties, deviations
Zero regrets are ordinary values in the HL interval. Non-positive loss: unit invalid, listed. Ties in inner-val go to T; oracle ties (means equal to 1e-12) go to T. One pass; nothing changes after inner losses are seen; deviations are logged in the output.

## 8. Never citable
Planning-simulation numbers as results; a p-value as headline; "held-out", "beats always-T", "validates the trigger", "optimal rule"; R vs G or R vs T as evidence on H2b; units failing the reproduction check; the withdrawn per-seed-sum design; a stratum as inference; a pass reported without the always-T, always-G, 0.5 % and 2 % lines.

## 9. Planning-only context
runs/S31-am15-rulesim2 (copy of rulesim; per-fold decisions, realised fixed oracle, per-seed aggregation, one-sided 95 % bound; seed 20261208; 10,000 studies per scale). Inputs: seen H2b table differences; validation noise sigma_v = seed SD x 2.5 x scale; Gaussian; true difference constant across folds. Not an estimate of deployed performance.

| sigma_v scale | P(primary bound < log 1.01) | P(< log 1.005) | P(< log 1.02) | P(always-T < log 1.01) | P(always-G < log 1.01) | selection accuracy |
|---|---:|---:|---:|---:|---:|---:|
| 0.5x | 1.000 | 0.996 | 1.000 | 0.000 | 0.000 | 0.876 |
| 1x | 0.959 | 0.117 | 1.000 | 0.000 | 0.000 | 0.784 |
| 2x | 0.028 | 0.000 | 0.983 | 0.000 | 0.000 | 0.668 |

The earlier run (two-sided 95 % upper end) gave 0.89 at 1x; the one-sided bound is less conservative (the same design with the two-sided end gives 0.892). Small tables sit nearer the 2x row, so the outcome is conditional. Median simulated HL regret: 0.0007, 0.0042, 0.0096.

## Part A: decision flips

Status: EXPLORATORY, post-freeze, on stored curves whose VPR is already seen. No Holm slot, no verdict word; it cannot change H1 or H1c (frozen, runs/C02-am11-overlay/analysis.json). No DFR or PFR has been computed.

### A.1 Inputs and what is reused exactly
- Curves: runs/C02-am11-overlay/results/<table>__s<seed>__tfm_grid.curves.npz (A1) and __gbdt_lgb.curves.npz (A3), read by analyze_main.load_curves, so AM-11 corrections apply.
- Tables and seeds: those of frozen H1/H1c, 13 of the 14 tier-A tables (m = 13; UCI-304 dropped, seeds 0 and 1 missing), seeds 0, 1, 2, every seed required (F8).
- Probe rows, grid, kNN clipping, signs: the stored curves themselves (200 probe rows x 22 points, 21 kNN quantiles plus the row's own value, SIGNS from the sign file). Pairs: dedup_rows then adjacent distinct grid points. A row with fewer than MIN_ADMISSIBLE_PAIRS = 5 admissible pairs is excluded. Flat rows (range < 100 x the A1 floor, floors/<table>.json, for A1 and A3 alike) are excluded. Tolerance tol = 1e-3 of the row's output range (max minus min over the row's grid), sensitivities 1e-6 and 1e-2 as in H1. Row and pair sets are exactly those of the VPR denominator.
- Self-check before use: for every unit and feature, the VPR recomputed from the curves (endpoints.curve_vpr) must equal the stored vpr row to 1e-12. A failing unit is listed and excluded.

### A.2 Definition (fixes the ambiguities)
Threshold t is fixed per outer fold (A.3). The decision at a grid point is positive iff f >= t; a point exactly on t is positive. For a pair (prev, next) in ascending x with sign s in {+1, -1}: it is a wrong-way flip iff (a) it is a tolerance violation, s x (f_next - f_prev) < -tol x range, and (b) the decision changes in the wrong direction: s = +1: f_prev >= t and f_next < t; s = -1: f_prev < t and f_next >= t. Condition (a) is mandatory, so a flip is a subset of the VPR violations and a sub-tolerance wobble across t is not counted.
- PFR (pair flip rate) = flip pairs / admissible pairs, the pair-level twin of VPR.
- DFR (decision flip rate) = rows with at least one flip / included rows.
Aggregation exactly as VPR: pool counts over folds, mean over the 3 seeds per feature, median over documented features, then table-level values; every table is one unit.

### A.3 Thresholds (from the fold's outer-TRAINING rows; labels only, no fit)
Folds, probe rows and training rows are rebuilt as in am11_density_pass (executors.make_folds, engine.probe_rows(seed*100+fold)); the rebuilt probe rows must contain the stored grids' own values or the table-seed is excluded. Classification (binary, output predict_proba of the positive class): primary t = training prevalence of the positive class in that fold; beside: t = 0.5. Regression (output on the raw target scale; verify the stored curves are not standardised): primary t = training median of the target in that fold; beside: training mean. A non-binary classification table, if any, is excluded and listed.

### A.4 Estimands (descriptive; no test)
- A-1: exact HL median over the 13 tables of DFR(A1) with hl_interval 95 %, and the same for PFR(A1). Reading: "X % of probe rows would receive a decision that moves the wrong way along a documented direction at the stated threshold."
- A-2: paired d = DFR(A1) - DFR(A3) per table, exact HL with 95 % interval; same for PFR. Reading words as H1c's: "differs" only if the interval excludes 0; "no material difference" if the whole interval lies within +-0.03; otherwise "not resolved". It repeats H1c at the decision level and adds no verdict.
- A-3: conversion = PFR / VPR per arm and table (the share of violating pairs that cross t; pair-level on both sides because DFR is row-level and VPR pair-level). Tables with VPR = 0 are listed and left out. Report the HL median with exact interval and per-table values, descriptive.
- Beside every headline: threshold (ii); tolerance 1e-6 and 1e-2; sensitivity grids: (i) marginal-quantile grid from e1_marg_tfm / e1_marg_lgb curves (arms A1_marg, A3_marg), stored for all 13 tables and 3 seeds, so available; (ii) density rule through am11_density_pass masks (code exists, no fit), available; both applied with the same flip definition. Per-table values go to the supplement.

### A.5 Never citable
Any DFR or PFR as a harm estimate in money, error or ranking terms (it is a count of changed decisions at an assumed threshold); a flip as evidence on H1, H1c or H2; an upgrade of H1 or H1c wording; "wrong-way flips cause misclassification"; any number from a unit failing a self-check; a threshold other than those fixed here.

### A.6 Blockers
None: curves for A1, A3 and both sensitivity grids exist for all 13 tables. The self-check also confirms, before any flip is counted, that regression curves are on the raw target scale (TFM and LightGBM use raw targets).

## Addendum 1 (controller PRP4-S31, 2026-12-08, before any AM-15 quantity exists): answers to the builder's questions
1. Inner native-tree tuning follows the frozen code and plan s10.3 (K3-C3, C02_HELDOUT_PLAN.md l.279): inner 5-fold CV
   (`models.search_cv`, INNER_CV_FOLDS = 5, constants.py l.48), K as frozen, called through the frozen executor path on the
   inner-fit rows only. The proposal's "80/20 hold-out inside inner-fit" wording is superseded. Required assertions: inner-fit,
   inner-val and outer-test rows are pairwise disjoint; every CV fold of the inner search lies inside inner-fit.
2. Table-level bootstrap (beside-quantity, descriptive only, no reading): 10,000 resamples of the m tables with replacement,
   RNG numpy default_rng(20261208), statistic = HL median of per-table regret, report the percentile 2.5 % and 97.5 % values.
3. Tests run with `.venv/Scripts/python.exe -I -m pytest` (the venv with pytest 9.1.1, used for the frozen full suite);
   real fits use the frozen run venv recorded in runs/C02-main/run_meta_*.json.
