# AM-11 PROPOSAL (PRP4-S21 lab-engineer, 2026-11-24): training-fold median imputation in the neighbour distance, A10 and A19; rerun of the affected units; E1 sensitivities (i) and (ii)

Status: PROPOSAL ONLY. Nothing under analysis/revamp/main was edited (`python tools/freeze_c02.py --verify`: 37 files, 0 mismatch, run at the end of this work). Authority: OI-036, decision D0025 (owner option C, research/revamp/decisions/OWNER_CARD_KNN_NAN_S21.md). Evidence: research/revamp/audits/VERIFY_KNN_NAN_S21.md. Code may change only after the Codex review and a gate-auditor pass.
Staged code and tests: research/revamp/design/am11_staging/ (patched COPIES; diffs in AM11.diff, AM11_executors.diff, AM11_analyze_main.diff).
Evidence tags: every timing below is a measured `wall_s` (or `exec_s`) field of runs/C02-main/results/<table>__s<seed>__<item>.json, summed by my own script; sums are in the tables. Estimates for new item types are labelled PROXY and are not measured.

---------------------------------------------------------------------------------------------------------------------------------------------------
## 1 (a) Code change (staged: am11_staging/engine.py, models.py; unified diff in am11_staging/AM11.diff, 84 lines)

engine.py: two helpers and a 4-line guard at the top of `knn_neighbors`:

```diff
+def train_medians(Xtr):      # nanmedian per column of the TRAINING rows; an all-NaN column -> 0.0
+def fill_nan(X, med):         # np.where(isnan(X), med, X) if X has a NaN, else X itself (same object)
 def knn_neighbors(Xtr, Xq, col, catmask, k=N_NEIGHBOURS, chunk=25):
+    if np.isnan(Xtr).any() or np.isnan(Xq).any():
+        med = train_medians(Xtr)
+        Xtr, Xq = fill_nan(Xtr, med), fill_nan(Xq, med)
     mu, sd = Xtr.mean(0), Xtr.std(0)
```
`knn_grid` and `knn_nodes` call `knn_neighbors`, so grid (A1, A3, every E1 curve) and node repairs (A2, A5, A8a, A8b, A13r, A15/A16 reference sets via the shared node path) get the corrected neighbours with no further edit.

models.py: `fit_linear_signed` (A10) and `fit_knn` (A19, also used inside `holdout_search`): `med = train_medians(Xtr); Xtr = fill_nan(Xtr, med)` before the standardisation, and the returned predictor applies `fill_nan(np.asarray(X, float), med)` before `(X - mu) / sd`. Medians come from the rows the model is fitted on (outer training fold; inner subset inside the K-config search), never from probe or test rows (test `test_medians_are_fit_on_the_training_rows_only`).

Treatment of what is NOT imputed:
- The constrained column `col` is excluded from the distance (engine.py keep[col] = False, unchanged), so imputation never touches the distance through it. `knn_grid` and `knn_nodes` still read `Xtr[nb, col]` RAW: a NaN among a row's 50 neighbour values of the constrained feature still makes that row's quantile vector NaN (test `test_constrained_column_values_stay_raw_in_the_grid`). This is the 196 horsepower situation (VERIFY s3: 53 of 80 rows NaN). It is unchanged by this patch (see (c)).
- Categorical codes: never NaN (data_loader: `.cat.codes`, missing category = -1), excluded from the numeric distance, and keep their 0/1 mismatch term. Only numeric columns are filled (test `test_categorical_codes_are_not_imputed_and_keep_their_mismatch_term`).
- X passed to TFMs, LightGBM, XGBoost, CatBoost, EBM is never filled: `fill_nan` works on local copies inside `knn_neighbors`, `fit_linear_signed`, `fit_knn` and writes nothing back (test `test_models_do_not_modify_the_callers_matrix`). Plan line 185 keeps native NaN handling for those.
- Clean tables: when neither Xtr nor Xq has a NaN the function takes the original path with the same objects, so neighbour sets, grids and nodes are byte-identical (tests `test_nan_free_matrix_is_byte_identical` (with and without a categorical column; knn_neighbors, knn_grid, knn_nodes compared with `.tobytes()`) and `test_nan_free_models_are_byte_identical` (A10 regression and classification, A19)). The ten tier-A tables without a NaN column are therefore not rerun (VERIFY s2: clean controls).
- executors.py (staged, 3 small edits, AM11_executors.diff): `_gbdt_pair` passes the existing `sink` to the native-arm suite, `ex_baselines` and `ex_fact_students` get a `curve_sink` and save `<unit>.curves.npz`, so the grid curves of A4, A6, A17 (via `_gbdt_pair`), A10 and every factorial cell incl. A22 are on disk (see (d), item N). No change to any computed quantity.

Other code that calls `knn_neighbors` and is therefore changed on NaN tables: `models.gen_aug` (models.py:640-649), the in-support augmentation that labels A21-A24 (fact_labels_tfm, fact_students) and the E10/E1b/E5/E6/a2_nest/jitter paths. Only the units listed in (d) are proposed for rerun; the others stay frozen and exploratory.

Tests (staged, am11_staging/tests/): see (g) and the summary at the end.
- Old function on a toy NaN matrix: every probe row gets the first 50 training rows (`test_old_function_gives_the_degenerate_set`); new function: more than one distinct set, equal to an independent brute-force reference (median fill, standardise, constrained column excluded) (`test_new_function_gives_distinct_sets_equal_to_the_reference`).
- A10 finite on a toy NaN table (regression and classification), the frozen A10 not finite or raising, and the sign constraint holds; A19 finite, frozen A19 raises ValueError.

---------------------------------------------------------------------------------------------------------------------------------------------------
## 2 (b) Sensitivities (i) and (ii) of plan s3 line 135

Plan text (C02_HELDOUT_PLAN.md line 135, quoted from the file): "Sensitivity (reported next to every headline number): (i) the P01 marginal-quantile grid (unclipped), (ii) a density rule (keep a probe point only if its distance to its 10th nearest training row is at most the 95th percentile of the leave-one-out value over training rows), (iii) 20 and 100 neighbours, ... The H1 verdict must hold under the primary and under (i) and (ii), otherwise it is stated as grid-dependent." Line 237 repeats "a density rule and the unclipped marginal grid are reported as sensitivities". Plan line 186 lists "density rule, unclipped grid" among sensitivities that "change no word beyond that" and "No sensitivity may be added after the freeze": (i) and (ii) are already in the plan, so running them adds nothing to the closed set; the owner ruled this in OI-036. Plan text says nothing about A3 specifically: "next to every headline number" and "each learner before repair (A1, A3)" (line 135 first sentence) covers H1 (A1) and H1c (A1 minus A3); the H1 verdict sentence names H1 only. I propose A1 as required and A3 as the same-cost companion so H1c can be read on the same grids; the owner may drop A3 (CPU, small).

Existing code: no code for (ii) exists anywhere (grep for density/unclipped in analysis/revamp/main: only the "no arm in the results" notes at analyze_secondary.py:327 and 490). A marginal grid exists only as the E10 counterfactual path for native arms (executors.py:396-399, 574; `np.quantile(Xtr[:, c], linspace(0.05, 0.95, 21))` tiled over rows, no own value), A1 not included (VERIFY s4).

Smallest way (reuses `run_repair_suite`, `curve_vpr`, `dedup_rows`, `_suite`, `_save_curves`, the A1 and A3 builders):

(i) marginal grid, A1 and A3 (new model passes, needs the GPU for A1):
- staged new file am11_sens.py: `marginal_grid(Xtr, Xq, col, ...)` = the E10 definition (nanquantile so a NaN column does not poison it; identical to np.quantile when there is no NaN).
- one extra optional argument `grid_fn=None` of `run_repair_suite` and one changed line (engine.py:437): `xg_cache[c] = (grid_fn or knn_grid)(Xtr, Xp, c, cat, ngrid=ngrid, lo=grid_lo, hi=grid_hi)`. NOT staged (frozen-file edit, goes in the amendment after review); default None leaves every existing call byte-identical.
- two items in roster.py (NOT staged): `e1_marg_tfm` (arms A1_marg, device gpu, scope "A3" = tier A, 3 seeds, added to TFM_ITEMS) and `e1_marg_lgb` (arm A3_marg, cpu, scope "A3"), and two 6-line executors:
```python
def ex_e1_marg_tfm(unit, ctx):
    sink = {}; fit = tfm_fit("tabpfn", ctx.task, 2, ctx.seed, {})
    rows = _suite(ctx, fit, "A1_marg", {}, grid_fn=marginal_grid, dominance=False, stop_rule=False, curve_sink=sink)
    return dict(rows=rows, curves_file=_save_curves(ctx, unit, sink))
def ex_e1_marg_lgb(unit, ctx):   # same with M.gbdt_fit_fns("lgb", ctx.task, None, ctx.K)[0] and "A3_marg"
```
  The arm labels A1_marg / A3_marg keep the rows apart from A1 / A3 (the analyzers select by arm); the fit is the same as A1 (n_estimators 2) and A3.
- Prerequisite: `runs/C02-am11/floors/<table>.json` must exist for the flat-row rule (`read_floor`): copy the frozen floors of the ten unaffected tables; the seven affected tables get theirs from the rerun `jitter` units.

(ii) density rule, A1 and A3: NO new model fit. A1 and A3 grid curves are already saved (`tfm_grid.curves.npz`, `gbdt_lgb.curves.npz`, per fold, probe rows x 22 points) for the ten clean tables (frozen run) and, after the rerun, for the seven affected tables (runs/C02-am11). A CPU script (not staged, ~40 lines, mirrors analyze_main.vpr_from_curves) rebuilds each fold's training rows and probe rows (`make_folds`, `probe_rows(seed*100+f, len(te), 200)`), computes the mask with the staged `am11_sens.density_mask` (distance = the knn_neighbors distance on all columns incl. the constrained one with the grid value set, medians-filled; threshold = 95th percentile over training rows of the leave-one-out distance to the 10th nearest other training row), and calls `curve_vpr` on the kept points (`curve_vpr_density`: dropped points get NaN x and are removed by `dedup_rows`; the two neighbours of a dropped point become adjacent [NV: the plan does not say how pairs form across a dropped point]). Output rows `A1_dens`, `A3_dens` with the same table-level aggregation as `table_vpr`. Tests staged (tests/test_am11_sens_overlay.py): marginal grid is the quantile grid and row independent; far probe points are dropped and near ones kept; a violation sitting on a dropped point disappears.

Cost, PROXY (not measured; no E1-only A1 unit exists in the frozen run): (i) A1 on 14 tier-A tables x 3 seeds = 42 GPU units, upper bound = the summed `tfm_grid` wall of the same tables at seed 1 for seeds 0 and 1 and at seed 2 for seed 2 = 2.37 + 2.37 + 3.17 = 7.91 h (tfm_grid also runs A2, A8a, A15a, A16a; an A1-only unit does less). (i) A3: 42 CPU units, upper bound = summed `gbdt_lgb` wall 0.35 + 0.32 + 0.28 = 0.95 h. (ii): CPU, no model fit; unmeasured, expected minutes. Seed-0-only variant would be 14 + 14 units, bound 2.37 h GPU and 0.35 h CPU, but the H1 table value averages three seeds (table_vpr, F8), so the three-seed version is the faithful one.
Source of the sums: runs/C02-main/results/<table>__s<seed>__{tfm_grid,gbdt_lgb}.json, field `wall_s`, 14 tier-A tables.

---------------------------------------------------------------------------------------------------------------------------------------------------
## 3 (c) Repaired-arm NaN read-off for a NaN constrained feature: in or out of option C? (stated neutrally)

Facts. SECONDARY_AND_NAN_S20.md Task 1 item 1: a NaN in a constrained feature of a test row makes `np.interp(nan, ...)` in `repairs.node_readoff` return NaN, so `loss` of A2, A5, A8a, A8b, A13r, A16 is NaN for the whole arm and seed; `loss_inside` is finite and `outside_share` counts those rows as outside. Constrained features with NaN: 196 horsepower (6 of 398 rows), 46950 four constrained ratios (2 rows), tier B 46920 ArrivalDelayinMinutes (10 rows), 38 TSH (238) and FTI (267). The plan has no rule for it (S20 report). Plan line 185 covers missing values of "EBM, pyGAM, kNN, linear, RealMLP, monotone nets and lattice" (model fits) and says "native handling" for the TFMs and GBDTs; it does not mention the read-off of a repaired predictor at a NaN own value or the grid values of a NaN neighbour.
Option C as ruled (OI-036 / OWNER_CARD): "amend the code to the plan's median imputation (line 185) for the neighbour distance and A10/A19; rerun only the affected units on tier A 196, 46929, 46950, 982 and tier B 38, 46920, 46940". The text names the neighbour distance, A10 and A19; it does not name the read-off.
Effect of the staged patch on it: none. The rerun units of 196, 46950, 38, 46920 re-compute `node_readoff` at the same NaN own values, so the NaN `loss` of the repaired arms on those tables will reappear unchanged, and 196 horsepower rows with a NaN neighbour value keep a NaN grid row. Any change (e.g. read-off at the median-imputed own value, or `nanquantile` of the neighbour values) would be an additional amendment; I make no recommendation.

---------------------------------------------------------------------------------------------------------------------------------------------------
## 4 (d) Run units to rerun, selection, output location

Output directory: `runs/C02-am11/` (new; `--out`), never `runs/C02-main/`. run_main writes `<out>/results/<table>__s<seed>__<item>.json`, `.curves.npz`, `floors/`, `run_meta_*.json`, `device_lock.json`, `STATUS.json`, all under `--out`; the frozen results are neither read for resume nor written. Verified by dry-run (`--dry-run`, which opens no table) that `--tables` and `--items` select the units below.

Tables: tier A 196, 46929, 46950, 982 (seeds 0, 1, 2); tier B 38, 46920, 46940 (seed 0 only, TIER_B_SEEDS). Common flags: `--after-freeze --one-item` (or `--drive`), environment `CUDA_VISIBLE_DEVICES` blank for CPU launches (run_main does this itself when `--device cpu`).

CORE (owner's list; A1, A3, node repairs, A10, A19):
| block | items | arms | units | device | summed measured wall | source |
|---|---|---|---|---|---|---|
| C1 | jitter | A1 (floor) | 7 (seed 0 of the 7 tables) | GPU | 0.16 h | results/<t>__s0__jitter.json |
| C2 | tfm_grid | A1, A2, A8a, A15a, A16a (tier B: A1, A2, A8a) | 15 (12 tier A + 3 tier B) | GPU | 7.30 h | results/<t>__s<seed>__tfm_grid.json |
| C3 | gbdt_lgb | A3, A4, A5, A8b, A15b, A16b | 15 | CPU | 0.35 h | results/..__gbdt_lgb.json |
| C4 | baselines | A10, A19, A20 | 15 | CPU | 0.01 h | results/..__baselines.json |
Core total: 52 units, GPU 22 units 7.46 h, CPU 30 units 0.36 h. Dry-run counts: 22 GPU, 30 CPU.
Commands (project root):
```
python analysis/revamp/main/run_main.py --out runs/C02-am11 --after-freeze --device cuda --tfm-device cuda --drive --tables 196,46929,46950,982,38,46920,46940 --items jitter,tfm_grid
python analysis/revamp/main/run_main.py --out runs/C02-am11 --after-freeze --device cpu  --drive --tables 196,46929,46950,982,38,46920,46940 --items gbdt_lgb,baselines
```
Run C1 (jitter) before C2 and C3: `read_floor` reads `runs/C02-am11/floors/<table>.json`; without it the flat-row rule is not applied and the numbers are not comparable (`flat_floor_used` is stored in each unit). Alternative (owner's choice): copy the frozen floors for the seven tables and skip C1 (saves 7 units, 0.16 h; the floor was measured on the corrupted grid).
Not rerun although they call knn_neighbors: gbdt_xgb, gbdt_cat, ebm, mono_nets, deep, a13, e1b_joint, e5_*, e6_ne, a2_nest, a15_refseed, e9_ablation, e10_cp, gbdt_k64, e1_grid41. Their loss pass does not use the grid (only the node repairs A2/A5/A8/A13r do), so H2b comparators A4, A6, A17 are unchanged in loss; their in-support E1 VPR rows ARE computed on the degenerate grid on the seven tables (and A4's loss comes with C3 anyway).

ADDED (controller addition: native monotone arms, plan zero test, curves saved), 196 and 46950, seeds 0-2. The plan names A4, A6, A17, A10, A22 for the exact-zero unit tests (line 140; line 172 for A22). VERIFY_S20_CONCERNS_S21.md concern 3: A22 non-zero on 196 and 46950 (8 rows), A4 non-zero on 196 seed 2 horsepower; no curves were saved.
| block | items | arms | units | device | summed measured wall | source |
|---|---|---|---|---|---|---|
| N1 | gbdt_lgb | A4 (already in C3; curves now saved, `curve_sink` edit) | 0 extra (6 of the 15 C3 units) | CPU | 0 extra | |
| N2 | baselines | A10 (in C4; curves now saved) | 0 extra | CPU | 0 extra | |
| N3 | gbdt_xgb | A6u, A6 | 6 | CPU | 0.23 h (196 134 s, 46950 678 s) | results/..__gbdt_xgb.json |
| N4 | gbdt_cat | A17u, A17 | 6 | CPU | 3.62 h (196 1434 s, 46950 11587 s) | results/..__gbdt_cat.json |
| N5 | fact_labels_tfm | A21, A22 labels (TabPFN teacher, kNN augmentation) | 6 | GPU | 0.39 h (196 156 s, 46950 1254 s) | results/..__fact_labels_tfm.json |
| N6 | fact_students | R0, R1, A21, A22, A23, A24 (needs N5 in the same --out) | 6 | CPU | 0.91 h (196 411 s, 46950 2866 s) | results/..__fact_students.json |
Added cost, stated separately: 24 units (6 GPU, 18 CPU); GPU 0.39 h; CPU 4.76 h (dry-run: 6 GPU, 18 CPU). N1 and N2 cost nothing extra but need the staged executors.py edit.
```
python analysis/revamp/main/run_main.py --out runs/C02-am11 --after-freeze --device cuda --tfm-device cuda --drive --tables 196,46950 --items fact_labels_tfm
python analysis/revamp/main/run_main.py --out runs/C02-am11 --after-freeze --device cpu  --drive --tables 196,46950 --items gbdt_xgb,gbdt_cat,fact_students
```
Note: the A21-A24 labels use `gen_aug`, which uses `knn_neighbors`; on these tables the frozen augmentation drew from the first 50 rows (read from code, not measured). The N-block therefore also changes A21-A24 on 196 and 46950. A22 on the other five NaN tables is not covered (owner's selection: 196 and 46950 only).

SENSITIVITY block S (b above): S1 e1_marg_tfm 42 units GPU, S2 e1_marg_lgb 42 units CPU, S3 density analysis CPU. PROXY: GPU <= 7.91 h, CPU <= 0.95 h.

TOTALS
| | units | GPU | CPU |
|---|---|---|---|
| Core C1-C4 | 52 | 7.46 h (measured sums) | 0.36 h (measured sums) |
| Added N | 24 | 0.39 h (measured sums) | 4.76 h (measured sums) |
| Sensitivity S1-S2 | 84 | <= 7.91 h (PROXY) | <= 0.95 h (PROXY) |
| All | 160 | <= 15.76 h | <= 6.07 h |
Estimates assume a rerun costs what the frozen unit cost; the corrected neighbours change which rows are excluded, not the number of forward passes, so large departures are unlikely but unmeasured. GPU rules (OI-034, CONTRACT rule 6): one GPU job at a time; `nvidia-smi` and the 4.5 GB free-RAM launch check before each; the GPU is held until the owner-stated time (OWNER_CARD: FR-SB until Wed 2026-11-25 23:00 IST).

---------------------------------------------------------------------------------------------------------------------------------------------------
## 5 (e) Estimate sources
Scripts used (inline, not saved): sum of `wall_s` (fallback `exec_s`) over results/<table>__s<seed>__<item>.json for the tables above. Per-table values: tfm_grid seed 0 196 2040 s, 982 766 s, 46929 6511 s, 46950 9446 s; 38 741 s, 46920 743 s, 46940 135 s (seed 0 includes repaired-arm E1 and the stop rule; seeds 1, 2 are much shorter, e.g. 46950 1590 s, 1586 s). Sums by item over the seven tables are in (d).

---------------------------------------------------------------------------------------------------------------------------------------------------
## 6 (f) Proposed record paragraph (style of C02_POST_FREEZE_RECORD.md AM-09) and freeze command

```
## AM-11 (PRP4-S21 controller, 2026-11-24 ~HH:MM IST): training-fold median imputation in the neighbour distance, A10 and A19; corrected-unit rerun and the plan's E1 sensitivities (i) and (ii)
Trigger. Independent audit research/revamp/audits/VERIFY_KNN_NAN_S21.md (VERDICT: CONFIRMED): engine.knn_neighbors standardises with Xtr.mean(0)/std(0) with no NaN
handling, so on a table with a NaN in any other numeric column every probe row received the first 50 training rows in file order as neighbours (196 weight and displacement,
46929, 46950, 982; tier B 38, 46920 Departure, 46940), and A10 and A19 had no imputation although plan line 185 lists linear and kNN among the median-imputed models.
The results of the main run were seen before this amendment; they are kept unchanged. Owner ruling OI-036 / D0025 (option C, 2026-11-24 ~17:50 IST); Codex review: <debate id>;
gate-auditor: <audit file>.
Change.
- engine.py: train_medians, fill_nan; knn_neighbors fills NaN with the training-fold column medians before standardising (distance only; the constrained column stays out of the
  distance, categorical codes unchanged; X given to TFMs and GBDTs is never filled). A matrix without NaN takes the old path unchanged (byte-identical neighbour sets).
- models.py: fit_linear_signed (A10) and fit_knn (A19) fit and predict with training-fold median imputation.
- executors.py: grid curves of the native arms (A4, A6, A17), A10 and the factorial cells are saved (no computed quantity changes).
- roster.py, engine.py (grid_fn argument), executors.py: the items e1_marg_tfm and e1_marg_lgb (plan s3 line 135 (i), unclipped marginal grid, A1 and A3); new file am11_sens.py
  and a post-hoc density-rule script (plan s3 line 135 (ii)).
- analyze_main.py: table_vpr averages only the requested seeds (before: every seed present). Changes only the seed-0-labelled print items (analysis.json: e6.primary_seed0_median,
  random_state_sd).
Rerun: <units of AM11_PROPOSAL.md (d)> into runs/C02-am11 (not runs/C02-main). Reporting: corrected results are reported beside the frozen ones as a post-result deviation; the
frozen analysis.json, ANALYSIS.md, secondary.json, SECONDARY.md and runs/C02-main/results are not edited; the verdict wording of H1, H1c and H2b is decided by the owner and the
gate rule, not by this record.
Not changed: any threshold, tolerance, family, direction, table list, sign file, seed, probe size, the primary grid definition (21 quantiles of 50 neighbours plus own value), the
repair definitions, the NaN read-off of the repaired arms (open, owner), the imputation of EBM, pyGAM, RealMLP, the monotone nets (plan line 185 lists them; only the lattice
worker imputes today; not in OI-036).
Files: analysis/revamp/main/engine.py, models.py, executors.py, roster.py, analyze_main.py (changed); am11_sens.py and tests/test_am11_*.py (added under hash control).
Tests: <fill after the review: suite count; 181 passed at AM-09>. Validator: gate-auditor, audits/GATE_AM11_S21.md.
```
Freeze command (after the code is applied; run from the project root; `-I` is the repository convention, drop it if numpy is not found in isolated mode in this environment):
```
python -I tools/freeze_c02.py --amend AM11 --add --who PRP4-S21 \
  --files analysis/revamp/main/engine.py analysis/revamp/main/models.py analysis/revamp/main/executors.py analysis/revamp/main/roster.py analysis/revamp/main/analyze_main.py \
          analysis/revamp/main/am11_sens.py analysis/revamp/main/tests/test_am11_knn_nan.py analysis/revamp/main/tests/test_am11_sens_overlay.py analysis/revamp/main/tests/test_am11_analyze_fix.py \
  --reason "AM-11 (OI-036, D0025): training-fold median imputation for the neighbour distance, A10, A19; marginal-grid sensitivity items; table_vpr seed filter"
python -I tools/freeze_c02.py --verify
```
(`--add` brings the new files under hash control; `--help` read: `--amend LABEL`, `--files`, `--reason`, `--add`, `--who`, `--verify`. The tests in the staged folder import the frozen files by a path relative to the staging folder; when they move to analysis/revamp/main/tests, set `AM11_FROZEN_DIR` or rewrite the two path lines.) roster.py and the grid_fn edit are described above, not staged; they need the same review.

---------------------------------------------------------------------------------------------------------------------------------------------------
## 7 (g) Reading corrected results beside the frozen ones, and the table_vpr seed fix

Overlay (staged: am11_staging/am11_overlay.py, tested): `python am11_overlay.py --frozen runs/C02-main --am11 runs/C02-am11 --out runs/C02-am11-overlay` builds a new directory whose results/ is the frozen results with every unit present in runs/C02-am11 replaced (all its files, so old `.curves.npz` are not mixed with new rows), floors merged, and a MANIFEST.json of replaced units. `analyze_main.py --run runs/C02-am11-overlay` and `analyze_secondary.py --run runs/C02-am11-overlay` read only `--run/results` and write `analysis.json, ANALYSIS.md, secondary.json, SECONDARY.md` into `--run` (analyze_main.py:473-474, analyze_secondary.py:615-617), i.e. into the overlay, never into runs/C02-main. The side-by-side table (frozen value, corrected value per table, H1/H1c/H2b estimates, p, m, words) is then a diff of the two analysis.json files. The additional native-arm and sensitivity rows (arms A1_marg, A3_marg, A1_dens, A3_dens, curves of A4/A6/A17/A10/A22) need a small read-only reporting script; H2b's "residual-violation" qualifier reads A2's E1b rate from tfm_grid, which is rerun.

table_vpr seed fix (staged analyze_main.py, AM11_analyze_main.diff, one line): after the feature filter, `sub = sub[sub.seed.isin(list(seeds))]`. Before it, `seeds` only gated existence and `per_feat` averaged every seed present, so `H1_seed0` (analyze_main.py:422, printed as e6.primary_seed0_median) was a 3-seed median and `H1_rs` (line 427, random_state_sd) mixed the A1 3-seed mean with seed-0 A1_rs1/A1_rs2.
Proof (tests/test_am11_analyze_fix.py, reads runs/C02-main read-only, writes to a tmp dir; helper dump_analysis.py computes the content of analysis.json and secondary.json in memory with the frozen and the staged analyze_main): (1) the frozen code path reproduces runs/C02-main/analysis.json byte for byte; (2) frozen against staged analysis.json: ANALYSIS.md differs in the two print lines only; the full JSON differs at exactly two paths, `/hypotheses/H1/e6/primary_seed0_median` and `/hypotheses/H1/random_state_sd`; every H1, H1c, H2b block (estimates, intervals, p, m, verdict words, residual qualifier, all concordance and sensitivity members, leave-one-out, tolerance, K = 64, B-only, D-only) is equal (asserted per key). (3) secondary.json differs at 20 paths (list in am11_staging/am11_analyze_changed_keys.json), all seed-0-labelled descriptive items:
- sections[4] student A22: `arms/A22/zero_violation/n_vpr_zero`, `n_zero_violation`;
- sections[7] 41-point against 21-point grid, A1 seed 0: `mean_abs_difference`, `mean_signed_difference`, `values/<t>/g21` for 1050, 1068, 1480, 1510, 44972 (the g21 value was a 3-seed table VPR; mean abs difference 0.04355 -> 0.03072, mean signed 0.02938 -> 0.01568 in the frozen run's data: this is the plan's "agree within 1 percentage point" check (line 135 (iv)), so the seed fix changes a number that the plan compares with a limit; flagged for the owner);
- sections[8] E5 (LightGBM, TabICLv2, TabPFN) `by_n/full/median_vpr_all`, `median_vpr_common`, `median_mass_common`;
- sections[11] A15a reference-draw stability `A15a/vpr/1068`, `A15a/vpr/1510`.
Corrected analysis.json / secondary.json go to the overlay directory (separate files); the frozen files are not rewritten.

---------------------------------------------------------------------------------------------------------------------------------------------------
## 8 Concerns for the controller
1. The 41-point agreement item (secondary.json sections[7]) moves with the seed fix, from mean abs 0.04355 to 0.03072 (plan limit 0.01, line 135 (iv)); both are above the limit, but the S20 concern about it should be re-read on the corrected number.
2. H2b comparators A4, A6, A17 losses do not depend on the grid and are not rerun; only their E1 VPR does (N3, N4 for 196 and 46950 only; the other five NaN tables stay frozen for those arms).
3. `gen_aug` (A21-A24 augmentation) shares the defect; the factorial on 46929, 982 and the tier-A seed combinations beyond N5/N6 is not in the owner's list.
4. EBM, pyGAM, RealMLP, A11a, A11c: plan line 185 promises median imputation; the code has none (VERIFY s1 grep). Not in OI-036.
5. Sensitivity (i) and the roster, `grid_fn` and executor edits are described, not staged or tested beyond the helper functions; they need the same Codex and gate-auditor pass.
6. Staged tests import frozen files by relative path; see the freeze note.

---------------------------------------------------------------------------------------------------------------------------------------------------
## 9 S22 staging completion (PRP4-S22-lab, 2026-11-24; appended, nothing above was rewritten; details and test commands: am11_staging/STAGING_REPORT_S22.md)

Changes to s2, s4 and s8 concern 5, all staged as copies (frozen files untouched; `freeze_c02.py --verify`: 37 files, 0 mismatch):
- (i) staged and tested: engine.py `run_repair_suite(..., grid_fn=None)` and the one changed xg_cache line (default None: byte-identical rows and curves to the frozen engine on a toy table, tested); roster.py items `e1_marg_tfm` (A1_marg, gpu, scope A3, in TFM_ITEMS) and `e1_marg_lgb` (A3_marg, cpu, scope A3), both `exploratory=True` (outside the confirmatory set; s2 was silent); executors.py `ex_e1_marg_tfm`, `ex_e1_marg_lgb` (rows labelled A1_marg / A3_marg, curves saved with 21 columns). Diffs: AM11.diff (engine, models), AM11_roster.diff, AM11_executors.diff (regenerated, now include these edits). Floors prerequisite: am11_copy_floors.py (dry by default, `--apply` copies the frozen floors of the ten unaffected tier-A tables, never overwrites, never copies an affected table).
- (ii) staged and tested: am11_density_pass.py (CPU, reads saved curves, rebuilds folds and probe rows, checks the probe rows against the saved grid, applies am11_sens.density_mask, writes A1_dens / A3_dens rows plus a table-level file through analyze_main.table_vpr). Rule fixed before any result (controller): a dropped point is removed and its two neighbours become adjacent (test_dropped_middle_point_makes_its_neighbours_adjacent). The pass first reproduces the saved vpr rows with an all-True mask (exit 3 on a mismatch). Measured cost below.
- (c) A21-A24 extension to 46929 and 982 (OI-037): the units are `fact_labels_tfm` (GPU) and `fact_students` (CPU) on 46929 and 982, seeds 0-2 (no code change; `--tables` only). Dry-run: 6 GPU + 6 CPU units.
- (d) jitter floors: controller decision RERUN. C1 (7 units) is the first block; the order below puts it before every reader of floors/<table>.json; unit order inside a table is guaranteed by ITEM_ORDER (jitter first, tested).

Unit and cost table (am11_units.py reproduces it: `python -I research/revamp/design/am11_staging/am11_units.py`; MEASURED = summed `wall_s` of runs/C02-main/results/<table>__s<seed>__<item>.json of the same units; PROXY = upper bound as in s2, source tfm_grid / gbdt_lgb wall of the same tables):
| order | block | items | tables | units | device | hours | kind |
|---|---|---|---|---|---|---|---|
| 1 | C1 | jitter | 196, 46929, 46950, 982, 38, 46920, 46940 | 7 | GPU | 0.161 | MEASURED |
| 2 | (floors) | am11_copy_floors.py --apply | ten unaffected tier-A tables | 0 | CPU | 0 | instant |
| 3 | C2 | tfm_grid | same 7 | 15 | GPU | 7.296 | MEASURED |
| 4 | C3 | gbdt_lgb | same 7 | 15 | CPU | 0.355 | MEASURED |
| 5 | C4 | baselines | same 7 | 15 | CPU | 0.009 | MEASURED |
| 6 | N5 | fact_labels_tfm | 196, 46950 | 6 | GPU | 0.392 | MEASURED |
| 7 | N5x | fact_labels_tfm | 46929, 982 (OI-037 extension) | 6 | GPU | 0.260 | MEASURED |
| 8 | N6 | fact_students | 196, 46950 | 6 | CPU | 0.910 | MEASURED |
| 9 | N6x | fact_students | 46929, 982 (extension) | 6 | CPU | 0.335 | MEASURED |
| 10 | N3 | gbdt_xgb | 196, 46950 | 6 | CPU | 0.226 | MEASURED |
| 11 | N4 | gbdt_cat | 196, 46950 | 6 | CPU | 3.617 | MEASURED |
| 12 | S1 | e1_marg_tfm | 14 tier A | 42 | GPU | <= 7.917 | PROXY |
| 13 | S2 | e1_marg_lgb | 14 tier A | 42 | CPU | <= 0.954 | PROXY |
| 14 | S3 | am11_density_pass.py (after the C2/C3 curves exist) | 14 tier A, A1 and A3 | 84 table-seed-arm passes | CPU | <= 0.2 | extrapolated from two timed tables |
Totals: 172 run_main units (76 GPU, 96 CPU; the s4 table had 160, the 12 extra are N5x and N6x). GPU 16.02 h (measured 8.109 h + S1 proxy <= 7.917 h); CPU 6.41 h (measured 5.452 h + S2 proxy <= 0.954 h) plus S3 <= 0.2 h. Core C1-C4 52 units 7.46 h GPU / 0.36 h CPU, as in s4.
The extension costs 0.260 h GPU (46929 795 s + 982 139 s) and 0.335 h CPU (46929 837 s + 982 371 s) (results/<t>__s<seed>__{fact_labels_tfm,fact_students}.json, `wall_s`).
Density pass, measured (wall of the whole script incl. table load and self-check, CPU, one process): table UCI-304 (3000 rows after the cap, 280 columns): 26.2 s for 4 units (A3 seeds 0-2, A1 seed 2; the frozen run has no A1 curves for its seeds 0 and 1), table load 1.1-1.5 s per seed; table 1590: 41.7 s for 6 units (A1 6.1-8.3 s, A3 5.3-6.6 s per unit). No VPR value was read. Sources: am11_staging/scratch_density/density_meta.json and scratch_density/t1590/density_meta.json. The S3 total is an extrapolation: 84 passes x at most 8.3 s = 11.6 min plus loads.

Dry-run counts with the overlay (run_main.py in a scratch copy of analysis/revamp/main with the staged files; no table opened): C1 7; C2 15; C3 + C4 30; fact_labels_tfm on 196, 46950, 46929, 982: 12 GPU; fact_students on the same four tables: 12 CPU; gbdt_xgb + gbdt_cat on 196, 46950: 12 CPU; `--items e1_marg_tfm --device cuda`: 42; `--items e1_marg_lgb --device cpu`: 42 (also asserted in tests/test_am11_s22_marg_density.py).

Commands in run order (project root; `--out runs/C02-am11`; GPU blocks one at a time, after the owner's release of the GPU):
```
T7=196,46929,46950,982,38,46920,46940
python analysis/revamp/main/run_main.py --out runs/C02-am11 --after-freeze --device cuda --tfm-device cuda --drive --tables $T7 --items jitter          # C1
python -I analysis/revamp/main/am11_copy_floors.py --frozen runs/C02-main --out runs/C02-am11 --apply                                             # floors of the ten unaffected tier-A tables
python analysis/revamp/main/run_main.py --out runs/C02-am11 --after-freeze --device cuda --tfm-device cuda --drive --tables $T7 --items tfm_grid       # C2
python analysis/revamp/main/run_main.py --out runs/C02-am11 --after-freeze --device cpu --drive --tables $T7 --items gbdt_lgb,baselines              # C3, C4
python analysis/revamp/main/run_main.py --out runs/C02-am11 --after-freeze --device cuda --tfm-device cuda --drive --tables 196,46950,46929,982 --items fact_labels_tfm   # N5, N5x
python analysis/revamp/main/run_main.py --out runs/C02-am11 --after-freeze --device cpu --drive --tables 196,46950,46929,982 --items fact_students   # N6, N6x
python analysis/revamp/main/run_main.py --out runs/C02-am11 --after-freeze --device cpu --drive --tables 196,46950 --items gbdt_xgb,gbdt_cat       # N3, N4
python analysis/revamp/main/run_main.py --out runs/C02-am11 --after-freeze --device cuda --tfm-device cuda --drive --items e1_marg_tfm             # S1
python analysis/revamp/main/run_main.py --out runs/C02-am11 --after-freeze --device cpu --drive --items e1_marg_lgb                              # S2
python analysis/revamp/main/am11_overlay.py --frozen runs/C02-main --am11 runs/C02-am11 --out runs/C02-am11-overlay
python analysis/revamp/main/am11_density_pass.py --runs runs/C02-am11-overlay --out runs/C02-am11-dens --root .                                    # S3
```
Does not match the proposal, or needs a decision:
1. UCI-304 `tfm_grid` seeds 0 and 1 are MEMCAP in the frozen run (results/UCI-304__s0__tfm_grid.json: uss=9.11 GB, wall 4547 s; s1: uss=4.00 GB, wall 1200 s); only seed 2 has A1 curves. S1 on UCI-304 will probably hit the same 4 GB cap, and A1_dens cannot be computed for UCI-304 seeds 0 and 1. The S1 proxy includes 1.79 h for its three units (seed 0 costed at the seed-1 wall); without UCI-304 S1 is 39 units, <= 6.12 h, and the GPU total 14.23 h. Controller decision, not made here.
2. s2 said the density script was about 40 lines; the staged one is about 140 lines because it adds the probe-row integrity check (own value present in every saved grid row) and the self-check against the saved rows. The check does not change any result.
3. am11_sens.density_mask now never keeps a NaN grid point (196 horsepower rows with a NaN neighbour value); before, such a point was median-imputed and could pass the mask. dedup_rows removes a NaN x anyway, so the VPR is the same; only the descriptive dropped_share differs.
4. The two new roster items are marked exploratory (outside the confirmatory set); the proposal did not say. `--no-exploratory` therefore skips them.
5. The freeze command (s6) must add am11_density_pass.py, am11_copy_floors.py, am11_units.py and tests/test_am11_s22_marg_density.py as new files, and roster.py as a changed file; the diffs are in am11_staging.

---------------------------------------------------------------------------------------------------------------------------------------------------
## 10 S22 review fixes (PRP4-S22-lab2, 2026-11-24; appended, nothing above was rewritten; evidence and commands: am11_staging/FIXES_REPORT_S22.md)

Source: research/revamp/audits/REVIEW_AM11_S22.md (PASS-WITH-FIXES, 4 FIXABLE). This section supersedes the file list and the placeholders of s6 and s9 item 5; s6 and s9 stay as written.

### 10.1 Complete freeze file list
Changed frozen files (5, patched copies in am11_staging/): analysis/revamp/main/engine.py, models.py, executors.py, roster.py, analyze_main.py.
New files (outside the frozen set until `--add`): analysis/revamp/main/am11_sens.py, am11_density_pass.py, am11_copy_floors.py, am11_overlay.py, am11_units.py, dump_analysis.py, am11_analyze_changed_keys.json.
New test files and fixtures (analysis/revamp/main/tests/): am11_paths.py, test_am11_knn_nan.py, test_am11_sens_overlay.py, test_am11_analyze_fix.py, test_am11_s22_marg_density.py, make_frozen_reference.py, fixtures/pre_am11.md5.json, fixtures/pre_am11/engine.py, models.py, executors.py, roster.py, analyze_main.py (the five pre-AM11 sources, see 10.2).
Not hashed (outputs, not sources): am11_units.json, the four *.diff files, scratch_density/, STAGING_REPORT_S22.md, FIXES_REPORT_S22.md.
Total: 24 files in the amendment list (5 changed, 19 new); `freeze_c02.py --verify` then lists 37 + 19 = 56 files.

### 10.2 Post-application baseline problem: decision
Problem (review check 8b): four staged test files compare the patched code with the frozen originals. After the patch the frozen originals no longer exist in analysis/revamp/main, so those tests would fail (or compare patched code with itself).
Chosen: save the five pre-AM11 source files as reference fixtures NOW (tests/fixtures/pre_am11/, written by the saved script tests/make_frozen_reference.py, which refuses to run unless each file's md5 equals the freeze record in research/revamp/decisions/C02_FREEZE*.md5; hashes in fixtures/pre_am11.md5.json), and make every "frozen against patched" comparison load the frozen side from there (tests/am11_paths.py: REF). Why this and not a one-time pre-application audit script: (1) the byte-identity, NaN-collapse and two-key analysis-difference tests keep running after application, so the same suite can be re-run later and the count written in the record is reproducible from the frozen tree; (2) the reference files sit under hash control with the rest; (3) nothing depends on analysis/revamp/main still holding the old files. The fixtures are the unchanged original sources, not copied results; the frozen run output (runs/C02-main/analysis.json) is still read from disk as before. tests/am11_paths.py also resolves STAGE, MAIN and ROOT in both layouts (staged and applied), which removes the `STAGE.parents[3]` problem; am11_density_pass.py and am11_units.py take MAIN = their own folder when data_loader.py sits beside them. Run make_frozen_reference.py only before the patch is applied (it was run once, in S22; re-running after application refuses).
Verified: staged suite in the overlay layout and in a simulated post-application layout (scratch copy of the frozen tree with the patched and new files over it, runs/ a junction to the real runs, read only): counts in FIXES_REPORT_S22.md.

### 10.3 Density pass, NaN own value (review check 5)
am11_density_pass.py: the own-value integrity check uses `equal_nan=True`. A probe row with a NaN own value (196 horsepower) has a NaN in its saved grid row (engine.knn_grid appends Xq[:, col]), so NaN matches NaN in this comparison only. Treatment of such a row, same as the frozen code: in the all-kept computation its NaN grid cell is dropped by endpoints.dedup_rows (NaN sorts last, `np.diff > 0` is False); am11_sens.density_mask never keeps a non-finite grid cell, so the kept curve is identical; the cell counts into the descriptive dropped_share in the masked computation only. Tested (the NaN row gives the same pairs under an all-True threshold as the frozen curve_vpr); run on table 196, seed 0: completes, 0 self-check mismatches.

### 10.4 Record paragraph (replaces the s6 block; `[APPLY-TIME: ...]` marks what exists only when the patch is applied and the gates have run)
```
## AM-11 ([APPLY-TIME: controller session id], 2026-11-24 [APPLY-TIME: HH:MM] IST): training-fold median imputation in the neighbour distance, A10 and A19; corrected-unit rerun, the plan's E1 sensitivities (i) and (ii), and the table_vpr seed-subset correction
Trigger. Independent audit research/revamp/audits/VERIFY_KNN_NAN_S21.md (VERDICT: CONFIRMED): engine.knn_neighbors standardises with Xtr.mean(0)/std(0) with no NaN
handling, so on a table with a NaN in any other numeric column every probe row received the first 50 training rows in file order as neighbours (196 weight and displacement,
46929, 46950, 982; tier B 38, 46920 Departure, 46940), and A10 and A19 had no imputation although plan line 185 lists linear and kNN among the median-imputed models.
The results of the main run were seen before this amendment; they are kept unchanged as the confirmatory record. Owner rulings OI-036 / D0025 (option C, 2026-11-24 17:50 IST) and
OI-037 / D0026 (scope, 18:10 IST); staging decisions D0027 (jitter floors rerun; density pairs between adjacent kept points), D0028 (UCI-304 kept and run last; the two new items
carry exploratory=True meaning "outside the confirmatory set"), D0029 (table_vpr seed-subset fix included, with disclosure). Codex review of the defect and the plan:
research/debates/2026-11-24-PRP4-S21-knn-nan-defect; Codex review of the AM-11 code: [APPLY-TIME: debate id of the round after 2026-11-25 23:58];
gate-auditor: research/revamp/audits/REVIEW_AM11_S22.md (PASS-WITH-FIXES, 4 fixable, closed in research/revamp/design/am11_staging/FIXES_REPORT_S22.md) and [APPLY-TIME: final gate verdict file, audits/GATE_AM11_S21.md or successor].
Change.
- engine.py: train_medians, fill_nan; knn_neighbors fills NaN with the training-fold column medians before standardising (distance only; the constrained column stays out of the
  distance, categorical codes unchanged; X given to TFMs and GBDTs is never filled). A matrix without NaN takes the old path unchanged (byte-identical neighbour sets, tested).
  run_repair_suite takes grid_fn=None (default: knn_grid; one changed line).
- models.py: fit_linear_signed (A10) and fit_knn (A19) fit and predict with training-fold median imputation.
- executors.py: grid curves of the native arms (A4, A6, A17), A10, A19, A20 and the factorial cells are saved (no computed quantity changes); executors ex_e1_marg_tfm, ex_e1_marg_lgb.
- roster.py: items e1_marg_tfm (A1_marg, GPU) and e1_marg_lgb (A3_marg, CPU), both exploratory=True; e1_marg_tfm in TFM_ITEMS. The A3 companion is needed because H1c is d = VPR(A1) - VPR(A3).
- am11_sens.py, am11_density_pass.py (sensitivity ii: a probe point is kept only if its distance to its 10th nearest training row is at most the 95th percentile of the leave-one-out
  value over training rows; a dropped point is removed and its neighbours become adjacent; E1 is evaluated on the kept points, so the row range, tolerance and flat-row floor follow the
  kept curve), am11_copy_floors.py, am11_overlay.py, am11_units.py, dump_analysis.py: new, CPU, no model is fitted by them.
- analyze_main.py (D0029): table_vpr averages only the requested seeds (before: every seed present). Effect, all computed: see the disclosure below.
Rerun: 172 run_main units (76 GPU, 96 CPU; AM11_PROPOSAL.md s9) and the density pass (84 table-seed-arm passes) into runs/C02-am11 and runs/C02-am11-dens ([APPLY-TIME: launch time and GPU release]);
corrected results are read beside the frozen ones through runs/C02-am11-overlay as a post-result deviation. The frozen analysis.json, ANALYSIS.md, secondary.json, SECONDARY.md and runs/C02-main/results are not edited.
Reading rule: "the H1 verdict must hold under (i) and (ii)" is evaluated on A1 (and A1 against A3 for H1c), not on repaired arms on the marginal grid; the verdict wording of H1, H1c and H2b is decided by the owner and the gate rule, not by this record.
D0029 disclosure. Path list source: research/revamp/design/am11_staging/am11_analyze_changed_keys.json. Values: frozen in runs/C02-main/analysis.json and runs/C02-main/secondary.json; corrected in runs/C02-am11-overlay/analysis.json and secondary.json
([APPLY-TIME: frozen and corrected value per path, copied from those files after the overlay analysis]).
analysis.json changes at 2 paths, both print-only: /hypotheses/H1/e6/primary_seed0_median; /hypotheses/H1/random_state_sd. Every H1, H1c and H2b estimate, interval, p, m, verdict word and concordance member is equal (REVIEW_AM11_S22.md check 4).
secondary.json changes at 20 paths (sections[i] items):
  sections[4] student A22: arms/A22/zero_violation/n_vpr_zero; arms/A22/zero_violation/n_zero_violation (the A22 zero-violation count the plan ties to a unit test, line 172);
  sections[7] 41-point against 21-point grid, A1 seed 0: mean_abs_difference; mean_signed_difference; values/1050/g21; values/1068/g21; values/1480/g21; values/1510/g21; values/44972/g21 (the plan's agreement check, line 135 iv);
  sections[8] E5 by_n/full for LightGBM, TabICLv2, TabPFN: median_vpr_all; median_vpr_common; median_mass_common (9 paths);
  sections[11] A15a reference-draw stability: A15a/vpr/1068; A15a/vpr/1510.
Not changed: any threshold, tolerance, family, direction, table list, sign file, seed, probe size, the primary grid definition (21 quantiles of 50 neighbours plus own value), the
repair definitions, the NaN read-off of the repaired arms (kept, D0026 item 3: a NaN constrained value keeps the s10.13 missing-arm rule, cause disclosed).
Known omissions, disclosed (D0026 item 4): median imputation for EBM, pyGAM, RealMLP, A11a, A11c (plan line 185) is not added and not rerun.
Files: changed analysis/revamp/main/engine.py, models.py, executors.py, roster.py, analyze_main.py; added am11_sens.py, am11_density_pass.py, am11_copy_floors.py, am11_overlay.py, am11_units.py,
dump_analysis.py, am11_analyze_changed_keys.json, tests/am11_paths.py, tests/test_am11_*.py (4), tests/make_frozen_reference.py, tests/fixtures/pre_am11.md5.json, tests/fixtures/pre_am11/*.py (5), all under hash control (amendment AM11).
Tests: [APPLY-TIME: suite count after application, expected 225 passed, 4 skipped = 186 existing + 39 AM-11]; staged evidence before application: 39 AM-11 tests passed staged (38 + 1 NaN own-value test); existing suite with overlay 186 passed, 4 skipped; simulated post-application tree 225 passed, 4 skipped. Validator: gate-auditor, [APPLY-TIME: verdict file].
```

### 10.5 Freeze command (replaces the one in s6)
Run from the project root after the code is applied (copy the files from am11_staging, tests/ including fixtures/; make_frozen_reference.py was already run before the copy):
```
python -I tools/freeze_c02.py --amend AM11 --add --who [APPLY-TIME: session id] \
  --files analysis/revamp/main/engine.py analysis/revamp/main/models.py analysis/revamp/main/executors.py analysis/revamp/main/roster.py analysis/revamp/main/analyze_main.py \
          analysis/revamp/main/am11_sens.py analysis/revamp/main/am11_density_pass.py analysis/revamp/main/am11_copy_floors.py analysis/revamp/main/am11_overlay.py \
          analysis/revamp/main/am11_units.py analysis/revamp/main/dump_analysis.py analysis/revamp/main/am11_analyze_changed_keys.json \
          analysis/revamp/main/tests/am11_paths.py analysis/revamp/main/tests/make_frozen_reference.py \
          analysis/revamp/main/tests/test_am11_knn_nan.py analysis/revamp/main/tests/test_am11_sens_overlay.py analysis/revamp/main/tests/test_am11_analyze_fix.py analysis/revamp/main/tests/test_am11_s22_marg_density.py \
          analysis/revamp/main/tests/fixtures/pre_am11.md5.json analysis/revamp/main/tests/fixtures/pre_am11/engine.py analysis/revamp/main/tests/fixtures/pre_am11/models.py \
          analysis/revamp/main/tests/fixtures/pre_am11/executors.py analysis/revamp/main/tests/fixtures/pre_am11/roster.py analysis/revamp/main/tests/fixtures/pre_am11/analyze_main.py \
  --reason "AM-11 (OI-036 D0025, OI-037 D0026, D0027-D0029): training-fold median imputation for the neighbour distance, A10, A19; marginal-grid and density sensitivities; table_vpr seed filter"
python -I tools/freeze_c02.py --verify
```
Apply order: (1) make_frozen_reference.py (done, output in tests/fixtures/), (2) copy the files into analysis/revamp/main (the five changed ones overwrite the frozen ones; the frozen files are read-only, clear the attribute), (3) `python -m pytest analysis/revamp/main/tests` (CUDA_VISIBLE_DEVICES empty), (4) the freeze command. Before step 2, `freeze_c02.py --verify` shows 37 files, 0 mismatch (S22).

## 11 S23: density reading B (D0030) and A3 companion label (PRP4-S23-lab, 2026-12-01; appended, nothing above was rewritten; commands and md5: am11_staging/D0030_REPORT_S23.md)

### 11.1 What changed (staged copies only; frozen tree and runs/C02-main untouched)
- am11_sens.py: new function `curve_vpr_density_b(xg, F, sign, mask, tol, flat_abs_floor, min_pairs)`, same output keys as endpoints.curve_vpr. Reading B: a pair counts only if its two points are adjacent on the full deduplicated grid (frozen dedup_rows: sorted by x, first of each distinct x, NaN x dropped) and both endpoints are kept. Row range and flat floor use the kept points (as in A); a row needs at least MIN_ADMISSIBLE_PAIRS (5) such pairs. With every point kept, B equals the frozen curve_vpr. `curve_vpr_density` (reading A) and `density_mask` are unchanged.
- am11_density_pass.py: `pooled(..., reading="A")` (default unchanged) and `density_unit(..., rows_b=None)`. With the default nothing changes. The command line run passes a list: density_rows.json holds the A rows first, in the earlier order and with the earlier values, then the B rows (same arm labels A1_dens / A3_dens, metrics `vpr_B`, `pairs_B`; dropped_share is shared because the mask is the same). density_table_vpr.json keeps keys A1_dens, A3_dens unchanged and appends A1_dens_B, A3_dens_B (same AM.table_vpr). density_meta.json gains `rule_B`.
- No new file. Freeze list of s10.1 and s10.5 unchanged (24 files); the three touched files, am11_sens.py, am11_density_pass.py and tests/test_am11_s22_marg_density.py, are already on it, so their hashes are taken at freeze time. The four AM11*.diff files cover only the five changed frozen files and were not regenerated.

### 11.2 Tests (staged suite, 39 before, 44 after; all pass)
Added to tests/test_am11_s22_marg_density.py (5): test_reading_a_is_unchanged_golden_toy_values (A golden values computed before the edit, exact equality); test_reading_b_with_all_points_kept_equals_reading_a_and_the_frozen_pairs; test_reading_b_toy_curve_dropping_one_interior_point_removes_two_pairs_while_a_bridges_them (hand values: full 27 pairs, 3 violations; A 24 pairs, 3 violations, VPR 0.125; B 21 pairs, 0 violations); test_reading_b_treats_a_nan_own_value_row_as_reading_a_does (s10.3); test_density_unit_reading_b_rows_with_a_real_threshold_never_exceed_a_pairs_and_leave_a_rows_untouched. Mutation check: replacing the both-endpoints rule in curve_vpr_density_b by "all adjacent pairs" made 3 of the 5 fail; restored.
Real data, table 196 seed 0 (s10.3 command, output scratch_density/p196_B): 0 self-check mismatches; the A rows and the A keys of the table file are byte-identical to the earlier scratch output (scratch_density/p196_preB); B fields exist; pairs summed over features: A1 12263 under A and 12263 under B, A3 12258 under A and 12258 under B.

### 11.3 Text additions for the s10.4 record paragraph
(i) D0030 (decision of 2026-12-01, fixed before any corrected number exists): "For the density-rule sensitivity (ii), reading A (pairs formed between adjacent kept points, D0027) is the primary reading, fixed 2026-11-24; reading B (only pairs that were adjacent on the full deduplicated grid and have both endpoints kept) is a disclosed alternative implementation of the same plan sensitivity (ii), not a new sensitivity, computed from the same saved curves with no refit; the H1 'must hold under (ii)' reading uses A, and any disagreement between A and B is stated."
(ii) "e1_marg_lgb (A3_marg) is a companion analysis for reading H1c on the same grid; it is not plan-mandated (Codex round 05 Q1)."
