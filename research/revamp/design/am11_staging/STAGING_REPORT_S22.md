# AM-11 staging completion, PRP4-S22 lab-engineer (2026-11-24)

Scope: finish the staging of AM-11 before review (HANDOFF_S22 step 1). Frozen files were not edited (`python -I tools/freeze_c02.py --verify` at the end: 37 files, 0 mismatch). Nothing committed. CPU only; no GPU model loaded. Every number below has its source in the line or in the cited file.

## 1 What was staged (all under research/revamp/design/am11_staging/)

| file | status | content |
|---|---|---|
| engine.py | changed copy | `run_repair_suite(..., grid_fn=None)`; one changed line: `xg_cache[c] = (grid_fn or knn_grid)(...)` |
| roster.py | NEW staged copy | items `e1_marg_tfm` (A1_marg, gpu, scope A3, exploratory, in TFM_ITEMS), `e1_marg_lgb` (A3_marg, cpu, scope A3, exploratory) inserted after `a13` |
| executors.py | changed copy | `from am11_sens import marginal_grid`; `ex_e1_marg_tfm`, `ex_e1_marg_lgb`; two EXECUTORS entries |
| am11_sens.py | edited | `density_mask` never keeps a NaN grid value |
| am11_density_pass.py | NEW | sensitivity (ii) CPU pass over saved curves |
| am11_copy_floors.py | NEW | floors prerequisite, dry by default |
| am11_units.py | NEW | unit list in run order, counts from `roster.work_plan`, costs from frozen results |
| tests/test_am11_s22_marg_density.py | NEW | 18 tests |
| AM11.diff, AM11_roster.diff, AM11_executors.diff | regenerated | frozen to staged, `diff -u` (AM11_analyze_main.diff unchanged) |
| scratch_density/ | scratch output | density pass run for the cost measurement; no value in it was read |
| am11_units.json | output | block table of am11_units.py |

Proposal section "9 S22 staging completion" was appended to research/revamp/design/AM11_PROPOSAL.md (earlier text untouched).

## 2 Tests (commands from the project root; Python C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe)

| run | command | result |
|---|---|---|
| staged tests in place (5 files) | `python -m pytest research/revamp/design/am11_staging/tests -q -rs -p no:cacheprovider` | 38 passed (20 earlier + 18 new), 42.97 s |
| unpatched baseline | scratch copy of analysis/revamp/main, `python -m pytest tests -q -rs -p no:cacheprovider` | 186 passed, 4 skipped, 271.45 s |
| existing suite with the overlay | same scratch copy with the 11 staged files copied over (engine, models, executors, roster, analyze_main, am11_*), the three earlier am11 test files and the new one excluded | 186 passed, 4 skipped, 271.56 s (identical to the baseline; the 4 skips are "development table not in the pilot cache", test_additive_repair.py:170 and test_shared_eval.py:251) |
| staged tests inside the overlay with `AM11_FROZEN_DIR` = the real frozen dir | `pytest <overlay>/tests/test_am11_*.py` | 37 passed, 1 skipped (test_am11_analyze_fix.py:27 "frozen run not on disk": it looks for runs/C02-main relative to the staging folder; it passes in place) |

New tests (what they prove): default `grid_fn=None` gives rows, sink curves and signature identical to the frozen engine on a toy table (canonical JSON and `.tobytes()`); `grid_fn=marginal_grid` gives (probe, 21) curves equal to the training-fold quantiles, row independent, loss rows unchanged; roster items, 42 + 42 plan, CPU launch never schedules the GPU item, GPU memory class; adding the items leaves the existing plan (cuda and cpu) identical to the frozen roster; jitter first on every table; unit-list counts; executors with the `StubTFM` and LightGBM give arms A1_marg / A3_marg and curves of 21 columns; `run_main.py --dry-run` in an overlay copy lists exactly 42 (cuda, e1_marg_tfm) and 42 (cpu, e1_marg_lgb), 0 on the other device, writes nothing; floors helper copies only the ten unaffected tier-A floors, never overwrites, never touches the frozen dir; density mask equals an independent brute-force reference (NaN column, categorical column); NaN grid value never kept; a dropped middle point makes its neighbours adjacent; density unit reproduces the saved rows with all points kept (infinite threshold), flags a wrong saved value, raises on a wrong probe set, shares one threshold per fold.

## 3 Dry-run counts (run_main.py `--dry-run` in the overlay; no table opened)

C1 jitter 7 (GPU); C2 tfm_grid 15 (GPU); gbdt_lgb + baselines 30 (CPU); fact_labels_tfm on 196, 46950, 46929, 982: 12 (GPU); fact_students on the same: 12 (CPU); gbdt_xgb + gbdt_cat on 196, 46950: 12 (CPU); e1_marg_tfm 42 (GPU); e1_marg_lgb 42 (CPU). Combined plan for table 196 starts jitter s0, tfm_grid s0, e1_marg_tfm s0, fact_labels_tfm s0. Total 172 units (76 GPU, 96 CPU) from am11_units.py.

## 4 Measured costs

Source of every MEASURED figure: sum of `wall_s` over runs/C02-main/results/<table>__s<seed>__<item>.json (computed by am11_units.py; `exec_s` fallback not needed).
- A21-A24 extension (OI-037): fact_labels_tfm 46929 795 s + 982 139 s = 0.260 h GPU; fact_students 46929 837 s + 982 371 s = 0.335 h CPU. The 196 + 46950 blocks reproduce the proposal (0.392 h, 0.910 h).
- Blocks: see the table in AM11_PROPOSAL.md s9. GPU total 16.02 h (8.109 measured, S1 proxy <= 7.917); CPU total 6.41 h (5.452 measured, S2 proxy <= 0.954) plus S3 <= 0.2 h. S1 and S2 reproduce the proposal's proxies (7.91, 0.95).
- Density pass (sensitivity ii), wall time only: table UCI-304 26.2 s for 4 units (load 1.1-1.5 s per seed; unit 5.3-5.8 s), source scratch_density/density_meta.json; table 1590 41.7 s for 6 units (unit 5.3-8.3 s), source scratch_density/t1590/density_meta.json. The self-check (all points kept reproduces the saved vpr rows) gave 0 mismatches on both. 84 passes for the full study: extrapolation <= 11.6 min plus loads; labelled as such. No VPR value was opened or reported.

## 5 Does not match the proposal, or open

1. UCI-304 `tfm_grid` seeds 0 and 1 are MEMCAP in the frozen run (results/UCI-304__s0__tfm_grid.json uss=9.11 GB wall 4547 s; s1 uss=4.00 GB wall 1200 s). S1 on UCI-304 will likely repeat it (proxy share 1.79 h); A1_dens for UCI-304 is possible for seed 2 only. Without UCI-304: S1 39 units, <= 6.12 h, GPU total 14.23 h. Needs a controller decision.
2. The two new items are marked `exploratory=True` (the proposal was silent); `--no-exploratory` skips them. The controller may prefer False.
3. The density script is about 140 lines, not about 40 (integrity check of the rebuilt probe rows, self-check). `density_mask` now drops NaN grid values (no effect on VPR).
4. The density pass and the floors helper read tables/frozen floors from the project root (`--root .`); they were not run into runs/ (the floors helper was only unit-tested in tmp_path).
5. Freeze command (proposal s6) needs the new files added: am11_density_pass.py, am11_copy_floors.py, am11_units.py, tests/test_am11_s22_marg_density.py; roster.py becomes a changed file. The staged test files import the frozen dir by relative path (`AM11_FROZEN_DIR` to override).
6. Not touched, still open from the proposal: NaN read-off of repaired arms (s3), imputation of EBM/pyGAM/RealMLP/A11a/A11c (disclose only, OI-037).
