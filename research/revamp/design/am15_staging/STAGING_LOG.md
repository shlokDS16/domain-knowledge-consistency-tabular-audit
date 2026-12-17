# AM-15 Part B staging log

## Status

Implementation is paused at the specification gate. I found protocol choices that would change the analysis, so I have not written a driver or analysis implementation.

## Open questions

1. **Native tree tuning protocol.** The binding task asks for a “tree-tuning hold-out inside inner-fit,” and requires an assertion covering those hold-out rows. The frozen A4/A6/A17 executor path in `analysis/revamp/main/executors.py` calls `models.gbdt_fit_fns`; its `fit` uses `models.search_cv` (five-fold CV), not the fixed 80/20 `models.holdout_search` path. Which protocol governs inner A4/A6/A17? Should the AM-15 inner trees use the frozen executor's five-fold CV (then there are no separate tree hold-out rows to assert), or use the 80/20 hold-out while keeping K=16 and the frozen model/configuration functions?

2. **Table-level bootstrap.** The analysis plan requires a “table-level bootstrap” beside the primary, but does not specify the resampling count, RNG seed, or interval/summary. What bootstrap procedure and reporting quantity should be used?

## Commands and results

- `graph-memory brief` — completed; repo graph reports current frozen project context.
- Read `research/revamp/design/AM15_RULE_PROPOSAL.md` in full, including “Revision after D3”; read `research/revamp/design/AM15_ANALYSIS_PLAN.md` in full; read `research/revamp/design/am15_rule/FEASIBILITY.md` in full.
- Source inspection: `analysis/revamp/main/executors.py`, `engine.py`, `models.py`, `data_loader.py`, `endpoints.py`, `stats_exact.py`, `constants.py`, and `main_config.json`. No real table fit was run and no `runs/C02-main` result was opened.
- Regression command: `.venv-ag/Scripts/python.exe -I -m pytest analysis/revamp/main/tests -q` — **rc=1**, pytest unavailable in project venv (`No module named pytest`). No tests were collected.
- Staging tests run: **0 passed / 0 collected**.

## Changes

Only this staging log has been written. Frozen source tree `analysis/revamp/main/` was not modified.

## Part A

### Implementation

- Added `am15_flips.py` and `tests/test_am15_flips.py`; the frozen plan MD5 matched `25d4c75202a4fa97fe592bbba73bfc53` before implementation.
- The driver imports frozen fold/data, curve, endpoint, and `stats_exact` code from `analysis/revamp/main/`. It reads the AM-11 overlay curve set, checks stored VPR before flip evaluation, and supports a self-check-only `--dry-run`.
- Implemented training-label thresholds per outer fold, tolerance-qualified direction-aware flips, the specified aggregation, A-1/A-2 intervals, PFR/VPR conversion, threshold/tolerance beside quantities, and marginal-grid/density sensitivity calculations.
- No real analysis was run and `runs/C02-am15-flips/flips.json` was not created. The only data check was the permitted one-table dry run.

### Verification

- Built-in `unittest`: 7 passed. `pytest` is unavailable in `.venv-ag`; tests were run directly with `.venv-ag/Scripts/python.exe -I`.
- Dry run: `.venv-ag/Scripts/python.exe -I research/revamp/design/am15_staging/am15_flips.py --dry-run --tables 1050 --seeds 0` printed `selfcheck_units=2 features=2 failures=0`.
- Frozen tree was read-only. No Part B files were changed.

## Part B build continuation (controller Addendum 1)

- Read `AM15_RULE_PROPOSAL.md` through �Revision after D3�, the complete `AM15_ANALYSIS_PLAN.md` including Addendum 1, and `am15_rule/FEASIBILITY.md`. Confirmed the updated plan hash is present in `am15_staging/PLAN_HASHES.md5` (`2bfcee02d3e11d24ecb7b79da9553599`). No unresolved design question remains.
- Added `run_am15_rule.py`: imports frozen C02 code, deterministic stratified 80/20 inner split, fit-side-only repair, per-fold checkpoint JSON writes, resumable CPU-tree then TFM arm passes, cached complete-unit skip, outer/inner losses and action choices. No fits were run.
- Added `analyze_am15_rule.py`: frozen-loss reproduction checks, fold/seed/table aggregation, fixed mean-loss oracle, exact HL intervals, Holm over two secondary contrasts, threshold lines, small-N summary and seeded table bootstrap. It reads frozen result JSON only when invoked for reproduction; none was opened in this build.
- Added synthetic/mocked tests under `tests/`. `py_compile` passed for both modules and the test module.
- Staging tests: `.venv/Scripts/python.exe -I -m pytest research/revamp/design/am15_staging/tests -q -p no:cacheprovider` � **20 passed, rc=0**.
- Frozen regression command (exact requested command): `.venv/Scripts/python.exe -I -m pytest analysis/revamp/main/tests -q` � **rc=1**, summary **244 passed, 96 errors, 29 warnings**. Errors arise from pytest attempting to enumerate the inaccessible default temp directory `C:\Users\Shlok\AppData\Local\Temp\pytest-of-Shlok`; earlier `.venv-ag` attempt had pytest missing. No frozen files were edited.
- The generated `ANALYSIS.md` and `analysis.json` are written by the analyzer when result units exist; they were not generated because no result units/fits are authorized in this build turn.
- Open questions: none. Operational limitation: the frozen regression suite cannot complete in this sandbox because its default pytest temp directory is inaccessible; the staging suite uses staging-local temporary directories.
- Model dependency probe: `.venv` imports `tabpfn`, `lightgbm`, and `xgboost`; `catboost` is absent. `.venv-ag`, `.venv-limix`, and `.venv-tabdpt` lack all four model packages. No alternate model-complete venv was found among workspace interpreters. This is an open runtime environment requirement for the future CatBoost A17 fit; it did not affect import-only tests and no fit was attempted.
- Clarification to the previous bullet: real fits were expressly prohibited for this build turn; this is why no result analysis files were produced.
- Final staging verification after analysis and test refinements: `.venv/Scripts/python.exe -I -m pytest research/revamp/design/am15_staging/tests -q` — **21 passed, rc=0**, with one workspace cache-permission warning. `py_compile` passed.
- Analysis also reports the prespecified frozen-min-tree versus A2 oracle sensitivity; no numerical analysis files were produced because no fit results exist for this staging build.

## Fix round 1 (2026-12-08)

The earlier Status/Open questions and old test counts above are historical snapshots; this appended fix round supersedes them. No unresolved plan decision was encountered. The binding plan hash was checked before edits: the last digest in `design/am15_staging/PLAN_HASHES.md5` is `2bfcee02d3e11d24ecb7b79da9553599`, matching the current `AM15_ANALYSIS_PLAN.md` MD5. Frozen `analysis/revamp/main/` was only imported/read.

### Audit item mapping

1. **B1 probe identity** — `run_am15_rule.py:121,143` translates the one-fold executor call to the exact frozen `seed*100+fold` probe draw for A2 and each tree executor. Regression: `tests/test_am15_rule.py:138` compares the fold-3 row draw to seed 703.
2. **B2 Part A table set** — `am15_flips.py:35` derives tier-A tables from frozen config minus UCI-304 (13 tables); the existing 11-table Part B set remains as planned. Regression: `tests/test_am15_flips.py:14` compares the set to config.
3. **B3 constant rows** — `am15_flips.py:54` retains zero-range rows when the configured floor is zero; such rows contribute denominator pairs and no flips. Regression: `tests/test_am15_flips.py:19`.
4. **B4 density sensitivity** — `am15_flips.py:109,229-238` applies a once-per-fold threshold to the saved base grid for density masking. Regression: `tests/test_am15_flips.py:27`.
5. **B5 A-3** — `am15_flips.py:134,314` reports table-level PFR/VPR values, exact HL 95% intervals, and explicit VPR-zero table lists by arm; zero-VPR values are omitted from the interval. Regression: `tests/test_am15_flips.py:37` covers the table conversion aggregation; `:81` covers zero denominator.
6. **B6 sensitivities** — `am15_flips.py:114,276-315` emits table-level DFR, PFR, and PFR/VPR for every base/marginal/density grid, threshold, and tolerance. Regression: `tests/test_am15_flips.py:37`.
7. **B7 raw scale** — `am15_flips.py:154-161` checks all stored regression curve values against the raw training-target range with 10% span allowance. Regression: `tests/test_am15_flips.py:115`.
8. **N8 CV locality assertions** — removed tautological index-range checks; `run_am15_rule.py:96-107` instruments frozen `search_cv` and asserts its actual X/y inputs equal inner-fit data. Regression: `tests/test_am15_rule.py:197`.
9. **N9 device state** — `run_am15_rule.py:271-275` refuses A2 on CPU; mixed A2/tree execution requires CUDA and reconfigures A2 at its call boundary. Regression: `tests/test_am15_rule.py:218`.
10. **N10 pilot writes real units** — `run_am15_rule.py:269-272` disables `--pilot` with an explanatory error. Regression: `tests/test_am15_rule.py:218`.
11. **N11 split seed** — `run_am15_rule.py:176` includes table, seed, and fold in the deterministic inner-split seed; the resumed arm pass uses the same formula at `:201`. Regression: `tests/test_am15_rule.py:175` exercises partial checkpoint completion with A2.
12. **N12 exclusions and live paths** — `am15_flips.py:183-208` excludes and lists non-binary classification; `analyze_am15_rule.py:119` lists tables with fewer than three passing seeds; dead `_fold_rule`/`select_rule` paths were removed, and `aggregate_table` is now used by inline headline aggregation (`am15_flips.py:90,258`). Regressions: `tests/test_am15_rule.py:156,166`; `tests/test_am15_flips.py:14,37`.
13. **N13 fewer than 3 seeds** — `analyze_am15_rule.py:119-123` records zero and partial passing-seed tables in exclusions. Regression: `tests/test_am15_rule.py:156`.
14. **N14 cost** — `run_am15_rule.py:143-169` still invokes the complete frozen A4/A6/A17 executor pair per fold; its wall-time estimate must use that full path. No real fit was run.
15. **N15 wording and stale log** — analyzer output says “cross-validated selection check” and “outer fold” (`analyze_am15_rule.py:186`); this log entry supersedes stale status/counts above. No wording claims outer-test-fold coverage of all rows.

### Verification

Exact requested command form, with a fresh staging-local basetemp and no `-I`: `C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe -m pytest research/revamp/design/am15_staging/tests -q -p no:cacheprovider --basetemp research/revamp/design/am15_staging/pytest-fix-round-<fresh-guid>` — 34 passed. Required full default `am15_flips.py --dry-run`: 78 arm units (13 tables x 3 seeds x 2 arms), 198 feature checks, 0 failures. No real fits, pilot, or Part A computation ran.

FIXED=15/15; TESTS=34/34; DRYRUN=78 units 0 failures.

## Fix round 2 (2026-12-08)

- The CLI now refuses any pass combining TFM arms A1/A2 with tree arms A4/A6/A17, with a clear separate-pass message specifying trees on CPU first and TFM on CUDA later.
- Immediately before the frozen outer TFM fit on each fold, configure the frozen seed/device setup using the requested TFM device. Inner TFM fits retain the same call-boundary setup.
- Regression coverage: mixed A1/tree and A2/tree passes are refused; TFM-only outer folds configure the requested device before each fit.
- Verification: `C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe -m pytest research/revamp/design/am15_staging/tests -q -p no:cacheprovider --basetemp research/revamp/design/am15_staging/.pt_fix2` � 37 passed.


## Fix 4 (2026-12-08)

- `am15_flips.py:90-136` now follows frozen `analysis/revamp/main/analyze_main.py:45-61` `table_vpr` handling: require at least one finite feature value per requested seed, average finite seed values per feature (skipping NaNs), drop all-NaN features, and median the remaining feature means. Primary exclusions list the missing seeds and frozen-rule reason; sensitivity aggregation uses the same seed and feature handling (`:139-175,359-380`).
- Empty PFR/VPR feature means now return NaN explicitly through `_mean_finite` (`am15_flips.py:176-179`); the output counts these features in `units.empty_conversion_features`, including sensitivity summaries (`:250,351,364`). Defined finite values are unchanged.
- Tests added: all-NaN feature alongside valid features, frozen-rule exclusion record, synthetic parity with frozen `table_vpr`, and sensitivity NaN handling (`tests/test_am15_flips.py:49,109-139`).
- Requested test command: `C:/Users/Shlok/envs/prp4-p07/Scripts/python.exe -m pytest research/revamp/design/am15_staging/tests -q -p no:cacheprovider --basetemp research/revamp/design/am15_staging/.pt_fix4` - **44 passed**. No real computation was run.
