# AM-16 implementation log

- Binding plan hash checked before work: `2347b54b9a36a75c1ae30f146fa7d503`, matching `PLAN_HASH.md5`.
- Implemented only `analysis/revamp/main/analyze_am16.py`, `analysis/revamp/main/tests/test_am16.py`, and this log.
- The script imports `table_vpr` and `load_rows` from `analysis/revamp/main/analyze_main.py` (table aggregation at line 45; result JSON loader at lines 26–31), `hodges_lehmann` and `hl_interval` from `stats_exact.py`, and `price` from `endpoints.py`. The paper's price is `loss(repaired) / loss(base) - 1` (`analysis/revamp/main/endpoints.py:82`), applied to A13 repair loss against A13 base loss.
- Self-check (a) uses the signed H1 A1 rows in `runs/C02-am11-overlay/results/` and recomputes with the H1 `table_vpr` rule; check (b) checks A13 seed-feature coverage against A1. `analyze_main.py:384-389` defines H1 as the A1 result rows aggregated by `table_vpr`; the corresponding H1 rule and source index are `paper/c02_kbs/SOURCES.md:74`. A table missing from both recomputations is treated as missing on both sides.
- `--dry-run` hashes and lists the 30 specified inputs, checks (a)/(b), and exits before any A13 estimand or output files are produced. Normal execution writes `am16.json`, `AM16.md`, and `am16_figure.csv` under the requested output directory.
- G-1 threshold count is strict (`> .05`); G-2 uses the `1e-12` tie tolerance without an interval; reading selection uses the plan's `r >= .8`, `.5 <= r < .8`, and `r < .5` boundaries. Missing seeds/features cause `table_vpr` to drop the table. NaN loss exclusion is isolated to G-4.
- Validation: synthetic-only pytest and `--dry-run` are intended. The real computation was not run.

## Fix 1 (PRP4-C02, S32 freeze audit)

- Replaced the overlay-derived self-check reference with `runs/C02-fig-h1-per-table/per_table.csv`, filtered to `model == "TabPFN-3.5"` and the `rate` column. The comparison uses the plan's `5e-7` tolerance, reports maximum absolute difference, and fails if any non-allowlisted AM-16 table is absent from either side. The hashed script allowlist records UCI-304's missing signed H1 value and missing A1 seeds 0 and 1.
- G-2 is restricted to tables with signed H1 values and records `n2` separately from G-1's `n`; G-4 uses `endpoints.py:82` on seed-mean losses (ratio of means), as pinned by the amended plan.
- Added real `self_checks` failure cases for a missing reference table and a `1e-6` mismatch, the UCI-304 allowlist case, an `analyze`-level NaN loss exclusion assertion, and numeric G-1/G-2 counts through `analyze`.
- Working test command: `python -m pytest analysis/revamp/main/tests/test_am16.py -q`. `python -I -m pytest` fails here because pytest is not available on that isolated interpreter path.
- Validation scope: synthetic tests and `--dry-run` only; the real computation was not run.

## Fix 2 (PRP4-C02, AM-16 post-result deviation)

- Removed the extra all-feature/all-seed finite-cell eligibility filter. The old stricter rule was `analysis/revamp/main/analyze_am16.py:79-82` (pre-fix line numbers); it could drop a table even when H1's `table_vpr` returned a value. `table_values` now returns `AM.table_vpr(df, arm, TABLES)` directly (`analysis/revamp/main/analyze_am16.py:70-72`), so evaluability for G-1, G-2 and G-3 follows that function's per-arm output exactly.
- Added a regression test with one NaN feature-seed VPR cell and verified the table remains evaluable when `table_vpr` aggregates it (`analysis/revamp/main/tests/test_am16.py`).
- Validation: the requested pytest command and `--dry-run` only; the real computation was not run.
