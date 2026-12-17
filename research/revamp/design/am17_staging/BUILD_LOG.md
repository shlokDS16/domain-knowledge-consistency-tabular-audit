# AM-17 build log

Plan hash verification passed before implementation: actual MD5 and `PLAN_HASH.md5` both were `a1495f80d30842436002ff81b80b32ea`.

## Implementation notes

- `analysis/revamp/main/analyze_am17.py:15-16` defines the plan's fixed 14-table tuple and the four rerun tables. `:21`, `:28-48`, and `:50-78` pass that tuple to `analyze_main.table_vpr`, and mirror the AM-16 self-check/estimand flow for this set. `analyze_am16.py` is unchanged.
- `analysis/revamp/main/analyze_am17.py:11,22-26` imports `sign_counts` and `signed_h1_reference` from AM-16. AM-16's parser filters to its hard-coded 10-table tuple, so the wrapper uses that imported parser for those tables and extends its same CSV field/model parsing for only the four added IDs.
- `analysis/revamp/main/analyze_am17.py:10,12-13` imports `analyze_main` and `table_vpr`/`load_rows`, `endpoints.price`, and `stats_exact.hodges_lehmann`/`hl_interval`; none of those calculations are reimplemented.
- `analysis/revamp/main/analyze_am17.py:80-116` implements provenance checks (c), (d), and freeze verification. The 30 AM-16 source hashes are compared against `am16.json`; completed rerun units check device/item, exact floor equality and floor-file identity; AM-17 run-meta hashes are matched to AM-11; freeze verification is subprocess-based.
- The loader in `:130-157` takes AM-16 A13-family rows only for the original ten tables, AM-17 rows for the four reruns, AM-11 overlay rows for A1 self-check, and the four old C02-main A13 sets for G-5. It records hashes for these present inputs. Partial rerun tables remain not evaluable through `table_vpr`; tables with no rerun unit file are listed as `not run (cost)`.
- Dry-run prints available input hashes and performs only checks (a), (c), and (d); it does not compute rerun-table A13 VPR or write outputs. Real-analysis execution was not run, per instruction.
- Tests in `analysis/revamp/main/tests/test_am17.py` use hand-built rows only. They cover the table set, incomplete/not-run behavior, check failures, integer band boundaries, G-2 tie tolerance, G-5 crossing names, and NaN loss exclusion from G-4.

## Verification

Command: `python -m pytest analysis/revamp/main/tests/test_am17.py analysis/revamp/main/tests/test_am16.py -q`

Result: **28 passed** in 2.12 seconds. Pytest emitted a cache-path warning (Windows `WinError 183` on `.pytest_cache`); no test failures. No real analysis was run.

## Controller fix (PRP4-S35, before freeze; plan v2.1 check (c))
- Codex built from plan v2 (a1495f80); plan v2.1 (78c16b62) adds path normalisation in (c), cost wording, preflight.
- Found on review: check (c) passed vacuously (hash keys were Windows backslash paths on both sides and the lookup used forward
  slashes, so None == None). Fixed: `norm_keys` normalises both sides; hashes keyed by `as_posix()`; a missing key on either side
  now fails. New test `test_check_c_normalises_paths_and_fails_on_missing`. Tests: 29 passed (test_am17 + test_am16).
- Dry-run on the real inputs (no AM-17 unit exists): checks (a) PASS (max |diff| 4.33e-7 < 5e-7), (c) PASS on 30 files,
  (d) freeze --verify exit 0. Nothing written under runs/.
