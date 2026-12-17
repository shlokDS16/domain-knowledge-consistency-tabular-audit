# C-3 candidate eligibility list (NOT frozen, no draw made)

Date: 2026-12-10. Producer: data-steward (Sonnet). Evidence: E3 (OpenML JSON API metadata, cached in `research/revamp/design/c3_openml_cache.json`). No dataset file downloaded, no model output or per-table result opened.
Regenerate: `python -I analysis/revamp/c3_build_eligibility.py` (uses the cache; `--refresh` re-fetches). Output: `c3_eligibility_candidate.csv` (sorted by OpenML id, no ranking), `c3_eligibility_candidate_stats.json`.
CSV md5 at this run: `31e889403d472b2adc0142482a8a78e6`. The CSV carries the plan's columns (id, name, source, n, p, task, suite, removal_reason; blank = eligible) plus `classes`, `licence`, `est_raw_bytes_upper`.

## Counts at each step

| Step | Count | Note |
|---|---|---|
| Datasets in the three suites (TabArena-v0.1 study 457: 51; CC18 study 99: 72; CTR23 study 353: 35; no id overlap) | 158 | 110 clf, 48 reg |
| After structural filters (p <= 100, n >= 500, 2 to 10 classes for clf) | 133 | 23 clf and 2 reg removed (letter, vowel, texture; 22 wide tables) |
| After name de-duplication (pool) | 123 | Canonical equivalent 118 (clf 79, reg 39). 79 reproduces DATA_LANDSCAPE.md line 11; reg 41 EST minus 2 wide. The 5 extra rows are second copies of study/development tables, which are kept in the pool and removed below |
| Removed: study tables by id (30 study ids; 27 are in the suites; 42192, 196 and 982 are not, UCI-304 is not on OpenML) | -27 | |
| Removed: development tables by id | -11 | |
| Removed: same source as a study table | -6 | pc4, kc2, jm1 (46979), white_wine, QSAR_fish_toxicity (46954), wine_quality |
| Removed: same source as a development table | -5 | airfoil 46904, concrete 46917, credit-g 46918, diabetes 46921, houses 46934 |
| **Eligible** | **74** | 52 clf (26 binary, 26 multiclass), 22 reg; CC18 33, TabArena 26, CTR23 15 |

Plan EST was 65 eligible; the exact count is 74. Every row of the 158 carries one removal reason (filter, duplicate_of:<id>, study_table, development_table, same_source_as_...:<id>).

## Rules applied (source line in the plan)

1. Pool = union of TabArena-v0.1, CC18, CTR23 (CONF_PLAN_S36_DRAFT.md section 2.1, "Pool facts"; DATA_LANDSCAPE.md lines 54 to 57).
2. Filters p <= 100 (NumberOfFeatures - 1; the same as NumberOfFeatures <= 101, DATA_LANDSCAPE.md line 71), n >= 500, 2 to 10 classes for classification (section 2.1; section 2.0 "features at 100 (W0 rule)").
3. De-duplication by lowercase alphanumeric name (DATA_LANDSCAPE.md lines 11 and 71); the TabArena copy is kept ("TabArena first", line 121), else the lowest id.
4. Removal of the 31 study tables: 30 ids of `analysis/revamp/main/main_config.json` (tier A and B) plus UCI-304. AM-15, AM-16, AM-17 results file names contain no id outside this set (section 2.1, "Removals before the draw").
5. Removal of development tables 44957, 44959, 44977, 31, 37, 1067 (C02_HELDOUT_PLAN.md line 11) and 1487, 1489, 40983, 46941, 46963 (DATA_LANDSCAPE.md line 113).
6. Removal of "any other id of the same source" as a study or development table (section 2.1). Operational test, pairwise and not transitive: equal normalised name, equal non-empty `original_data_url`, the two explicit aliases of C02_HELDOUT_PLAN.md section 1.1 (houses = California 44977; wine_quality = red wine 44972), or both in the NASA MDP defect family.
7. Parity is not used (section 2.1).

## NEEDS-RULE and ambiguities

- NEEDS-RULE, licence: four eligible tables carry restrictive licences: 44987 socmob (non-commercial), 44993 health_insurance (GPL), 46930 hazelnut-spread (CC BY-SA), 46942 miami_housing (CC BY-NC-SA). The plan has no licence filter; they stay in the list and are flagged here (DATA_LANDSCAPE.md line 67 already flags three of them). Owner to rule before the freeze.
- NEEDS-RULE, task scope: the plan does not say whether multiclass classification is in scope. The study tables are binary or regression. 26 of the 52 eligible clf tables are multiclass (3 to 8 classes and 10). The list keeps them (the plan pool rule is 2 to 10 classes). Removing them would give eligible 48.
- Resolved, same-source definition: the plan gives no operational test. I used the pairwise test above. NASA family rule follows the precedent that dropped jm1 as a kc1 sibling (C02_HELDOUT_PLAN.md line 12); it removes pc4, kc2 and jm1 (both copies). A looser rule (shared generic URL, transitive) would wrongly merge mfeat-*, pendigits/optdigits and the analcatdata sets, so it was not used.
- Resolved, borderline kept: 15 breast-w (UCI Wisconsin original) against study 1510 wdbc (UCI Wisconsin diagnostic) are separate UCI entries; kept as distinct sources. Flag for the owner if "same source" is meant at repository-family level.
- Resolved, filters on regression: p <= 100 and n >= 500 were applied to regression as well (the plan states them for the classification pool); this removes 44965 (p 116) and 46953 (p 1024) only.
- Resolved, copy choice: TabArena copy preferred in every duplicate pair, also for regression (the plan says nothing). This choice changes which ids enter the later hash-based draw.
- n and p are raw OpenML qualities (before the loader's row de-duplication and the 3,000-row cap).

## Download size (eligible 74 tables)

OpenML metadata has no byte size. Upper bound = sum of n x (p + 1) x 8 bytes (uncompressed float64) = 186.7 MB; largest single table 28.2 MB. Calibration on the study tables already on disk (manifest bytes of parquet against the same formula, 30 OpenML study tables): ratio 0.153, so the expected parquet total is about 28 MB (EST). Both are far below the 5 GB approval line and the 40 GB project cap. No approval needed.

## Not done

No freeze, no draw, no ranking, no edit of the plan, paper, ledgers or freeze files. No dataset card or manifest row was written (nothing admitted).
