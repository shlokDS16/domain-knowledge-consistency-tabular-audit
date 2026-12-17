# C-3 candidate eligibility list v2 (pool extension; NOT frozen, no draw made)

Date: 2026-12-10. Producer: data-steward (Sonnet). Evidence: E3 (OpenML JSON API metadata for suites 271, 269, 293; PMLB `all_summary_stats.tsv` read as text, 32 KB). No dataset file downloaded, no model output or per-table result opened. Plan reference: CONF_PLAN_v2.md section 8 item 2 and section 6.10 (suite added before the freeze, chosen on provenance, outcome-free).
Regenerate: `python -I analysis/revamp/c3_build_eligibility.py --with-suite 271,269` (cache `c3_openml_cache.json` plus extra cache `c3_openml_cache_v2_extra.json`; `--refresh` re-fetches the extra part). Without the flag the original outputs are byte-identical (CSV md5 `31e889403d472b2adc0142482a8a78e6`, cache md5 `88c5e12c53a7178df0bce9983b833163`, unchanged).
Output: `c3_eligibility_candidate_v2.csv`, md5 `116706b6d6a8243f95e7299609013532` (same columns as v1; sorted by OpenML id, no ranking; the `suite` column now also lists the AMLB suite for ids found there) and `c3_eligibility_candidate_v2_stats.json`.

## Recommended rule (to freeze verbatim)

**Rule A1.** Add the two OpenML AutoML Benchmark suites, study 271 ("AutoML Benchmark All Classification", 71 tasks) and study 269 ("AutoML Benchmark Regression", 33 tasks), to the pool as additional suites after TabArena-v0.1, OpenML-CC18 and OpenML-CTR23. Apply the identical v1 steps and constants: p <= 100, n >= 500, 2 to 10 classes for classification; de-duplication by lowercase alphanumeric name with preference order TabArena-v0.1, then CC18/CTR23, then AMLB (lowest id within a tier); removal of the study ids, development ids, and same-source tables (pairwise name, non-empty original_data_url, explicit aliases, NASA family). Scope filter after that: binary classification (NumberOfClasses = 2) plus regression. No other change; no ordering except by id.

Both suites are needed: 271 alone gives 60 in-scope tables, 269 alone gives 63, together 75.

## Counts (rule A1)

| Quantity | v1 pool | v2 pool (A1) |
|---|---|---|
| Datasets in suites (ids) | 158 | 230 (+72: 271 has 71 tasks, 269 has 33; 32 ids already in v1 suites) |
| After structural filters | 133 | 174 |
| After name de-duplication | 123 | 159 |
| Study / development tables removed by id | 27 / 11 | 27 / 11 (no new ids) |
| Same-source removals | 11 | 14 (AMLB copies such as 1049 pc4, 4541 Diabetes130US, 42688 Brazilian_houses, 42726 abalone are removed here; one of these may replace a v1 copy of the same name) |
| Eligible, all tasks (2 to 10 classes + regression) | 74 | 107 (70 clf, 37 reg) |
| **Eligible, binary + regression** | **48** (26 + 22) | **75** (38 binary + 37 reg) |
| Expected K at 25 % sign yield | 12 | 18.75 |

New in-scope tables from AMLB: 27 (12 binary, 15 regression): 201 pol, 216 elevators, 531 boston, 546 sensory, 550 quake, 574 house_16H, 1169 airlines, 4549 Buzzinsocialmedia_Twitter, 40900 Satellite, 40981 Australian, 41146 sylvine, 41147 albert, 41150 MiniBooNE, 41156 ada, 41162 kick, 41540 black_friday, 42563 house_prices_nominal, 42705 Yolanda, 42724 OnlineNewsPopularity, 42727 colleges, 42728 Airlines_DepDelay_10M, 42729 nyc-taxi-green-dec-2016, 42731 house_sales, 42732 sf-police-incidents, 42733 Click_prediction_small, 42742 porto-seguro, 42769 Higgs. All 48 v1 in-scope tables remain eligible (v1 eligible is a subset of v2).

## Candidate suites compared (all with the same filters, scope binary + regression)

| Suite | Tables | In-scope eligible after filters, de-dup, study/dev/same-source (new vs v1 pool) | Pool binary + reg | Provenance |
|---|---|---|---|---|
| OpenML-CC18 (99) | 72 | 0 new (already in v1) | 48 | already used |
| AMLB 271 alone | 71 tasks | +12 binary | 60 | OK |
| AMLB 269 alone | 33 tasks | +15 reg | 63 | OK |
| **AMLB 271 + 269 (A1)** | 104 tasks | +27 | **75** | curated named suites, fixed study ids, 16 of 27 new have an original_data_url |
| AMLB training datasets (293) | 208 tasks | +79 (all 293 alone; checked) | 127 | 68 of 79 new have no original_data_url (same-source test blind), generic "Public" licence, not curated; not recommended |
| Grinsztajn (OpenML studies 297 to 299 and siblings) | not counted | not evaluated: statistician notes it mostly duplicates study tables | n/a | not evaluated |
| PMLB (450 datasets, summary TSV) | 450 | 187 reg + 51 binary after n/p filters, but about 119 of the regression tables are synthetic (fri_, feynman) and the TSV has no licence or source URL, so same-source and licence checks cannot be run; only 8 name overlaps with the pool detectable | n/a | not recommended |

## Licence (the 75 in-scope pool tables; new 27 in brackets)

Public 38 (20 new), CC BY 4.0 15, CC0 variants 9 (5 new), Public Domain 3, MIT 2, DbCL 2, GPL-1 1 (new), NA 1 (new), GPL (>= 2) 1, CC BY-SA 1, CC BY-NC-SA 1, non-commercial scholarly 1. The two restrictive new entries: one GPL-1 table and one with licence "NA" (owner to rule alongside the four v1 flags; the plan has no licence filter). Counts for the 75 sum from the CSV `licence` column; "Public" is OpenML's free-text and not a licence in itself.

## Size

Upper bound (n x (p+1) x 8 bytes): in-scope v2 pool 2.81 GB, of which the 27 new tables 2.68 GB; expected parquet about 15 % of that (v1 calibration 0.153), about 0.4 GB. Largest new tables: 42728 Airlines_DepDelay_10M 800 MB, 4549 364 MB, 42705 323 MB, 42742 276 MB, 41147 269 MB. All below the 5 GB approval line; every table is read at the loader's 3,000-row cap, so a streamed or capped read is available if the owner wants the three biggest left out (that would be a new, non-outcome rule and needs its own entry).

## Provenance problems and flags (owner to rule; none applied)

- Eleven new in-scope tables have no original_data_url on OpenML (pol, elevators, boston, sensory, quake, Buzzinsocialmedia_Twitter, albert, ada, black_friday, OnlineNewsPopularity, Higgs), so the same-source test can match them only by name or alias. Near-source candidates that the test cannot see: house_16H (US-census derived, cf. development table 44977 California housing), house_sales (King County) and house_prices_nominal (Ames) against the housing tables in the pool. Kept; flagged.
- 531 boston has a known ethical-use problem (withdrawn from scikit-learn); the plan has no such filter. Flagged for the owner.
- Dedupe preference changes which ids enter the hash-based draw: AMLB copies lose to the TabArena and CC18/CTR23 copies (nine AMLB tasks dropped as duplicates, for example wine_quality, space_ga, socmob, bank-marketing, churn, diamonds).
- PMLB mapping to OpenML ids was not attempted.
