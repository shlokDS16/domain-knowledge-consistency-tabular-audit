# C-3 final eligibility list (NOT frozen, no draw made)

Date 2026-12-10. Producer: data-steward (Sonnet). Metadata only: OpenML JSON API (cached), data/manifest.jsonl, file names and config id lists under runs/. No dataset downloaded, no model result opened.

Regenerate: `python -I analysis/revamp/c3_build_eligibility.py --c3-final` (implies `--with-suite 271,269`). Caches: `c3_openml_cache.json`, `c3_openml_cache_v2_extra.json`, `c3_openml_cache_final_extra.json`. v1 and v2 outputs unchanged (v1 CSV md5 31e889403d472b2adc0142482a8a78e6, v2 CSV md5 116706b6d6a8243f95e7299609013532).

Output: `c3_eligibility_final.csv`, md5 `f7611a11ca3de1e5254b44902c8e0f79` (file `c3_eligibility_final.csv.md5`), stats `c3_eligibility_final_stats.json`. Sorted by OpenML id, no ranking.

## Rules (verbatim, to freeze)

**Red-team rule (REDTEAM_C3_v2.md finding 2, exact wording):** "any OpenML id present in `data/manifest.jsonl`, in any `runs/*/config.json` or `contexts_index.csv`, or in any earlier project ledger", executed by script at list-writing time and listed in the removal column (`previously_used_by_project`). Extended by the controller to every same-source or alias duplicate of such an id (name, non-empty original_data_url, explicit alias), whatever the role. Implementation reads: manifest `openml_id`; dataset-id lists in `runs/*/config*.json`; `dataset_id` in `runs/*/contexts_index.csv`; runs file names (`<id>__...`, `dataset_<id>`). Ledgers were not scanned (not in the controller brief; the manifest and runs already cover every id found by the red-team).

Controller rules: (1) exclude OpenML 531 and any table whose OpenML description flags ethical-use concerns (regex below); (2) exclude tables whose licence is missing, NA or unknown; keep public, CC (incl. NC/SA), GPL, MIT, DbCL; no data are redistributed, only ids and derived results; (3) rule A1 (suites 271 and 269; preference TabArena > CC18/CTR23 > AMLB > lowest id; binary + regression); (4) near-source clusters: keep the table first in precedence order, drop the rest, logged.

Constants in the script:
```python
EXCLUDE_IDS_ETHICS = {531: "controller rule: OpenML 531 (boston) excluded by id"}
ETHICS_RE = r"ethic|racis[mt]|\bmoral"        # searched in the OpenML description text (reviewed: broader tokens only matched "discriminate", a column file name "racial.dat" and "sensitivity analysis")
LICENCE_UNKNOWN = {"", "na", "n/a", "none", "unknown", "?"}
GENERIC_URLS = {"dcc.fc.up.pt/~ltorgo/regression/datasets.html", "automl.chalearn.org/data",
                "madm.eu/downloads"}
NEAR_ALIAS = [
    (42731, 44989, "house_sales = kings_county (same Kaggle King County table)"),
    (29, 40981, "credit-approval and statlog Australian credit (same UCI credit-approval family)"),
HOUSING_FAMILY = [574, 42563, 42731, 44989, 46942]
```

Near-source test (S6) and used-id same-source test (S2): equal normalised name, or equal non-empty original_data_url unless the URL is in GENERIC_URLS (index pages covering unrelated tables), or an explicit alias (NEAR_ALIAS, ALIAS) or both in HOUSING_FAMILY. S6 is greedy in precedence order and not transitive: a dropped table drops nothing.

## Counts at every step

| Step | in | removed | out |
|---|---|---|---|
| S0 v2 eligible, scope binary classification + regression | 107 | 32 | 75 |
| S1 previously_used_by_project (id in data/manifest.jsonl, runs/*/config*.json, contexts_index.csv or runs file names) | 75 | 15 | 60 |
| S2 same source or alias as a previously used id | 60 | 5 | 55 |
| S3 OpenML 531 (boston) excluded by id | 55 | 1 | 54 |
| S4 ethical-use concern in the OpenML description (regex 'ethic|racis[mt]|\\bmoral') | 54 | 0 | 54 |
| S5 licence missing / NA / unknown | 54 | 1 | 53 |
| S6 near-source cluster inside the pool (keep best precedence; greedy, not transitive) | 53 | 2 | 51 |

Final pool: **51** (37 binary, 14 regression). Expected K at 25 % yield: 12.75. Upper-bound raw size 2.73 GB (rows x columns x 8 bytes; Airlines_DepDelay_10M alone 0.8 GB; the project cap is 40 GB, nothing downloaded).

Previously used ids found: 56 (manifest, runs config, contexts_index, file names).

## Every exclusion after the v1/v2 filters (steps S0 to S6)

| id | name | reason |
|---|---|---|
| 11 | balance-scale | scope:multiclass |
| 14 | mfeat-fourier | scope:multiclass |
| 16 | mfeat-karhunen | scope:multiclass |
| 18 | mfeat-morphological | scope:multiclass |
| 22 | mfeat-zernike | scope:multiclass |
| 23 | cmc | scope:multiclass |
| 28 | optdigits | scope:multiclass |
| 32 | pendigits | scope:multiclass |
| 54 | vehicle | scope:multiclass |
| 181 | yeast | scope:multiclass |
| 182 | satimage | scope:multiclass |
| 188 | eucalyptus | scope:multiclass |
| 458 | analcatdata_authorship | scope:multiclass |
| 469 | analcatdata_dmft | scope:multiclass |
| 531 | boston | controller_excluded:controller rule: OpenML 531 (boston) excluded by id |
| 1475 | first-order-theorem-proving | scope:multiclass |
| 1497 | wall-robot-navigation | scope:multiclass |
| 1596 | covertype | scope:multiclass |
| 4538 | GesturePhaseSegmentationProcessed | scope:multiclass |
| 40498 | wine-quality-white | scope:multiclass |
| 40668 | connect-4 | scope:multiclass |
| 40685 | shuttle | scope:multiclass |
| 40966 | MiceProtein | scope:multiclass |
| 40975 | car | scope:multiclass |
| 40981 | Australian | near_source_of:29 |
| 40982 | steel-plates-fault | scope:multiclass |
| 40984 | segment | scope:multiclass |
| 41021 | Moneyball | previously_used_by_project:runs_config+runs_contexts_index |
| 41027 | jungle_chess_2pcs_raw_endgame_complete | scope:multiclass |
| 41168 | jannis | scope:multiclass |
| 42563 | house_prices_nominal | near_source_of:574 |
| 42727 | colleges | licence_unknown:NA |
| 42731 | house_sales | same_source_as_previously_used:44989 |
| 42734 | okcupid-stem | scope:multiclass |
| 44958 | auction_verification | previously_used_by_project:runs_config+runs_contexts_index |
| 44969 | naval_propulsion_plant | previously_used_by_project:runs_config+runs_contexts_index |
| 44973 | grid_stability | previously_used_by_project:runs_config+runs_contexts_index |
| 44975 | wave_energy | previously_used_by_project:runs_config+runs_contexts_index |
| 44976 | sarcos | previously_used_by_project:runs_config+runs_contexts_index |
| 44978 | cpu_activity | previously_used_by_project:runs_config+runs_contexts_index |
| 44980 | kin8nm | previously_used_by_project:runs_config+runs_contexts_index |
| 44981 | pumadyn32nh | previously_used_by_project:runs_config+runs_contexts_index |
| 44989 | kings_county | previously_used_by_project:runs_config+runs_contexts_index |
| 44993 | health_insurance | previously_used_by_project:runs_config+runs_contexts_index |
| 45402 | space_ga | previously_used_by_project:runs_config+runs_contexts_index |
| 46906 | anneal | scope:multiclass |
| 46907 | Another-Dataset-on-used-Fiat-500 | previously_used_by_project:runs_config+runs_contexts_index |
| 46923 | diamonds | same_source_as_previously_used:44979 |
| 46928 | Food_Delivery_Time | previously_used_by_project:runs_config+runs_contexts_index |
| 46931 | healthcare_insurance_expenses | previously_used_by_project:runs_config+runs_contexts_index |
| 46942 | miami_housing | same_source_as_previously_used:44983 |
| 46949 | physiochemical_protein | same_source_as_previously_used:44963 |
| 46955 | SDSS17 | scope:multiclass |
| 46958 | splice | scope:multiclass |
| 46960 | students_dropout_and_academic_success | scope:multiclass |
| 46961 | superconductivity | same_source_as_previously_used:44964 |

## Final pool

| id | name | task | n | p | licence |
|---|---|---|---|---|---|
| 3 | kr-vs-kp | clf | 3196 | 36 | Public |
| 15 | breast-w | clf | 699 | 9 | Public |
| 29 | credit-approval | clf | 690 | 15 | Public |
| 50 | tic-tac-toe | clf | 958 | 9 | Public |
| 151 | electricity | clf | 45312 | 8 | Public |
| 201 | pol | reg | 15000 | 48 | Public |
| 216 | elevators | reg | 16599 | 18 | Public |
| 546 | sensory | reg | 576 | 11 | Public |
| 550 | quake | reg | 2178 | 3 | Public |
| 574 | house_16H | reg | 22784 | 16 | Public |
| 1169 | airlines | clf | 539383 | 7 | Public |
| 1462 | banknote-authentication | clf | 1372 | 4 | Public |
| 4534 | PhishingWebsites | clf | 11055 | 30 | Public |
| 4549 | Buzzinsocialmedia_Twitter | reg | 583250 | 77 | Public |
| 6332 | cylinder-bands | clf | 540 | 39 | Public |
| 23381 | dresses-sales | clf | 500 | 12 | Public |
| 23517 | numerai28.6 | clf | 96320 | 21 | Public |
| 40900 | Satellite | clf | 5100 | 36 | Public |
| 40994 | climate-model-simulation-crashes | clf | 540 | 20 | Public |
| 41146 | sylvine | clf | 5124 | 20 | Public |
| 41147 | albert | clf | 425240 | 78 | Public |
| 41150 | MiniBooNE | clf | 130064 | 50 | CC0 |
| 41156 | ada | clf | 4147 | 48 | Public |
| 41162 | kick | clf | 72983 | 32 | CC0 |
| 41540 | black_friday | reg | 166821 | 9 | GPL-1 |
| 42705 | Yolanda | reg | 400000 | 100 | Public |
| 42724 | OnlineNewsPopularity | reg | 39644 | 59 | Public |
| 42728 | Airlines_DepDelay_10M | reg | 10000000 | 9 | CC0 |
| 42729 | nyc-taxi-green-dec-2016 | reg | 581835 | 18 | Public |
| 42732 | sf-police-incidents | clf | 2215023 | 8 | CC0 |
| 42733 | Click_prediction_small | clf | 39948 | 11 | Public |
| 42742 | porto-seguro | clf | 595212 | 57 | Public |
| 42769 | Higgs | clf | 1000000 | 28 | Public |
| 44966 | solar_flare | reg | 1066 | 10 | CC BY 4.0 |
| 44967 | student_performance_por | reg | 649 | 30 | CC BY 4.0 |
| 44987 | socmob | reg | 1156 | 5 | Non-commercial scholarly and teaching purposes. |
| 46905 | Amazon_employee_access | clf | 32769 | 9 | Public Domain |
| 46910 | bank-marketing | clf | 45211 | 13 | CC BY 4.0 |
| 46911 | Bank_Customer_Churn | clf | 10000 | 10 | Public |
| 46913 | blood-transfusion-service-center | clf | 748 | 4 | CC BY 4.0 |
| 46915 | churn | clf | 5000 | 19 | MIT License |
| 46916 | coil2000_insurance_policies | clf | 9822 | 85 | CC BY 4.0 |
| 46924 | E-CommereShippingData | clf | 10999 | 10 | Public Domain |
| 46927 | Fitness_Club | clf | 1500 | 6 | Public Domain |
| 46930 | hazelnut-spread-contaminant-detection | clf | 2400 | 30 | CC BY-SA |
| 46935 | HR_Analytics_Job_Change_of_Data_Scientists | clf | 19158 | 12 | CC0: Public Domain |
| 46937 | in_vehicle_coupon_recommendation | clf | 12684 | 24 | CC BY 4.0 |
| 46938 | Is-this-a-good-customer | clf | 1723 | 13 | CC0: Public Domain |
| 46947 | online_shoppers_intention | clf | 12330 | 17 | CC BY 4.0 |
| 46952 | qsar-biodeg | clf | 1054 | 41 | CC BY 4.0 |
| 46969 | NATICUSdroid | clf | 7491 | 86 | CC BY 4.0 |

## Open issues
- Regression falls to 14; binary 37. Signable yield on the 13 non-obviously-documented tables may be below 25 % (red-team finding 12).
- Kept restricted licences: 44987 socmob (non-commercial), 41540 black_friday (GPL-1), 46930 hazelnut (CC BY-SA); a data deposit must exclude them.
- GENERIC_URLS exemption keeps 574 house_16H and 42705 Yolanda that a plain URL test would drop; controller to confirm.
- Ethics regex found no hit in the 54 descriptions; broader tokens were reviewed by eye (only false positives). Boston is excluded by id.
- Ledgers were not scanned for ids.
- Large tables: 42728 (10M rows), 42732 (2.2M) need subsetting under the cost cap.
