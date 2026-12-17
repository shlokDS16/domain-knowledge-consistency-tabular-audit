# Regression dataset suite for the in-context degrees-of-freedom study (data-steward, 2026-10-16)

Evidence level E3 for metadata (OpenML REST API read 2026-10-16, files inspected at the versions below) and E4 for the profile numbers (computed here by `analysis/fm_survey/profile_datasets.py`, `build_dataset_list.py`).

## Provenance and selection

- Source suites (verified by API): **OpenML-CTR23 = study 353**, 35 regression tasks (Fischer et al. 2023, AutoML Conference workshop); **TabArena-v0.1 = study 457**, 51 tasks of which 13 are `Supervised Regression`. Another successor suite, BeyondArena (142 datasets, HF `TabArena/BeyondArena`), is named in the TabArena README and was not examined.
- Raw API responses: `data/raw/openml_meta/study_353.json`, `study_457.json` (fetched with `analysis/fm_survey/openml_meta.py`).
- Rule: n >= 1000 (after counting rows with a non-missing target), d <= 100 after one-hot of categoricals with <= 20 levels (higher-cardinality ones counted as one ordinal column), explicit licence preferred. Excluded from CTR23: cars (n=804), energy_efficiency (768), forest_fires (517), geographical_origin_of_music (d=117, n=1059), QSAR_fish_toxicity (908), student_performance_por (649), socmob (licence: 'Non-commercial scholarly and teaching purposes'; kept out to keep licences simple, n=1156), solar_flare (716 of 1066 rows are exact duplicates, 8 distinct target values). TabArena regression datasets that appear to duplicate a CTR23 dataset (same name or same source and row count: airfoil, concrete, diamonds, houses/california, miami, physiochemical_protein, superconductivity, QSAR fish; wine_quality is red+white merged, inference from row counts 6497 = 1599+4898) are represented by their CTR23 version only; QSAR-TID-11 excluded (d=1025). Three TabArena-only datasets added: Fiat-500, Food_Delivery_Time, healthcare_insurance_expenses.
- Result: **30 datasets**, n from 1030 to 72000, d_onehot up to 81. Licences: 21 explicit (CC BY / CC0 / MIT / DbCL / GPL), 9 'Public' only (classic benchmark data whose OpenML licence field is just 'Public').
- Files: `data/raw/openml/dataset_<id>.pq` (OpenML parquet, 56 MB in total), each with a SHA-256 row in `data/manifest.jsonl`. Machine-readable list: `data/processed/dataset_list.csv` (columns id, name, n, d_num, d_cat, target, licence, size_mb, source_url first, plus extras). `d_num`/`d_cat` exclude the target and the OpenML ignore attributes.
- OpenML `NumberOfFeatures` includes the target; the numbers here do not. Our counts differ from OpenML's for datasets with ignore attributes.

## HELD-OUT confirmation set (never to be used for any development decision)

Drawn on 2026-10-16 with `numpy.random.RandomState(20261016).choice(eligible, 8, replace=False)`, `eligible` = the sorted OpenML data ids of the list minus the three datasets already used in the pilot (`runs/pilot-df-2026-10-16`: california_housing 44977, concrete 44959, airfoil 44957; they are tagged `DEV_PILOT_USED` because development decisions were already made on them). The full draw record is `data/processed/heldout_draw.json`.

| id | name | n | d_onehot |
|---|---|---|---|
| 44956 | abalone | 4177 | 10 |
| 44958 | auction_verification | 2043 | 16 |
| 44971 | white_wine | 4898 | 11 |
| 44973 | grid_stability | 10000 | 12 |
| 44974 | video_transcoding | 68784 | 24 |
| 44983 | miami_housing | 13932 | 15 |
| 45012 | fifa | 19178 | 28 |
| 46907 | Another-Dataset-on-used-Fiat-500 | 1538 | 9 |

Rules for the held-out set: no model selection, hyperparameter, estimator choice, noise level, or any figure design may be based on these eight; they are run once, at the end, with the frozen protocol. Do not even plot their raw data during development. Any exploratory look must be logged in the ledger as a breach.

## Admission checks (per dataset)

Checks run: duplicates (exact (X,y) rows), missing values, constant columns, infinities (none found in any file), target distinctness and skew, high-cardinality categoricals, leaky ignore attributes. Split integrity: no splits are created here; the rule for the lab engineer is: (1) drop exact-duplicate (X,y) rows, (2) shuffle with a seed recorded in the run, (3) draw the test split first (it must never overlap any context draw), (4) subsample contexts of 128-2048 from the remaining pool. Overlap between datasets: none found among the 30 (red_wine and white_wine are the two halves of one source and are disjoint files; keep both in the same split role if the held-out draw is ever redone).

## Cards

### Moneyball (OpenML data id 41021, v2) [DEV]

- Source: https://www.openml.org/search?type=data&id=41021 ; task 361616 (CTR23(353)); original: not given in OpenML
- Licence (OpenML field): Public ; size on disk 0.028 MB ; SHA-256 `f7bc09cd985081f20386c06bd148cb53f4c6bcaee6a9fca02f9cb7f92f5e6ba6`
- Question answered: in-context fit of tabular foundation models on a real regression target `RS`; n=1232 (1232 unique (X,y)), numeric features 8, categorical 6 (d after one-hot 34).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 20.9 % of feature cells missing; categoricals with more than 20 levels (ordinal-code, do not one-hot): Team=39; OpenML licence field is 'Public' only; no explicit licence text found in OpenML metadata

### abalone (OpenML data id 44956, v15) [HELD_OUT_CONFIRMATION]

- Source: https://www.openml.org/search?type=data&id=44956 ; task 361234 (CTR23(353)); original: https://archive.ics.uci.edu/ml/datasets/abalone
- Licence (OpenML field): CC BY 4.0 ; size on disk 0.071 MB ; SHA-256 `fdc6dae726ca82b9e72c882886fc003e7de5d5dc595afc7ca8e7078d633a2fac`
- Question answered: in-context fit of tabular foundation models on a real regression target `rings`; n=4177 (4177 unique (X,y)), numeric features 7, categorical 1 (d after one-hot 10).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: discrete target (28 distinct values)

### airfoil_self_noise (OpenML data id 44957, v8) [DEV_PILOT_USED]

- Source: https://www.openml.org/search?type=data&id=44957 ; task 361235 (CTR23(353)); original: https://archive.ics.uci.edu/ml/datasets/airfoil+self-noise
- Licence (OpenML field): CC BY 4.0 ; size on disk 0.017 MB ; SHA-256 `20ce7442ec184bc13802cdbefc43cc9a5a8cec0e5fb039dd6ea28a3789ce255d`
- Question answered: in-context fit of tabular foundation models on a real regression target `sound_pressure`; n=1503 (1503 unique (X,y)), numeric features 5, categorical 0 (d after one-hot 5).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: none

### auction_verification (OpenML data id 44958, v7) [HELD_OUT_CONFIRMATION]

- Source: https://www.openml.org/search?type=data&id=44958 ; task 361236 (CTR23(353)); original: https://archive-beta.ics.uci.edu/ml/datasets/auction+verification
- Licence (OpenML field): CC BY 4.0 ; size on disk 0.024 MB ; SHA-256 `aa9699ec108717ef89584f2533048ba957626bb5d1416dfe5b61f68214559150`
- Question answered: in-context fit of tabular foundation models on a real regression target `verification.time`; n=2043 (2043 unique (X,y)), numeric features 5, categorical 2 (d after one-hot 16).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: OpenML ignore_attribute dropped (leaky/alternative target): verification.result

### concrete_compressive_strength (OpenML data id 44959, v7) [DEV_PILOT_USED]

- Source: https://www.openml.org/search?type=data&id=44959 ; task 361237 (CTR23(353)); original: https://archive.ics.uci.edu/ml/datasets/concrete+compressive+strength
- Licence (OpenML field): CC BY 4.0 ; size on disk 0.029 MB ; SHA-256 `ab13da392e5f9e2723bca35c3a835246d08cf6592b6cef71c3eba99a51386c91`
- Question answered: in-context fit of tabular foundation models on a real regression target `strength`; n=1030 (1005 unique (X,y)), numeric features 8, categorical 0 (d after one-hot 8).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 25 exact-duplicate (X,y) rows (2.4 %): drop before splitting, else context/test leakage

### physiochemical_protein (OpenML data id 44963, v7) [DEV]

- Source: https://www.openml.org/search?type=data&id=44963 ; task 361241 (CTR23(353)); original: https://archive.ics.uci.edu/ml/datasets/Physicochemical+Properties+of+Protein+Tertiary+Structure
- Licence (OpenML field): CC BY 4.0 ; size on disk 2.745 MB ; SHA-256 `8dec019ca95e818d0ba232a8a56da3e80e97df6d1e92984e8671ea18b3d8adee`
- Question answered: in-context fit of tabular foundation models on a real regression target `RMSD`; n=45730 (44019 unique (X,y)), numeric features 9, categorical 0 (d after one-hot 9).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 1711 exact-duplicate (X,y) rows (3.7 %): drop before splitting, else context/test leakage

### superconductivity (OpenML data id 44964, v7) [DEV]

- Source: https://www.openml.org/search?type=data&id=44964 ; task 361242 (CTR23(353)); original: https://archive.ics.uci.edu/ml/datasets/superconductivty+data
- Licence (OpenML field): CC BY 4.0 ; size on disk 7.086 MB ; SHA-256 `4b49f014079c0a7d9aa8d26cc1d483b788d82efdfc31e5532f5333c6a6c34058`
- Question answered: in-context fit of tabular foundation models on a real regression target `critical_temp`; n=21263 (21197 unique (X,y)), numeric features 81, categorical 0 (d after one-hot 81).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 66 exact-duplicate (X,y) rows (0.3 %): drop before splitting, else context/test leakage

### naval_propulsion_plant (OpenML data id 44969, v7) [DEV]

- Source: https://www.openml.org/search?type=data&id=44969 ; task 361247 (CTR23(353)); original: https://archive.ics.uci.edu/ml/datasets/condition+based+maintenance+of+naval+propulsion+plants
- Licence (OpenML field): CC BY 4.0 ; size on disk 0.612 MB ; SHA-256 `c6d54fc6df414bcdd05d1e37979c4ab0b9da46722a668323f81d675e2c4fe9d3`
- Question answered: in-context fit of tabular foundation models on a real regression target `gt_compressor_decay_state_coefficient`; n=11934 (11934 unique (X,y)), numeric features 14, categorical 0 (d after one-hot 14).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: OpenML ignore_attribute dropped (leaky/alternative target): gt_turbine_decay_state_coefficient

### white_wine (OpenML data id 44971, v7) [HELD_OUT_CONFIRMATION]

- Source: https://www.openml.org/search?type=data&id=44971 ; task 361249 (CTR23(353)); original: https://archive.ics.uci.edu/ml/datasets/wine
- Licence (OpenML field): CC BY 4.0 ; size on disk 0.077 MB ; SHA-256 `02841e28bce7012037830f9095c249746b9847e1f82576faa9a2fa0e6737564a`
- Question answered: in-context fit of tabular foundation models on a real regression target `quality`; n=4898 (3961 unique (X,y)), numeric features 11, categorical 0 (d after one-hot 11).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 937 exact-duplicate (X,y) rows (19.1 %): drop before splitting, else context/test leakage; discrete target (7 distinct values)

### red_wine (OpenML data id 44972, v11) [DEV]

- Source: https://www.openml.org/search?type=data&id=44972 ; task 361250 (CTR23(353)); original: https://archive.ics.uci.edu/ml/datasets/wine
- Licence (OpenML field): CC BY 4.0 ; size on disk 0.034 MB ; SHA-256 `90c269aa8c026a41f9e46a788e63b742c06d318b90a84a6aba3252ecfe82bf93`
- Question answered: in-context fit of tabular foundation models on a real regression target `quality`; n=1599 (1359 unique (X,y)), numeric features 11, categorical 0 (d after one-hot 11).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 240 exact-duplicate (X,y) rows (15.0 %): drop before splitting, else context/test leakage; discrete target (6 distinct values)

### grid_stability (OpenML data id 44973, v7) [HELD_OUT_CONFIRMATION]

- Source: https://www.openml.org/search?type=data&id=44973 ; task 361251 (CTR23(353)); original: https://archive.ics.uci.edu/ml/datasets/Electrical+Grid+Stability+Simulated+Data+
- Licence (OpenML field): CC BY 4.0 ; size on disk 1.279 MB ; SHA-256 `b2880dc35533465b4145c374806f90b5e3856de4faf473e43adb069a6e39ec6b`
- Question answered: in-context fit of tabular foundation models on a real regression target `stab`; n=10000 (10000 unique (X,y)), numeric features 12, categorical 0 (d after one-hot 12).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: OpenML ignore_attribute dropped (leaky/alternative target): stabf

### video_transcoding (OpenML data id 44974, v6) [HELD_OUT_CONFIRMATION]

- Source: https://www.openml.org/search?type=data&id=44974 ; task 361252 (CTR23(353)); original: https://archive.ics.uci.edu/ml/datasets/Online+Video+Characteristics+and+Transcoding+Time+Dataset#
- Licence (OpenML field): CC BY 4.0 ; size on disk 0.348 MB ; SHA-256 `2f616f1217d05f6efd91cbe01ec88b627921d2c2dc654a7a70b7d0576bfc3651`
- Question answered: in-context fit of tabular foundation models on a real regression target `utime`; n=68784 (68784 unique (X,y)), numeric features 16, categorical 2 (d after one-hot 24).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: heavy-tailed target (skew 4.25); OpenML ignore_attribute dropped (leaky/alternative target): umem, id

### wave_energy (OpenML data id 44975, v6) [DEV]

- Source: https://www.openml.org/search?type=data&id=44975 ; task 361253 (CTR23(353)); original: https://archive.ics.uci.edu/ml/datasets/Wave+Energy+Converters
- Licence (OpenML field): CC BY 4.0 ; size on disk 28.39 MB ; SHA-256 `89a009e1fc10a12e910a57b4c8d558ebf4615129c67f61723d0533337b84135d`
- Question answered: in-context fit of tabular foundation models on a real regression target `energy_total`; n=72000 (72000 unique (X,y)), numeric features 48, categorical 0 (d after one-hot 48).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: none

### sarcos (OpenML data id 44976, v9) [DEV]

- Source: https://www.openml.org/search?type=data&id=44976 ; task 361254 (CTR23(353)); original: http://gaussianprocess.org/gpml/data/
- Licence (OpenML field): Public ; size on disk 9.116 MB ; SHA-256 `b49cde3b0190d948d0ebfa7ea1ab1bad9c00964c88d0bef56b7e01ddbf374fbf`
- Question answered: in-context fit of tabular foundation models on a real regression target `V22`; n=48933 (44487 unique (X,y)), numeric features 21, categorical 0 (d after one-hot 21).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 4446 exact-duplicate (X,y) rows (9.1 %): drop before splitting, else context/test leakage; OpenML ignore_attribute dropped (leaky/alternative target): V23, V24, V25, V26, V27, V28; OpenML licence field is 'Public' only; no explicit licence text found in OpenML metadata

### california_housing (OpenML data id 44977, v7) [DEV_PILOT_USED]

- Source: https://www.openml.org/search?type=data&id=44977 ; task 361255 (CTR23(353)); original: https://www.dcc.fc.up.pt/~ltorgo/Regression/cal_housing.html
- Licence (OpenML field): Public ; size on disk 0.413 MB ; SHA-256 `6a7707eaff0d367045128aa474d623524893e6b394b598ec508aa7dfcf8423c0`
- Question answered: in-context fit of tabular foundation models on a real regression target `medianHouseValue`; n=20640 (20640 unique (X,y)), numeric features 8, categorical 0 (d after one-hot 8).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: OpenML licence field is 'Public' only; no explicit licence text found in OpenML metadata

### cpu_activity (OpenML data id 44978, v6) [DEV]

- Source: https://www.openml.org/search?type=data&id=44978 ; task 361256 (CTR23(353)); original: https://www.dcc.fc.up.pt/~ltorgo/Regression/DataSets.html
- Licence (OpenML field): Public ; size on disk 0.451 MB ; SHA-256 `c5c039e21376bd6745c78f393cda20963e4d01af4f3c7f5a81f00ca6d4b89637`
- Question answered: in-context fit of tabular foundation models on a real regression target `usr`; n=8192 (8192 unique (X,y)), numeric features 21, categorical 0 (d after one-hot 21).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: heavy-tailed target (skew -3.42); OpenML licence field is 'Public' only; no explicit licence text found in OpenML metadata

### diamonds (OpenML data id 44979, v8) [DEV]

- Source: https://www.openml.org/search?type=data&id=44979 ; task 361257 (CTR23(353)); original: https://ggplot2.tidyverse.org/reference/diamonds.html
- Licence (OpenML field): Public ; size on disk 0.521 MB ; SHA-256 `46503db4126cee8e626f497c19051f9b7bddb7b8fcdcad4c3174d788390b3de7`
- Question answered: in-context fit of tabular foundation models on a real regression target `price`; n=53940 (53794 unique (X,y)), numeric features 6, categorical 3 (d after one-hot 26).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 146 exact-duplicate (X,y) rows (0.3 %): drop before splitting, else context/test leakage; OpenML licence field is 'Public' only; no explicit licence text found in OpenML metadata

### kin8nm (OpenML data id 44980, v4) [DEV]

- Source: https://www.openml.org/search?type=data&id=44980 ; task 361258 (CTR23(353)); original: https://www.cs.toronto.edu/~delve/data/kin/desc.html
- Licence (OpenML field): Public ; size on disk 0.717 MB ; SHA-256 `f5a5a1ac2fba8ff5364671fa2cce2441220840166b81a54fc0bf37eded060a75`
- Question answered: in-context fit of tabular foundation models on a real regression target `y`; n=8192 (8192 unique (X,y)), numeric features 8, categorical 0 (d after one-hot 8).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: OpenML licence field is 'Public' only; no explicit licence text found in OpenML metadata

### pumadyn32nh (OpenML data id 44981, v2) [DEV]

- Source: https://www.openml.org/search?type=data&id=44981 ; task 361259 (CTR23(353)); original: https://ftp.cs.toronto.edu/pub/neuron/delve/data/tarfiles/pumadyn-family
- Licence (OpenML field): Public ; size on disk 2.625 MB ; SHA-256 `ff39ebf53234388cb50ced5ea6778e36c0bbed073b6c1e36ad1a657b11af5e11`
- Question answered: in-context fit of tabular foundation models on a real regression target `thetadd6`; n=8192 (8192 unique (X,y)), numeric features 32, categorical 0 (d after one-hot 32).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: OpenML licence field is 'Public' only; no explicit licence text found in OpenML metadata

### miami_housing (OpenML data id 44983, v2) [HELD_OUT_CONFIRMATION]

- Source: https://www.openml.org/search?type=data&id=44983 ; task 361260 (CTR23(353)); original: https://www.kaggle.com/datasets/deepcontractor/miami-housing-dataset
- Licence (OpenML field): CC0: Public Domain ; size on disk 1.107 MB ; SHA-256 `e79bd366559e23de3472bbeeef74b1a818b081d5e42d57b95bfcf7123883e055`
- Question answered: in-context fit of tabular foundation models on a real regression target `SALE_PRC`; n=13932 (13932 unique (X,y)), numeric features 15, categorical 0 (d after one-hot 15).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: heavy-tailed target (skew 3.22); OpenML ignore_attribute dropped (leaky/alternative target): PARCELNO

### cps88wages (OpenML data id 44984, v2) [DEV]

- Source: https://www.openml.org/search?type=data&id=44984 ; task 361261 (CTR23(353)); original: http://www.personal.psu.edu/hxb11/MEDIAN.HTM
- Licence (OpenML field): Public ; size on disk 0.132 MB ; SHA-256 `823c50b089016402b8133f9f53ce391e129ec0f2a92328efdb86d701db17fd4a`
- Question answered: in-context fit of tabular foundation models on a real regression target `wage`; n=28155 (26027 unique (X,y)), numeric features 2, categorical 4 (d after one-hot 12).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 2128 exact-duplicate (X,y) rows (7.6 %): drop before splitting, else context/test leakage; heavy-tailed target (skew 6.5); OpenML licence field is 'Public' only; no explicit licence text found in OpenML metadata

### kings_county (OpenML data id 44989, v2) [DEV]

- Source: https://www.openml.org/search?type=data&id=44989 ; task 361266 (CTR23(353)); original: https://www.kaggle.com/datasets/harlfoxem/housesalesprediction
- Licence (OpenML field): CC 0: Public Domain ; size on disk 0.567 MB ; SHA-256 `8a129f136c339324454a60179c2fec5ebcba1ca6451bfef46237607b97b8745f`
- Question answered: in-context fit of tabular foundation models on a real regression target `price`; n=21613 (21613 unique (X,y)), numeric features 17, categorical 4 (d after one-hot 33).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: categoricals with more than 20 levels (ordinal-code, do not one-hot): zipcode=70, date_day=31; heavy-tailed target (skew 4.02)

### brazilian_houses (OpenML data id 44990, v16) [DEV]

- Source: https://www.openml.org/search?type=data&id=44990 ; task 361267 (CTR23(353)); original: https://www.kaggle.com/datasets/rubenssjr/brasilian-houses-to-rent
- Licence (OpenML field): CC 0: Public Domain ; size on disk 0.171 MB ; SHA-256 `e1c34cceaca135cdf3618aa917ee01701271336070b5e90e761888eb702fcda4`
- Question answered: in-context fit of tabular foundation models on a real regression target `total`; n=10692 (10332 unique (X,y)), numeric features 5, categorical 4 (d after one-hot 15).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 360 exact-duplicate (X,y) rows (3.4 %): drop before splitting, else context/test leakage; categoricals with more than 20 levels (ordinal-code, do not one-hot): floor=35; heavy-tailed target (skew 58.96); OpenML ignore_attribute dropped (leaky/alternative target): rent_amount, property_tax, fire_insurance

### fps_benchmark (OpenML data id 44992, v2) [DEV]

- Source: https://www.openml.org/search?type=data&id=44992 ; task 361268 (CTR23(353)); original: https://www.openml.org/search?type=data&sort=runs&id=42737&status=active
- Licence (OpenML field): CC BY ; size on disk 0.102 MB ; SHA-256 `89b001f7f618e33b26b40ee1674521eb86fb0022820c1149ac24cada400fdd30`
- Question answered: in-context fit of tabular foundation models on a real regression target `FPS`; n=24624 (24624 unique (X,y)), numeric features 29, categorical 14 (d after one-hot 76).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 6.6 % of feature cells missing; constant or all-missing columns to drop: CpuBaseClock, GpuNumberOfExecutionUnits, GpuOpenGL, GameResolution; categoricals with more than 20 levels (ordinal-code, do not one-hot): GpuName=27, GameName=24

### health_insurance (OpenML data id 44993, v3) [DEV]

- Source: https://www.openml.org/search?type=data&id=44993 ; task 361269 (CTR23(353)); original: https://rdrr.io/cran/Ecdat/man/HI.html
- Licence (OpenML field): GPL (>= 2) ; size on disk 0.241 MB ; SHA-256 `24af6243d1a3a4709b66e5252f1d5244addbbee34532929a86f75bfa266369ce`
- Question answered: in-context fit of tabular foundation models on a real regression target `whrswk`; n=22272 (21302 unique (X,y)), numeric features 4, categorical 7 (d after one-hot 25).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 970 exact-duplicate (X,y) rows (4.4 %): drop before splitting, else context/test leakage; 30 % of targets are exactly 0; OpenML ignore_attribute dropped (leaky/alternative target): wght

### fifa (OpenML data id 45012, v19) [HELD_OUT_CONFIRMATION]

- Source: https://www.openml.org/search?type=data&id=45012 ; task 361272 (CTR23(353)); original: https://www.kaggle.com/datasets/stefanoleone992/fifa-22-complete-player-dataset
- Licence (OpenML field): CC0: Public Domain ; size on disk 0.493 MB ; SHA-256 `7a673e0d938ac72a4226f3f013a653e8cae040ba57d34c3355b85c4608558325`
- Question answered: in-context fit of tabular foundation models on a real regression target `wage_eur`; n=19178 (19178 unique (X,y)), numeric features 27, categorical 1 (d after one-hot 28).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: categoricals with more than 20 levels (ordinal-code, do not one-hot): nationality_name=163; heavy-tailed target (skew 6.47)

### space_ga (OpenML data id 45402, v5) [DEV]

- Source: https://www.openml.org/search?type=data&id=45402 ; task 361623 (CTR23(353)); original: https://www.openml.org/search?type=data&sort=runs&id=507&status=active
- Licence (OpenML field): Public ; size on disk 0.194 MB ; SHA-256 `fe3c645707d846932c7e7df37f44ad9a700a7715dbc66a51a71e87190e2d6849`
- Question answered: in-context fit of tabular foundation models on a real regression target `ln_votes_pop`; n=3107 (3107 unique (X,y)), numeric features 6, categorical 0 (d after one-hot 6).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: OpenML licence field is 'Public' only; no explicit licence text found in OpenML metadata

### Another-Dataset-on-used-Fiat-500 (OpenML data id 46907, v1) [HELD_OUT_CONFIRMATION]

- Source: https://www.openml.org/search?type=data&id=46907 ; task 363615 (TabArena-v0.1(457) only); original: https://www.kaggle.com/datasets/paolocons/another-fiat-500-dataset-1538-rows
- Licence (OpenML field): CC0: Public Domain ; size on disk 0.027 MB ; SHA-256 `fdef3ec544a9bf6c4c877afaa182af308a9e48ecbea9b37d22d9dc8fd6c1249e`
- Question answered: in-context fit of tabular foundation models on a real regression target `price`; n=1538 (1520 unique (X,y)), numeric features 6, categorical 1 (d after one-hot 9).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 18 exact-duplicate (X,y) rows (1.2 %): drop before splitting, else context/test leakage

### Food_Delivery_Time (OpenML data id 46928, v1) [DEV]

- Source: https://www.openml.org/search?type=data&id=46928 ; task 363672 (TabArena-v0.1(457) only); original: https://www.kaggle.com/datasets/rajatkumar30/food-delivery-time
- Licence (OpenML field): Database Contents License (DbCL) v1.0 ; size on disk 0.534 MB ; SHA-256 `6e0c67b2857816548bee0cb159893443ad1a575a5af133cd1505696e75b12e54`
- Question answered: in-context fit of tabular foundation models on a real regression target `Time_taken(min)`; n=45451 (45439 unique (X,y)), numeric features 6, categorical 3 (d after one-hot 15).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 12 exact-duplicate (X,y) rows (0.0 %): drop before splitting, else context/test leakage; categoricals with more than 20 levels (ordinal-code, do not one-hot): Delivery_person_ID=1320

### healthcare_insurance_expenses (OpenML data id 46931, v1) [DEV]

- Source: https://www.openml.org/search?type=data&id=46931 ; task 363675 (TabArena-v0.1(457) only); original: https://www.kaggle.com/datasets/arunjangir245/healthcare-insurance-expenses/
- Licence (OpenML field): Database Contents License (DbCL) v1.0 ; size on disk 0.025 MB ; SHA-256 `39ae8fca2934ba3e31d8176ae1ea2dd5eed0e5c0c77fbfe146317876286c1521`
- Question answered: in-context fit of tabular foundation models on a real regression target `charges`; n=1338 (1337 unique (X,y)), numeric features 3, categorical 3 (d after one-hot 11).
- Smallest sufficient subset: contexts n in {128, 512, 2048} drawn without replacement from the de-duplicated pool, test split of at least 250 drawn first.
- Flags: 1 exact-duplicate (X,y) rows (0.1 %): drop before splitting, else context/test leakage


## Addendum 2026-10-16 (A9 checks, after the continuation draw)

HELD is now 14: the eight above plus 41021 Moneyball, 44963 physiochemical_protein, 44969 naval_propulsion_plant, 44972 red_wine, 44975 wave_energy, 46928 Food_Delivery_Time (draw record `research/prereg/heldout_draw_v2.json`). `data/processed/dataset_list.csv` now carries `dedupe_n`, `log1p` and `contamination_flag`. Findings and open decisions (wine rows inside TabDPT's pretraining table 44136, missing-value rule, numeric-valued categoricals): `research/reports/data-steward/2026-10-16-heldout-checks.md`. The "none found" overlap statement above stays true for the suite; red_wine and white_wine are both HELD now.

## Amendment 2026-10-16 (orchestrator decisions, pre-outcome)

1. **HELD replacement.** white_wine 44971 and red_wine 44972 (rows inside TabDPT pretraining table OpenML 44136) are replaced by 44984 cps88wages and 44964 superconductivity (`research/prereg/heldout_draw_v3.json`, script `heldout_draw_v3.py`). HELD (14): 41021, 44956, 44958, 44963, 44964, 44969, 44973, 44974, 44975, 44983, 44984, 45012, 46907, 46928. The two wines are DEV; the HELD list printed earlier in this card is superseded.
2. **Numeric-valued categoricals are numeric.** A categorical column whose labels all parse as numbers is encoded as one numeric column (no one-hot), except nominal codes where the order has no meaning: kings_county `zipcode`, auction_verification `property.product` and `property.winner` (these stay categorical; zipcode, with 70 levels, is an ordinal-coded high-cardinality column). The columns affected are in `dataset_list.csv: cat_as_numeric`. The `d_onehot` column is NOT recomputed and counts them as one-hot; use `cat_as_numeric` when building features.
3. **Missing values (all models identical, independent of y).** (a) drop columns entirely missing or with at most one distinct non-missing value over the full table (fps_benchmark: CpuBaseClock, GpuNumberOfExecutionUnits, GpuOpenGL, GameResolution); (b) for each numeric column with any NaN in the full table add one binary missing indicator; (c) numeric NaN is imputed with the context mean (context X only); (d) categorical NaN is its own level.
4. **Group-aware split.** `dataset_list.csv: split_group` names the group column: video_transcoding `id` (video) and Food_Delivery_Time `Delivery_person_ID`. For those two, whole groups go to the test side or the context pool (seeded), not rows. The group column is used only to split and is not a feature. miami_housing (PARCELNO, at most 3 sales per parcel) keeps a row-wise split, with a caveat in the paper. Empty `split_group` means a row-wise split.
