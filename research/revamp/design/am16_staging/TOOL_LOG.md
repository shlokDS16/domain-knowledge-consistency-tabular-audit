
## PRP4 C02 release tool: artifact/monotone-audit

Implemented CPU-only `monoaudit` package. Source-derived numerical functions are:
- `dedup_rows` and `curve_vpr` behavior -> `monoaudit.api._vpr`; source `analysis/revamp/main/endpoints.py:12-45`.
- `knn_neighbors` and `knn_grid` behavior -> `monoaudit.api._grid`; source `analysis/revamp/main/engine.py:31-72`. Numeric predictors only; categorical mismatch handling at `engine.py:43-54` is not included.
- `pava_blocks` and `pava` -> `monoaudit.api._pava`; source `analysis/revamp/main/repairs.py:16-43`.
- `grid_pava_curves` -> PAVA branch of `RepairedPredictor.predict`; source `analysis/revamp/main/repairs.py:46-53`.
- `rearrange_curves` -> sort branch of `RepairedPredictor.predict`; source `analysis/revamp/main/repairs.py:61-69`.
- Per-feature median after seed averaging -> `aggregate_reports`; source `analysis/revamp/main/analyze_main.py:45-62` (`table_vpr`). Fold pooling uses the source VPR's `pairs` and `viol_pairs` sufficient counts, `endpoints.py:50-55`.

Validation: `python -m pytest -q -p no:cacheprovider` => 5 passed. `LOKY_MAX_CPU_COUNT=4 python example.py` => exit 0. Golden test compares against original `curve_vpr` from `analysis/revamp/main/endpoints.py` using copied run curve file; no paper metric hard-coded.
