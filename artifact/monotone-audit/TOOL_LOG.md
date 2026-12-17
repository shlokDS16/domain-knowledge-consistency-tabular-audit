# Vendored/reproduced C02 routines and source mapping

The numerical definitions below are sourced from `analysis/revamp/main`:

- `_vpr` follows `endpoints.py:12-45` (`dedup_rows`, `curve_vpr`): stable sort, deduplicate x, minimum admissible pair count, range-scaled tolerance, violating-pair rate and normalized violation mass.
- `_grid` follows `engine.py:31-72` (`knn_neighbors`, `knn_grid`): standardized Euclidean distance excluding the constrained coordinate; k nearest training rows; quantile range and own value. This package currently supports numeric features only; categorical mismatch handling from `engine.py:43-54` is not included.
- `_pava` and the PAVA repair follow `repairs.py:16-58` (`pava_blocks`, `pava`, `grid_pava_curves`).
- Sort repair follows `repairs.py:61-73` (`rearrange_curves`).
- Median-over-features follows `analyze_main.py:45-62` (`table_vpr`); exact fold pooling/seed mean require source observations, and this generic single-model API reports per-audit pair pooling and median features. It does not claim to reproduce table_vpr's seed aggregation.

The golden test compares the package's `_vpr` against original `endpoints.curve_vpr` on the stored source curve file, at 1e-12.
