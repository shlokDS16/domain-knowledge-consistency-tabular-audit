# monoaudit

CPU-only audit and repair for fitted tabular predictors. Install from this directory with `pip install .`; optional example/test dependencies: `pip install -e ".[test]"`. A direction of `+1` means non-decreasing; `-1` means non-increasing.

The audit uses the paper's 21 kNN quantile nodes (5-95%) plus each probe's own feature value, excludes duplicate feature values before counting adjacent pairs, requires five admissible pairs, and flags a decrease only when it exceeds 0.001 times that row's output range. VPR is violating pairs / admissible pairs; mass is excess decrease beyond tolerance, normalized by output range and pair count. The summary takes the median across documented features. Supply a distinct training frame with `train=` to build the support grid. `folds` and `seeds` are provenance labels; use one audit per fold/seed and aggregate underlying pair counts for exact pooled rates.

Repairs use grid PAVA (L2 isotonic projection) or rearrangement (sort values in the requested direction). The returned object wraps the original predictor and is callable or exposes `.predict`.

CLI: `python -m monoaudit audit --model model.pkl --data data.csv --spec spec.yaml --out report.md`; model files must be trusted pickle files. Specs map frame column names to `+1` or `-1`.

## Worked example

This 14-line example trains scikit-learn HistGradientBoostingRegressor on synthetic data, audits it, applies both repairs, and prints results. Run it as `python example.py`; output values in this README are intentionally omitted so they are generated live.

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from monoaudit import audit, repair
rng = np.random.default_rng(7)
X = pd.DataFrame({"dose": rng.uniform(0, 1, 160), "context": rng.normal(size=160)})
y = 2 * X.dose + .3 * X.context + rng.normal(0, .25, len(X))
model = HistGradientBoostingRegressor(max_iter=30, max_leaf_nodes=7, random_state=7).fit(X, y)
probe = X.iloc[:40].copy()
print(audit(model, probe, {"dose": 1}).to_markdown())
for method in ("pava", "sort"):
    fixed = repair(model, X, {"dose": 1}, kind=method)
    print(method, audit(fixed, probe, {"dose": 1}, train=X).aggregate)
```

Tests: `pytest` (12 of 13 tests pass in a standalone copy). The stored-curve reference test reads the original C02 analysis code (`analysis/revamp/main/endpoints.py`, found three directories above `tests/`) and compares VPR to 1e-12, so it runs only when this directory sits at `artifact/monotone-audit` inside the study repository; in a standalone copy it fails with `No module named 'endpoints'`. `python -I` ignores `PYTHONPATH`, so install the package (`pip install .`) before running `example.py` or the tests with `-I`.

For paper-style multi-fold/multi-seed aggregation, call `aggregate_reports({seed: [fold_report, ...]})`: it pools pair counts across folds, averages each feature's VPR across seeds, then takes the median across documented features.

Scope and differences from the study code. Neighbours use Euclidean distance on standardised numeric columns; the study used a Gower distance with a categorical term, so encode categorical features numerically and expect different neighbours on tables with categorical columns. The flat-row rule of the paper (exclude a row whose output range is below 100 times the model's measured jitter floor) applies only when you pass `jitter_floor=`; measuring the floor is left to the caller. The tool reproduces the study's violation pair rate on stored curves (golden test), not the study's full pipeline. Grid isotonic projection (`kind='pava'`) follows the paper's A2: it fits the isotonic regression on each row's own grid and reads the fit at the row's own value, so it removes violations on that grid by construction but the repaired predictor, queried at other values of the feature, need not be monotone; rearrangement (`kind='sort'`) is monotone when queried off-grid in the tests.
