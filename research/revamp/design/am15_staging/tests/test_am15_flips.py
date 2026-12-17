import json
import unittest
from unittest.mock import patch
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import am15_flips as F


class TestAM15Flips(unittest.TestCase):
 def test_default_tables_are_frozen_tier_a_minus_uci304(self):
    expected = tuple(t for t, _ in F.RO.tier_a_tables(F._CFG) if t != "UCI-304")
    self.assertEqual(F.TABLES, expected)
    self.assertEqual(len(F.TABLES), 13)

 def test_constant_curve_rows_count_when_floor_is_zero(self):
    x = np.tile(np.arange(7.0), (1, 1))
    f = np.zeros((1, 7))
    got = F.flip_counts(x, f, 1, 0.0, tol=1e-3, flat_abs_floor=0.0)
    self.assertEqual(got["rows"], 1)
    self.assertEqual(got["pairs"], 6)
    self.assertEqual(got["flip_pairs"], 0)

 def test_density_sensitivity_uses_base_grid_and_fold_threshold(self):
    base = np.array([[1., 2., 3.]])
    marginal = np.array([[10., 20., 30.]])
    seen = {}
    with patch.object(F.SENS, "density_mask", lambda Xtr, Xp, col, xg, cat, thr=None: seen.update(grid=xg.copy(), thr=thr) or np.ones_like(xg, dtype=bool)):
      F.density_mask_on_base_grid(np.zeros((2, 1)), np.zeros((1, 1)), 0, base, np.array([False]), 4.5)
    self.assertTrue(np.array_equal(seen["grid"], base))
    self.assertFalse(np.array_equal(seen["grid"], marginal))
    self.assertEqual(seen["thr"], 4.5)

 def test_sensitivity_rows_are_aggregated_to_table_level(self):
    rows = []
    for seed in F.SEEDS:
      for fold in range(2):
        rows.append({"table": "t", "arm": "A1", "feature": "x", "seed": seed, "fold": fold,
                     "grid": "marginal", "threshold": "primary", "tolerance": 1e-3,
                     "rows": 2, "pairs": 4, "flip_rows": 1, "flip_pairs": 2, "viol_pairs": 3})
    got = F.aggregate_sensitivity_table(rows, "t", "A1", "marginal", "primary", 1e-3)
    self.assertEqual(got["dfr"], 0.5)
    self.assertEqual(got["pfr"], 0.5)
    self.assertAlmostEqual(got["A3_conversion_PFR_over_VPR"], 2 / 3)

 def test_sensitivity_drops_nan_feature_and_keeps_table(self):
    rows = []
    for seed in F.SEEDS:
      rows.append({"table": "t", "arm": "A1", "feature": "valid", "seed": seed, "fold": 0,
                   "grid": "base", "threshold": "primary", "tolerance": 1e-3,
                   "rows": 2, "pairs": 4, "flip_rows": 1, "flip_pairs": 2, "viol_pairs": 3})
      rows.append({"table": "t", "arm": "A1", "feature": "nan", "seed": seed, "fold": 0,
                   "grid": "base", "threshold": "primary", "tolerance": 1e-3,
                   "rows": 0, "pairs": 0,
                   "flip_rows": 0, "flip_pairs": 0, "viol_pairs": 0})
    got = F.aggregate_sensitivity_table(rows, "t", "A1", "base", "primary", 1e-3)
    self.assertEqual(got["dfr"], 0.5)
    self.assertEqual(got["pfr"], 0.5)

 def test_tie_at_threshold_is_positive_and_wrong_way_direction(self):
    x = np.tile(np.arange(7.0), (1, 1))
    # Increasing documented risk: transitions from threshold equality to below are wrong-way.
    y = np.array([[0.0, 0.0, 0.0, 0.0, -2.0, -2.0, -2.0]])
    c = F.flip_counts(x, y, +1, 0.0, tol=1e-3)
    self.assertEqual(c["flip_pairs"], 1)
    self.assertEqual(c["flip_rows"], 1)
    # Reverse documented direction: below -> equal is wrong-way.
    c2 = F.flip_counts(x, np.array([[-2.0, -2.0, -2.0, -2.0, 0.0, 0.0, 0.0]]), -1, 0.0, tol=1e-3)
    self.assertEqual(c2["flip_pairs"], 1)


 def test_tolerance_violation_is_mandatory_for_flip(self):
    x = np.tile(np.arange(7.0), (1, 1))
    y = np.array([[2.0, 1.5, 1.0, 1.0, 0.9995, 0.5, 0.0]])
    self.assertEqual(F.flip_counts(x, y, 1, 1.0, tol=1e-3)["flip_pairs"], 0)
    y[0, 4] = 0.0
    self.assertEqual(F.flip_counts(x, y, 1, 1.0, tol=1e-3)["flip_pairs"], 1)


 def test_minimum_admissible_pairs_excludes_row(self):
    x = np.tile(np.arange(5.0), (1, 1))
    y = np.array([[4.0, 3.0, 2.0, 1.0, 0.0]])
    c = F.flip_counts(x, y, 1, 2.5, min_pairs=5)
    self.assertEqual(c["pairs"], 0)
    self.assertTrue(np.isnan(c["dfr"]))


 def test_thresholds_use_only_passed_training_labels(self):
    self.assertEqual(F.threshold_pair("clf", np.array([0, 0, 1, 1])), (0.5, 0.5))
    median, mean = F.threshold_pair("reg", np.array([1.0, 3.0, 100.0]))
    self.assertEqual(median, 3.0)
    self.assertAlmostEqual(mean, 104 / 3)


 def test_aggregation_pools_folds_then_seed_mean_then_feature_median(self):
    rows = []
    # feature a: seed rates 0 and 1 (split over folds); feature b: rate 0.5 on both seeds.
    for feature, seed, nums in (("a", 0, (0, 0)), ("a", 1, (1, 1)), ("a", 2, (0, 0)),
                                ("b", 0, (1, 1)), ("b", 1, (1, 1)), ("b", 2, (1, 1))):
        for num in nums:
            rows.append({"feature": feature, "seed": seed, "numerator": num, "denominator": 2})
    value, per_feature = F.aggregate_table(rows, "rate")
    self.assertEqual(per_feature, {"a": 1/6, "b": 0.5})
    self.assertAlmostEqual(value, 1/3)

 def test_nan_feature_is_dropped_without_dropping_other_features(self):
    rows = []
    for seed in F.SEEDS:
      rows.append({"feature": "valid", "seed": seed, "numerator": 1, "denominator": 2})
      rows.append({"feature": "nan", "seed": seed, "numerator": 0, "denominator": 0})
    value, features = F.aggregate_table(rows, "rate")
    self.assertEqual(features, {"valid": 0.5})
    self.assertEqual(value, 0.5)

 def test_frozen_exclusion_record_lists_missing_seed(self):
    rows = [{"feature": "x", "seed": 0, "numerator": 1, "denominator": 1}]
    self.assertEqual(F.frozen_exclusion("t", "A1", rows), {
      "table": "t", "arm": "A1", "seeds": [1, 2],
      "reason": "no auditable feature for every seed (frozen table_vpr rule)"})

 def test_aggregation_matches_frozen_table_vpr_synthetic_case(self):
    import pandas as pd
    rows, frozen = [], []
    values = {"x": {0: 0.2, 1: np.nan, 2: 0.4}, "y": {0: 0.6, 1: 0.8, 2: 1.0}}
    for feature, seed_values in values.items():
      for seed, value in seed_values.items():
        frozen.append({"table": "t", "seed": seed, "arm": "A1", "feature": feature,
                       "metric": "vpr", "value": value})
        rows.append({"feature": feature, "seed": seed,
                     "numerator": value if np.isfinite(value) else 0,
                     "denominator": 1 if np.isfinite(value) else 0})
    ref, dropped = F.AM.table_vpr(pd.DataFrame(frozen), "A1", ["t"])
    got, _ = F.aggregate_table(rows, "vpr")
    self.assertEqual(dropped, [])
    self.assertAlmostEqual(got, ref["t"])


 def test_pfr_vpr_conversion(self):
    self.assertAlmostEqual(F.pfr_vpr_conversion(0.2, 0.5), 0.4)
    self.assertTrue(np.isnan(F.pfr_vpr_conversion(0.0, 0.0)))


 def test_selfcheck_mismatch_is_returned_as_failure(self):
    import tempfile
    with tempfile.TemporaryDirectory() as td:
      run = __import__('pathlib').Path(td)
      results = run / "results"
      results.mkdir()
      (results / "t__s0__tfm_grid.json").write_text(json.dumps({"rows": [{"arm": "A1", "feature": "x", "metric": "vpr", "value": 0.9}]}))
      curves = {"x": [(np.tile(np.arange(7.0), (1, 1)), np.array([[0, 0, 0, 0, -2, -2, -2.0]]))]}
      with patch.object(F.AM, "load_curves", lambda *args: curves):
        got, bad = F.selfcheck_unit(run, "t", 0, "A1", [("x", 0, 1)], [(np.array([0]), np.array([0]))],
                                    np.zeros((1, 1)), np.array([0.0]), None)
      self.assertIs(got, curves)
      self.assertTrue(bad and bad[0]["reason"] == "VPR mismatch")

 def test_raw_scale_selfcheck_rejects_standardized_regression_values(self):
    import tempfile
    from pathlib import Path
    with tempfile.TemporaryDirectory() as td:
      run = Path(td); results = run / "results"; results.mkdir()
      item = F.AM.CURVE_ITEM["A1"]
      (results / f"t__s0__{item}.json").write_text(json.dumps({"rows": [{"arm": "A1", "feature": "x", "metric": "vpr", "value": 0.0}]}))
      curves = {"x": [(np.tile(np.arange(7.0), (1, 1)), np.tile(np.linspace(0, 1, 7), (1, 1)))]}
      with patch.object(F.AM, "load_curves", lambda *args: curves):
        _, bad = F.selfcheck_unit(run, "t", 0, "A1", [("x", 0, 1)], [(np.array([0, 1]), np.array([0]))],
                                  np.zeros((2, 1)), np.array([100., 200.]), None)
      self.assertTrue(bad and "standardized" in bad[0]["reason"])

 def test_run_aborts_before_flips_when_selfcheck_fails(self):
    import tempfile
    from types import SimpleNamespace
    with tempfile.TemporaryDirectory() as td:
      root = Path(td); runs = root / "runs"; out = root / "out"
      (root / "sign.csv").write_text("feature,sign\nx,1\n")
      (runs / "floors").mkdir(parents=True)
      (runs / "floors" / "t.json").write_text('{"floor_abs_p99": 0.0}')
      with patch.object(F.RO, "load_config", lambda _: {"sign_file": "sign.csv"}), \
           patch.object(F, "load_table", lambda *a, **k: {"task": "reg", "X": np.array([[0.], [1.]]), "y": np.array([0., 1.]), "names": ["x"], "cat": np.array([False]), "meta": {}}), \
           patch.object(F.EX, "signed_features", lambda *a, **k: [("x", 0, 1)]), \
           patch.object(F.EX, "make_folds", lambda *a: [(np.array([0]), np.array([1]))]), \
           patch.object(F, "probe_rows", lambda *a: np.array([0])), \
           patch.object(F, "selfcheck_unit", lambda *a: ({"x": []}, [{"reason": "forced"}])), \
           patch.object(F, "load_sensitivity_curves", lambda *a: {}):
        args = SimpleNamespace(config="unused", root=root, tables=("t",), seeds=(0,), runs=runs,
                               dry_run=False, out=out)
        with self.assertRaisesRegex(RuntimeError, "self-check failed"):
          F.run(args)
        self.assertFalse(out.exists())


if __name__ == "__main__":
    unittest.main()
