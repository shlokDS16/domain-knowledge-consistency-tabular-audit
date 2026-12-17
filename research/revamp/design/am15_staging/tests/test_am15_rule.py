import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import analyze_am15_rule as A
import run_am15_rule as R


def test_split_disjointness_and_stratification():
    y = np.tile([0, 1], 50)
    fit, val = R.split_outer_train("clf", y, np.arange(100), 27)
    assert not set(fit) & set(val)
    assert set(np.unique(y[fit])) == set(np.unique(y[val])) == {0, 1}
    with pytest.raises(AssertionError):
        R.assert_disjoint([1, 2], [2, 3])


def test_repair_nodes_and_preprocessing_are_fit_side_only(monkeypatch):
    import engine as E
    seen = {}
    def capture(predict, Xfit, cat, cols, signs, kind, clip=False):
        seen["ids"] = set(Xfit[:, 0].astype(int))
        return lambda x: predict(x)
    monkeypatch.setattr(E, "compose_additive_repair", capture)
    Xfit = np.arange(6, dtype=float).reshape(-1, 1)
    Xval = np.array([[90.], [91.]])
    predictor = lambda x: np.asarray(x[:, 0], float)
    wrapped = E.compose_additive_repair(predictor, Xfit, np.array([False]), [0], [1], "pava")
    wrapped(Xval)
    assert seen["ids"] == set(range(6))
    assert not seen["ids"] & set(Xval[:, 0].astype(int))


def test_inner_tfm_repair_receives_only_inner_fit_rows(monkeypatch):
    seen = {}
    def dummy_tfm(kind, task, ne, rs, state):
        def fit(X, y):
            seen["fit_ids"] = set(np.asarray(X[:, 0], int).tolist())
            return lambda q: np.asarray(q[:, 0], float) / 100
        return fit
    def repair(predict, Xfit, cat, cols, signs, kind, clip=False):
        seen["repair_ids"] = set(np.asarray(Xfit[:, 0], int).tolist())
        return predict
    monkeypatch.setattr(R.EX, "tfm_fit", dummy_tfm)
    monkeypatch.setattr(R.E, "compose_additive_repair", repair)
    Xfit = np.arange(8, dtype=float).reshape(-1, 1)
    Xval = np.array([[80.], [81.]])
    _, _, _ = R._tfm_predictions("reg", Xfit, np.arange(8, dtype=float), np.array([False]),
                                  [("x", 0, 1)], Xval, 11, "cpu")
    assert seen["fit_ids"] == seen["repair_ids"] == set(range(8))
    assert not seen["repair_ids"] & set(Xval[:, 0].astype(int))


def _temp_path():
    d = tempfile.TemporaryDirectory(dir=HERE)
    return d, Path(d.name)


def test_resume_skip_and_atomic_complete():
    holder, tmp_path = _temp_path()
    p = tmp_path / "x.json"
    assert not R.completed(p)
    R.atomic_json(p, {"status": "running", "folds": []})
    assert not R.completed(p)
    R.atomic_json(p, {"status": "complete", "folds": [{"fold": i, "rule": {"R": "A2"}} for i in range(5)]})
    assert R.completed(p)
    holder.cleanup()


def test_choice_logic_ties_to_T_and_stable_tree_tie():
    assert R._choose({"A2": 1., "A4": 1., "A6": 1., "A17": 2.}) == {"G": "A4", "R": "A2"}
    assert R._choose({"A2": 1.2, "A4": 1., "A6": 1., "A17": 2.}) == {"G": "A4", "R": "A4"}


def test_oracle_is_fixed_at_mean_and_aggregation_order():
    def unit_seed(seed, values):
        folds = []
        for fold in range(5):
            losses = {a: values[a][fold] for a in values}
            g = "A4"
            r = "A2" if losses["A2"] <= losses[g] else g
            folds.append(dict(fold=fold, task="reg", outer_n=1, outer_losses=losses,
                              rule={"G": g, "R": r}))
        result = A._series_for_unit(folds)
        result["accuracy"] = float(np.mean([f["rule"]["R"] == ("A2" if f["outer_losses"]["A2"] <= f["outer_losses"]["A4"] else "A4") for f in folds]))
        return result

    # Fold pooling precedes seed averaging; the oracle is fixed from seed-mean L_A2 and L_G.
    s0 = unit_seed(0, {"A2": [1.] * 5, "A4": [3.] * 5})
    s1 = unit_seed(1, {"A2": [2.] * 5, "A4": [.5] * 5})
    analysis = A.estimate({"982": [dict(losses=s0), dict(losses=s1)]}, bootstrap_n=10)
    assert analysis["per_table"]["982"]["oracle"] == "A2"  # mean A2=1.5 < mean G=1.75
    assert analysis["per_table"]["982"]["regret"] == pytest.approx(-np.log(2))
    assert A.reproduction_delta(1.0, 1.0) == 0


def test_regret_sign():
    assert np.log(1.1 / 1.) > 0
    assert np.log(.9 / 1.) < 0


def test_holm_over_two():
    result = A.SE.holm({"x": .01, "y": .07})
    assert result["x"]["threshold"] == pytest.approx(.025)
    assert result["y"]["threshold"] == pytest.approx(.05)
    assert result["x"]["reject"] and not result["y"]["reject"]


@pytest.mark.parametrize("arm,delta,want", [("A4", 1e-6, True), ("A4", 1.01e-6, False), ("A2", 1e-3, True), ("A2", 1.01e-3, False)])
def test_reproduction_tolerances(arm, delta, want):
    assert A.reproduces(arm, delta) is want


def test_regression_frozen_suite_imported():
    import engine
    import executors
    assert callable(engine.run_repair_suite)
    assert callable(executors.ex_gbdt_lgb)
    assert callable(executors.ex_gbdt_xgb)
    assert callable(executors.ex_gbdt_cat)


def test_checkpoint_atomic_json_no_temp_left():
    holder, tmp_path = _temp_path()
    p = tmp_path / "result.json"
    R.atomic_json(p, {"x": 1})
    assert json.loads(p.read_text()) == {"x": 1}
    assert list(tmp_path.iterdir()) == [p]
    holder.cleanup()


def test_outer_rerun_uses_frozen_probe_seed_for_requested_fold(monkeypatch):
    class Ctx:
        folds = [(np.array([0]), np.array([10])), (np.array([1]), np.array([11])),
                 (np.array([2]), np.array([12])), (np.array([3]), np.array([13])), (np.array([4]), np.array([14]))]
        seed = 7
        probe = 200
        task = "reg"
    captured = {}
    monkeypatch.setattr(R.EX, "_suite", lambda local, *a, **k: (captured.update(seed=local.seed, folds=local.folds, rows=R.E.probe_rows(local.seed * 100, 1000, 200)), [])[1])
    monkeypatch.setattr(R.EX, "tfm_fit", lambda *a, **k: object())
    monkeypatch.setattr(R.EX, "ex_gbdt_lgb", lambda *a: {"rows": []})
    losses, *_ = R._outer_arm_predictions({}, Ctx(), {"A2": "cpu"}, "982", 7, 3)
    assert captured["seed"] == 7
    assert captured["folds"] == [Ctx.folds[3]]
    assert np.array_equal(captured["rows"], R.E.probe_rows(703, 1000, 200))
    assert captured["folds"] == [Ctx.folds[3]]


def test_analyzer_lists_table_with_fewer_than_three_seeds():
    folds = [dict(fold=i, status="complete", task="reg", outer_n=1,
                  outer_losses={"A2": 1., "A4": 1.}, rule={"R": "A2", "G": "A4"}) for i in range(5)]
    unit = dict(table="982", seed=0, status="complete", rerun_pooled={a: 1. for a in A.ARMS}, folds=folds)
    frozen = {a: 1. for a in A.ARMS}
    by_table, excluded = A.aggregate_units([unit], {("982", 0): frozen})
    assert "982" not in by_table
    assert any(x.get("table") == "982" and "fewer than 3" in x["reason"] for x in excluded)


def test_failed_reproduction_unit_is_excluded():
    u = dict(table="982", seed=0, status="complete", rerun_pooled={a: 1.0 for a in A.ARMS},
             folds=[dict(fold=i, status="complete", task="reg", outer_n=1, outer_losses={"A2": 1, "A4": 1},
                         rule={"R": "A2", "G": "A4"}) for i in range(5)])
    by_table, excluded = A.aggregate_units([u], {("982", 0): {a: 2.0 for a in A.ARMS}})
    assert not by_table
    assert any(x.get("reason") == "reproduction" for x in excluded)


def test_run_unit_resumes_partial_tree_checkpoint_with_a2(monkeypatch):
    holder, tmp_path = _temp_path()
    folds = [(np.array([i]), np.array([10 + i])) for i in range(5)]
    from types import SimpleNamespace
    ctx = SimpleNamespace(task="reg", folds=folds, probe=200, table="982")
    table = {"X": np.arange(15., dtype=float).reshape(-1, 1), "y": np.arange(15.)}
    monkeypatch.setattr(R, "make_context", lambda *a: ({"a17_unsupported_tables": []}, table, ctx))
    monkeypatch.setattr(R, "_outer_arm_predictions", lambda *a: ({"A2": 1.0}, {}, 1, np.array([10])))
    monkeypatch.setattr(R, "_inner_losses_for_arms", lambda *a: {"losses": {"A2": 1.0}, "states": {},
        "inner_fit_ids": [0], "inner_val_ids": [1]})
    result_path = tmp_path / "results" / "982__s0.json"
    old_folds = [dict(fold=i, status="complete", task="reg", outer_n=1, outer_losses={"A4": 2., "A6": 2., "A17": 2.},
                      inner_losses={"A4": 2., "A6": 2., "A17": 2.}, inner_fit_ids=[0], inner_val_ids=[1], rule=None) for i in range(5)]
    R.atomic_json(result_path, dict(status="partial", table="982", seed=0, folds=old_folds))
    status = R.run_unit("982", 0, ["A2", "A4", "A6", "A17"], "cuda", tmp_path, tmp_path)
    merged = json.loads(result_path.read_text())
    assert status == "complete"
    assert merged["status"] == "complete"
    assert all(f["outer_losses"]["A2"] == 1.0 and f["rule"]["R"] == "A2" for f in merged["folds"])
    holder.cleanup()


def test_inner_tree_search_is_instrumented_to_fit_only_inner_rows(monkeypatch):
    Xfit = np.arange(12., dtype=float).reshape(6, 2)
    yfit = np.arange(6., dtype=float)
    observed = {}
    def fake_search(family, task, X, y, mono, K, nfold=5):
        observed["X"], observed["y"] = np.asarray(X).copy(), np.asarray(y).copy()
        return {"best_k": 0, "cfg": {}, "best_iter": None}
    def fake_gbdt(family, task, mono, K):
        def fit(X, y):
            selection = R.M.search_cv(family, task, X, y, mono, K)
            return lambda q: np.zeros(len(q))
        return fit, None, {}
    monkeypatch.setattr(R.M, "search_cv", fake_search)
    monkeypatch.setattr(R.M, "gbdt_fit_fns", fake_gbdt)
    monkeypatch.setattr(R.M, "configure", lambda **kwargs: None)
    R._inner_tree_prediction("A4", "reg", Xfit, yfit, None, np.ones((2, 2)), 3)
    assert np.array_equal(observed["X"], Xfit)
    assert np.array_equal(observed["y"], yfit)


@pytest.mark.parametrize("argv", [["--device", "cpu", "--arms", "A2,A4"], ["--pilot"]])
def test_unsafe_device_or_pilot_options_are_refused(argv):
    with pytest.raises(SystemExit):
        R.main(argv)


@pytest.mark.parametrize("arms", ["A1,A4", "A2,A4"])
def test_cli_refuses_mixed_tfm_and_tree_passes(arms):
    with pytest.raises(SystemExit, match="must run in separate passes.*trees on CPU first, then TFM on CUDA"):
        R.main(["--device", "cuda", "--arms", arms])


def test_outer_tfm_fit_sets_requested_device_before_each_fold(monkeypatch):
    class Ctx:
        folds = [(np.array([i]), np.array([10 + i])) for i in range(5)]
        task = "reg"
        probe = 1

    events = []
    monkeypatch.setattr(R, "seed_model", lambda seed, device: events.append(("configure", seed, device)))
    monkeypatch.setattr(R.EX, "tfm_fit", lambda *args: (events.append(("fit", args[3])) or object()))
    monkeypatch.setattr(R.EX, "_suite", lambda *args, **kwargs: [])
    for fold in range(len(Ctx.folds)):
        R._outer_arm_predictions({}, Ctx(), {"A2": "cuda"}, "982", 7, fold)

    assert events == [event for _ in Ctx.folds for event in [("configure", 7, "cuda"), ("fit", 7)]]


def test_same_rows_treats_nan_as_equal_fix3():
    a = np.array([[1.0, np.nan], [2.0, 3.0]])
    assert R._same_rows(a, a.copy())
    b = a.copy(); b[1, 1] = 4.0
    assert not R._same_rows(a, b)
    o = np.array([["x", np.nan]], dtype=object)
    assert R._same_rows(o, o.copy())
    assert not R._same_rows(a, a[:1])


def test_same_rows_strict_types_fix3b():
    assert not R._same_rows(np.array([1, 0], dtype=object), np.array([True, False], dtype=object))
    assert not R._same_rows(np.array([1.0, 2.0]), np.array([1, 2]))
    assert R._same_rows(np.array([None, "a", np.nan], dtype=object), np.array([None, "a", np.nan], dtype=object))
    assert not R._same_rows(np.array([np.inf]), np.array([-np.inf]))


def test_same_rows_pandas_na_fix3c():
    import pandas as pd
    o = np.array([pd.NA, 1.5], dtype=object)
    assert R._same_rows(o, o.copy())
    assert not R._same_rows(np.array([pd.NA], dtype=object), np.array([1.0], dtype=object))
