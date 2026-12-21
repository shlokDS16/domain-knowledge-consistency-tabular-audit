"""Tests of the additive node-read-off repair (plan s10.18 and s10.19; RULINGS P3-06 and P3-07). No held-out table, no TabPFN weights, no GPU.
Development tables (OpenML 37 and 44977 of the pilot cache) are used with a small unconstrained LightGBM as the base model: the property under
test (a node-only fit read by interpolation is monotone in the constrained feature) does not depend on the base model."""
import itertools
import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression

import constants as K
import engine as EN
import executors as EX
import repairs as RP
import roster as RO

RNG = np.random.RandomState(11)


# ---------------------------------------------------------------------------------------------------------------- read-off unit tests
def test_interpolation_between_nodes_and_constant_beyond_the_end_nodes():
    xn = np.array([[0.0, 1.0, 2.0, 4.0]])
    Fn = np.array([[0.0, 1.0, 3.0, 4.0]])           # already increasing: the fit is the curve itself
    xq = np.array([0.5, 1.5, 3.0, -9.0, 99.0])
    got = np.array([RP.node_readoff(xn, Fn, xq[i:i + 1], 1, "pava")[0][0] for i in range(len(xq))])
    # (these rows use a per-row call; the nodes are shared)
    assert np.allclose(got, [0.5, 2.0, 3.5, 0.0, 4.0])
    v, ins = RP.node_readoff(np.repeat(xn, 5, 0), np.repeat(Fn, 5, 0), xq, 1, "pava")
    assert np.allclose(v, got) and list(ins) == [True, True, True, False, False]


def test_decreasing_sign_and_sort_read_off():
    xn = np.array([[0.0, 1.0, 2.0, 3.0]])
    Fn = np.array([[3.0, 0.0, 2.0, 1.0]])
    v, _ = RP.node_readoff(xn, Fn, np.array([0.0]), -1, "sort")       # descending rearrangement: 3, 2, 1, 0
    assert v[0] == 3.0
    v, _ = RP.node_readoff(xn, Fn, np.array([2.5]), -1, "sort")
    assert v[0] == pytest.approx(0.5)
    v, _ = RP.node_readoff(xn, Fn, np.array([1.0]), -1, "pava")       # decreasing PAVA of [3, 0, 2, 1]: [3, 1, 1, 1]
    assert v[0] == pytest.approx(1.0)


def test_duplicate_nodes_are_merged_with_multiplicity_weights():
    xn = np.array([[0.0, 0.0, 0.0, 1.0, 2.0, 2.0]])
    Fn = np.array([[5.0, 5.0, 5.0, 1.0, 2.0, 2.0]])   # three nodes at x = 0 (weight 3), one at 1, two at 2
    ux, fit = RP.node_fit_row(xn[0], Fn[0], 1, "pava")
    assert list(ux) == [0.0, 1.0, 2.0]
    ref = IsotonicRegression().fit_transform([0, 1, 2], [5.0, 1.0, 2.0], sample_weight=[3, 1, 2])
    assert np.allclose(fit, ref) and np.allclose(fit, [(15 + 1 + 4) / 6] * 3)
    ux, fit = RP.node_fit_row(xn[0], Fn[0], 1, "sort")      # sorted multiset: 1, 2, 2, 5, 5, 5 -> slices [1, 2, 2], hmm by weights 3, 1, 2
    assert np.allclose(fit, [np.mean([1, 2, 2]), 5.0, 5.0])


def test_weighted_pava_matches_sklearn():
    for _ in range(40):
        y, w = RNG.randn(12), RNG.randint(1, 5, 12)
        assert np.allclose(RP.pava_weighted(y, w, True), IsotonicRegression().fit_transform(np.arange(12), y, sample_weight=w))
        assert np.allclose(RP.pava_weighted(y, w, False), IsotonicRegression(increasing=False).fit_transform(np.arange(12), y, sample_weight=w))


def test_rearrange_weighted_with_unit_weights_is_sorting():
    y = RNG.randn(21)
    assert np.allclose(RP.rearrange_weighted(y, np.ones(21, int), 1), np.sort(y))
    assert np.allclose(RP.rearrange_weighted(y, np.ones(21, int), -1), np.sort(y)[::-1])


# ---------------------------------------------------------------------------------------------------------------- additive rule
def _stub():
    n = 200
    X = RNG.rand(n, 4)
    X[:, 3] = RNG.randint(0, 3, n)                 # a repeated-value column
    base = lambda Z: np.sin(9 * Z[:, 0]) + np.cos(7 * Z[:, 1]) * Z[:, 2] + 0.3 * Z[:, 3]  # noqa: E731
    return X, base


def test_k1_additive_equals_the_single_feature_repair_exactly():
    X, base = _stub()
    cat = np.zeros(4, bool)
    Xp = X[:30]
    one = EN.compose_additive_repair(base, X, cat, [0], [1], "pava")(Xp)
    assert np.array_equal(one, EN.compose_grid_repair(base, X, cat, 0, 1, "pava")(Xp))


@pytest.mark.parametrize("kind", ["pava", "sort"])
def test_k2_is_f_plus_sum_of_pi_minus_f_and_order_independent(kind):
    X, base = _stub()
    cat = np.zeros(4, bool)
    Xp = X[:25]
    cols, signs = [0, 1, 2], [1, -1, 1]
    g = EN.compose_additive_repair(base, X, cat, cols, signs, kind)(Xp)
    f0 = base(Xp)
    by_hand = f0 + sum(EN.node_pi(base, X, cat, c, s, kind, Xp) - f0 for c, s in zip(cols, signs))
    assert np.allclose(g, by_hand, atol=1e-12)
    for perm in itertools.permutations(range(3)):
        gp = EN.compose_additive_repair(base, X, cat, [cols[i] for i in perm], [signs[i] for i in perm], kind)(Xp)
        assert np.allclose(gp, g, atol=1e-12)


def test_classification_probabilities_are_clipped_to_unit_interval():
    X, _ = _stub()
    cat = np.zeros(4, bool)
    base = lambda Z: 0.5 + 0.9 * np.sin(9 * Z[:, 0]) * 1.0   # in [-0.4, 1.4] -> leaves [0, 1]  # noqa: E731
    g = EN.compose_additive_repair(base, X, cat, [0, 1], [1, 1], "pava", clip=True)(X[:60])
    assert g.min() >= 0.0 and g.max() <= 1.0
    g2 = EN.compose_additive_repair(base, X, cat, [0, 1], [1, 1], "pava", clip=False)(X[:60])
    assert g2.min() < 0.0 or g2.max() > 1.0


def test_kNN_nodes_do_not_depend_on_the_constrained_feature():
    X, _ = _stub()
    cat = np.zeros(4, bool)
    Xq = X[:20].copy()
    a = EN.knn_nodes(X, Xq, 0, cat)
    Xq2 = Xq.copy()
    Xq2[:, 0] = RNG.rand(20)
    assert np.array_equal(a, EN.knn_nodes(X, Xq2, 0, cat)) and a.shape == (20, 21)


def test_nested_composition_is_exploratory_and_k1_equals_single():
    X, base = _stub()
    cat = np.zeros(4, bool)
    Xp = X[:10]
    assert np.allclose(EN.compose_nested_repair(base, X, cat, [0], [1], "pava")(Xp), EN.compose_grid_repair(base, X, cat, 0, 1, "pava")(Xp))
    n2 = EN.compose_nested_repair(base, X, cat, [0, 1], [1, 1], "pava")(Xp)
    assert n2.shape == (10,) and np.all(np.isfinite(n2))


def test_forward_row_counts_21_at_k1_and_1_plus_21k_beyond():
    X, base = _stub()
    cat = np.zeros(4, bool)
    for k in (1, 2, 3):
        seen = []
        counted = lambda Z: (seen.append(len(Z)), base(Z))[1]  # noqa: E731
        EN.compose_additive_repair(counted, X, cat, list(range(k)), [1] * k, "pava")(X[:7])
        assert sum(seen) == 7 * (21 if k == 1 else 1 + 21 * k)


# ---------------------------------------------------------------------------------------------------------------- E1 deployed VPR exactly 0 at k = 1
def _folds(n, k=2):
    idx = np.arange(n)
    return [(idx[idx % k != f], idx[idx % k == f]) for f in range(k)]


def _lgb_fit(Xtr, ytr):
    import lightgbm as lgb
    m = lgb.LGBMRegressor(n_estimators=60, num_leaves=15, learning_rate=0.2, verbose=-1, n_jobs=2, random_state=0).fit(Xtr, ytr)
    return lambda Z: m.predict(np.asarray(Z, float))


def test_deployed_e1_vpr_exactly_zero_for_a2_and_a5_at_k1_on_the_stub():
    n = 160
    X = RNG.rand(n, 3)
    y = X[:, 0] + 0.1 * RNG.randn(n)
    stub = lambda Xt, yt: (lambda Z: Z[:, 0] + 0.5 * np.sin(12 * Z[:, 0]) + 0.1 * Z[:, 1])  # noqa: E731
    for arm in ("A2", "A5"):
        rows = EN.run_repair_suite("T", "reg", 0, _folds(n), X, y, np.zeros(3, bool), [("f0", 0, 1)], stub, "A1", dict(pava=arm), probe=30, dominance=False)
        v = {(r["arm"], r["metric"]): r["value"] for r in rows if r["feature"] in ("f0", "")}
        assert v[("A1", "vpr")] > 0.05 and v[(arm, "vpr")] == 0.0 and v[(arm, "vpr_mass")] == 0.0


DEV = Path(__file__).resolve().parents[4] / "data" / "raw" / "openml"


@pytest.mark.parametrize("tid", ["37", "44977"])
def test_deployed_e1_vpr_exactly_zero_for_a2_and_a5_at_k1_on_dev_tables(tid):
    pytest.importorskip("lightgbm")
    pytest.importorskip("pyarrow")
    if not (DEV / f"dataset_{tid}.pq").is_file():
        pytest.skip("development table not in the pilot cache")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import smoke_c02 as SM
    tb, rows_ = SM.load_dev(tid)
    X, y, task = tb["X"], tb["y"], tb["task"]
    j = tb["names"].index(SM.DEV[tid]["signs"][0][0])
    fit = _lgb_fit if task == "reg" else (lambda Xt, yt: _lgb_clf(Xt, yt))
    # the same suite call as the executors (probe rows 60 per fold, 5 folds), constrained feature = the first documented one, k = 1
    from sklearn.model_selection import KFold
    folds = list(KFold(5, shuffle=True, random_state=0).split(X))
    for arm in ("A2", "A5"):
        out = EN.run_repair_suite(tid, task, 0, folds, X, y, tb["cat"], [(tb["names"][j], j, 1)], fit, "A1", dict(pava=arm, sort="A8x"), probe=60,
                                  dominance=False)
        v = {(r["arm"], r["metric"]): r["value"] for r in out if r["metric"] in ("vpr", "vpr_mass")}
        assert v[(arm, "vpr")] == 0.0 and v[("A8x", "vpr")] == 0.0, (tid, arm, v)
    assert v[("A1", "vpr")] >= 0.0


def _lgb_clf(Xtr, ytr):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(n_estimators=60, num_leaves=15, learning_rate=0.2, verbose=-1, n_jobs=2, random_state=0).fit(Xtr, ytr)
    return lambda Z: m.predict_proba(np.asarray(Z, float))[:, 1]


def test_run_time_stop_rule_raises_when_a2_is_not_exactly_zero_at_k1():
    ctx = type("C", (), dict(feats=[("a", 0, 1)], table="T1"))()
    good = [dict(arm="A2", feature="a", metric="vpr", value=0.0), dict(arm="A5", feature="a", metric="vpr", value=np.nan)]
    EX.k1_stop_rule(good, ctx)
    with pytest.raises(RuntimeError, match="STOP RULE"):
        EX.k1_stop_rule(good + [dict(arm="A5", feature="a", metric="vpr", value=1e-9)], ctx)
    ctx2 = type("C", (), dict(feats=[("a", 0, 1), ("b", 1, 1)], table="T2"))()
    EX.k1_stop_rule([dict(arm="A2", feature="a", metric="vpr", value=0.3)], ctx2)      # k = 2: the rule does not apply


def test_confirmatory_tfm_grid_unit_raises_if_shared_read_breaks(monkeypatch):
    """Plan s10.20 item 2: the stop rule replaces the row-based k = 1 rule; an injected shared-read error stops the confirmatory unit."""
    import models as M
    monkeypatch.setattr(M, "make_tabpfn", lambda task, ne=2, rs=0: M.StubTFM(task, ne, rs))
    real = EN.readoff_grid
    monkeypatch.setattr(EN, "readoff_grid", lambda *a, **k: real(*a, **k) + 0.5)   # inject a failure into the shared read
    t = dict(key="T2", task="reg", X=RNG.randn(140, 4), y=RNG.randn(140), names=["a", "b", "c", "d"], cat=np.zeros(4, bool))
    signs = [dict(table_id="T2", feature="a", sign="+", verdict="VERIFIED")]
    with pytest.raises(RuntimeError, match="STOP RULE"):
        EX.execute_unit(RO.Unit("T2", "A", "D", 0, "tfm_grid"), t, signs, "cpu", probe=20, opts=dict(K=2, fast=True, max_folds=1))


# ---------------------------------------------------------------------------------------------------------------- subset rule and descriptive outputs
def _multi_fixture(n=200, d=3):
    X = RNG.rand(n, d)
    y = X[:, 0] + X[:, 1] + 0.1 * RNG.randn(n)
    base = lambda Xt, yt: (lambda Z: Z[:, 0] + Z[:, 1] + 0.4 * np.sin(11 * Z[:, 0]) + 0.1 * Z[:, 2])  # noqa: E731
    return X, y, base, _folds(n, 2)


def test_subset_rule_k2_repaired_arms_20_rows_seed0_only_and_native_arms_unchanged():
    X, y, base, folds = _multi_fixture()
    feats = [("a", 0, 1), ("b", 1, 1)]
    kw = dict(probe=60)
    r0 = EN.run_repair_suite("T", "reg", 0, folds, X, y, np.zeros(3, bool), feats, base, "A1", dict(pava="A2"), **kw)
    r1 = EN.run_repair_suite("T", "reg", 1, folds, X, y, np.zeros(3, bool), feats, base, "A1", dict(pava="A2"), **kw)
    n_pairs = lambda rows, arm: [r for r in rows if r["arm"] == arm and r["metric"] == "vpr"]   # noqa: E731
    assert n_pairs(r0, "A2") and not n_pairs(r1, "A2")                      # seed 0 only for the repaired arm at k >= 2
    assert n_pairs(r0, "A1") and n_pairs(r1, "A1")                          # base arm: every seed
    assert any(r["arm"] == "A2" and r["metric"] == "loss" for r in r1)       # loss stays on every seed and all probe rows
    # 20 rows per fold: re-derive the pooled VPR for A2 on the first 20 probe rows of each fold
    from endpoints import curve_vpr
    pairs = viol = 0
    for f, (tr, te) in enumerate(folds):
        Xp = X[te][EN.probe_rows(f, len(te), 60)]
        g = EN.compose_additive_repair(base(X[tr], y[tr]), X[tr], np.zeros(3, bool), [0, 1], [1, 1], "pava")
        xg = EN.knn_grid(X[tr], Xp, 0, np.zeros(3, bool))[:20]
        m = curve_vpr(xg, EN.curves(g, Xp[:20], 0, xg), 1, K.E1_TOLERANCE)
        pairs += m["pairs"]; viol += m["viol_pairs"]
    got = [r["value"] for r in r0 if r["arm"] == "A2" and r["metric"] == "vpr" and r["feature"] == "a"]
    assert got == [viol / pairs]


def test_subset_rule_k1_repaired_arms_keep_all_rows_and_seeds():
    X, y, base, folds = _multi_fixture()
    for seed in (0, 1):
        rows = EN.run_repair_suite("T", "reg", seed, folds, X, y, np.zeros(3, bool), [("a", 0, 1)], base, "A1", dict(pava="A2"), probe=60, dominance=False)
        assert [r for r in rows if r["arm"] == "A2" and r["metric"] == "vpr"]


def test_dominance_pairs_of_repaired_arms_capped_at_200_per_fold(monkeypatch):
    n = 400
    X = RNG.rand(n, 2)
    y = X.sum(1)
    base = lambda Xt, yt: (lambda Z: Z[:, 0] + Z[:, 1])  # noqa: E731
    folds = _folds(n, 2)
    rows = EN.run_repair_suite("T", "reg", 0, folds, X, y, np.zeros(2, bool), [("a", 0, 1), ("b", 1, 1)], base, "A1", dict(pava="A2"), probe=80,
                               max_dom_pairs=1000)
    assert any(r["arm"] == "A2" and r["metric"] == "e1b_rate" for r in rows)
    # 20 rows give at most 190 dominance pairs (<= 200): cannot exceed the cap; the base arm uses 80 rows and the 1000 cap
    assert K.E1_SUBSET_ROWS * (K.E1_SUBSET_ROWS - 1) // 2 <= K.E1_SUBSET_PAIRS


def test_descriptive_h2b_outputs_loss_all_inside_and_outside_share():
    X, y, base, folds = _multi_fixture()
    rows = EN.run_repair_suite("T", "reg", 0, folds, X, y, np.zeros(3, bool), [("a", 0, 1)], base, "A1", dict(pava="A2", sort="A8a"), probe=60,
                               dominance=False)
    d = {(r["arm"], r["metric"]): r["value"] for r in rows if r["feature"] in ("", )}
    for arm in ("A2", "A8a"):
        assert 0.0 <= d[(arm, "outside_share")] <= 1.0 and np.isfinite(d[(arm, "loss_inside")]) and np.isfinite(d[(arm, "loss")])
    assert ("A1", "outside_share") not in d


def test_s2_executor_and_s1_helper(monkeypatch):
    import models as M
    monkeypatch.setattr(M, "make_tabpfn", lambda task, ne=2, rs=0: M.StubTFM(task, ne, rs))
    t = dict(key="T1", task="reg", X=RNG.randn(140, 4), y=RNG.randn(140), names=["a", "b", "c", "d"], cat=np.zeros(4, bool))
    sg = [dict(table_id="T1", feature="a", sign="+", verdict="VERIFIED"), dict(table_id="T1", feature="b", sign="-", verdict="VERIFIED")]
    rec, _ = EX.execute_unit(RO.Unit("T1", "A", "D", 0, "a2_nest"), t, sg, "cpu", probe=20, opts=dict(K=2, fast=True, max_folds=2))
    r = rec["s2"]
    assert {"median_abs_diff_share", "rel_loss_diff", "loss_additive", "loss_nested"} <= set(r) and r["k"] == 2
    assert {"A2", "A2-nest"} <= {x["arm"] for x in rec["rows"]}
    rec1, _ = EX.execute_unit(RO.Unit("T2", "A", "D", 0, "a2_nest"), t, [sg[0] | dict(table_id="T2")], "cpu", probe=20, opts=dict(K=2, fast=True, max_folds=1))
    assert rec1["rows"] == []                       # k = 1 table: A2-nest not defined
    assert "a2_nest" in RO.ITEMS and RO.ITEMS["a2_nest"]["exploratory"]
