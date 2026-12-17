"""Tests of plan amendment s10.20 (RULING P3-08): shared node evaluation, the unshared stop rule, A15 fixed references, the A13r and tier-B
scope rules and the roster item. Stub predictors (exact equality) and LightGBM on the development tables 37 and 44977 (CPU, 1e-12). No held-out
table, no TFM weights, no GPU."""
import sys
from pathlib import Path

import numpy as np
import pytest

import constants as K
import engine as EN
import executors as EX
import models as M
import repairs as RP
import roster as RO

RNG = np.random.RandomState(8)
DEV = Path(__file__).resolve().parents[4] / "data" / "raw" / "openml"


def _stub(d=4, n=200):
    X = RNG.rand(n, d)
    X[:, 3] = RNG.randint(0, 3, n)
    base = lambda Z: np.sin(9 * Z[:, 0]) + np.cos(7 * Z[:, 1]) * Z[:, 2] + 0.3 * Z[:, 3] + 0.2 * Z[:, 0] * Z[:, 1]  # noqa: E731
    return X, base


def _counted(base):
    seen = []
    return (lambda Z: (seen.append(len(Z)), base(Z))[1]), seen


def _grid(Xtr, Xe, c, cat):
    return EN.knn_grid(Xtr, Xe, c, cat)


# ------------------------------------------------------------------------------------------------------------ item 1: shared equals unshared
@pytest.mark.parametrize("k", [1, 2, 3])
@pytest.mark.parametrize("clip", [False, True])
def test_shared_loss_pass_and_grid_curves_equal_the_unshared_deployed_values_exactly_on_the_stub(k, clip):
    X, base = _stub()
    cat = np.zeros(4, bool)
    cols, signs = [0, 1, 2][:k], [1, -1, 1][:k]
    Xe = X[:12]
    byk, parts = EN.node_multi_predict(base, X, cat, cols, signs, ["pava", "sort"], Xe, clip=clip)
    for kind in ("pava", "sort"):
        g = EN.compose_additive_repair(base, X, cat, cols, signs, kind, clip=clip)
        assert np.array_equal(byk[kind], g(Xe))
        for c in cols:
            xg = _grid(X, Xe, c, cat)
            sh = EN.node_grid_curves(base, X, cat, cols, signs, ["pava", "sort"], c, Xe, xg, parts, clip=clip)[kind]
            assert np.array_equal(sh, EN.curves(g, Xe, c, xg)), (k, kind, c)


def test_forward_rows_of_the_shared_e1_read():
    X, base = _stub()
    cat = np.zeros(4, bool)
    Xe = X[:9]
    for k in (1, 2, 3, 4):
        cols, signs = list(range(k)), [1] * k
        _, parts = EN.node_multi_predict(base, X, cat, cols, signs, ["pava"], Xe)
        counted, seen = _counted(base)
        xg = _grid(X, Xe, 0, cat)
        EN.node_grid_curves(counted, X, cat, cols, signs, ["pava", "sort"], 0, Xe, xg, parts)
        assert sum(seen) == (0 if k == 1 else 9 * 22 * (1 + 21 * (k - 1))), k          # k = 1: no extra row; k >= 2: 22 (1 + 21 (k - 1)) per row
        counted, seen = _counted(base)
        unshared = EN.compose_additive_repair(counted, X, cat, cols, signs, "pava")
        EN.curves(unshared, Xe, 0, xg)
        assert sum(seen) == 9 * 22 * (21 if k == 1 else 1 + 21 * k)                      # what the old read cost


def test_a8_reads_the_same_node_curve_as_a2_and_the_base_model_runs_once():
    X, base = _stub()
    cat = np.zeros(4, bool)
    Xe = X[:15]
    counted, seen = _counted(base)
    byk, parts = EN.node_multi_predict(counted, X, cat, [0], [1], ["pava", "sort"], Xe)
    n_both = sum(seen)
    counted1, seen1 = _counted(base)
    EN.node_multi_predict(counted1, X, cat, [0], [1], ["pava"], Xe)
    assert n_both == sum(seen1) == 15 * 21                                              # A8a adds no forward row
    xn, F = parts["xn"][0], parts["F"][0]
    by_hand = np.array([np.interp(Xe[i, 0], np.unique(xn[i]), np.sort(F[i][np.unique(xn[i], return_index=True)[1]]))
                        for i in range(len(Xe))])
    assert not np.allclose(byk["pava"], byk["sort"])                                     # two different repairs ...
    assert np.array_equal(byk["sort"], RP.node_readoff(xn, F, Xe[:, 0], 1, "sort")[0])   # ... of the one F
    uniq = np.array([len(np.unique(r)) == 21 for r in xn])
    assert uniq.any() and np.allclose(byk["sort"][uniq], by_hand[uniq], atol=1e-12)       # sort of F when the nodes are distinct
    # the whole suite: adding the A8a arm costs the same forward rows as A2 alone (loss pass and E1)
    y = X[:, 0] + 0.1 * RNG.randn(len(X))
    idx = np.arange(len(X))
    folds = [(idx[idx % 2 != f], idx[idx % 2 == f]) for f in range(2)]
    tot = []
    for reps in (dict(pava="A2"), dict(pava="A2", sort="A8a")):
        c1, s1 = _counted(base)
        EN.run_repair_suite("T", "reg", 1, folds, X, y, cat, [("a", 0, 1)], lambda Xt, yt, c1=c1: c1, "A1", reps, probe=30, dominance=False)
        tot.append(sum(s1))
    assert tot[0] == tot[1]


# ------------------------------------------------------------------------------------------------------------ item 3: A15
def test_a15_g_is_identical_for_permuted_rows_a_row_alone_and_the_row_repeated():
    X, base = _stub()
    g = EN.a15_predictor(base, X, [0, 1], [1, -1], 7)
    Xq = X[:20]
    v = g(Xq)
    perm = RNG.permutation(20)
    assert np.array_equal(g(Xq[perm]), v[perm])
    for i in (0, 7, 19):
        assert np.array_equal(g(Xq[i:i + 1]), v[i:i + 1])
        assert np.array_equal(g(np.repeat(Xq[i:i + 1], 6, axis=0)), np.repeat(v[i:i + 1], 6))
    assert np.array_equal(g(np.vstack([Xq[:5], X[100:130], Xq[5:]]))[[0, 4, 35, 49]], v[[0, 4, 5, 19]])   # batch position and size do not matter


def test_a15_references_are_fixed_per_fold_and_feature_and_change_with_fold_feature_and_tag():
    X, _ = _stub()
    a = EN.a15_refs(X, [0, 1], 7)
    assert a[0].shape == (K.A15_N_REF,) and np.all(np.diff(a[0]) >= 0)
    assert all(np.array_equal(a[c], EN.a15_refs(X, [0, 1], 7)[c]) for c in (0, 1))
    assert not np.array_equal(a[0], EN.a15_refs(X, [0, 1], 8)[0]) and not np.array_equal(a[0], a[1])
    assert not np.array_equal(a[0], EN.a15_refs(X, [0, 1], 7, tag=1)[0]) and not np.array_equal(EN.a15_refs(X, [0], 7, 1)[0], EN.a15_refs(X, [0], 7, 2)[0])


def test_a15_monotone_toy_is_unchanged():
    n = 120
    X = RNG.rand(n, 3)
    f = lambda Z: 2.0 * Z[:, 0] - Z[:, 1] + 0.1 * Z[:, 2]  # noqa: E731   increasing in 0, decreasing in 1
    g = EN.a15_predictor(f, X, [0, 1], [1, -1], 3)
    assert np.allclose(g(X[:30]), f(X[:30]), atol=1e-12)
    sh = EN.A15Shared(f, X, [0, 1], [1, -1], 3)
    assert np.allclose(sh.predict_with_parts(X[:30])[0], f(X[:30]), atol=1e-12)
    g1 = EN.a15_predictor(f, X, [0], [1], 3)                                            # R = 1 on a monotone path is the identity
    assert np.allclose(g1(X[:30]), f(X[:30]), atol=1e-12)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_a15_shared_equals_the_unshared_predictor_exactly_on_the_stub(k):
    X, base = _stub()
    cols, signs = [0, 1, 2][:k], [1, -1, 1][:k]
    Xe = X[:10]
    g = EN.a15_predictor(base, X, cols, signs, 11)
    sh = EN.A15Shared(base, X, cols, signs, 11)
    pr, pt = sh.predict_with_parts(Xe)
    assert np.array_equal(pr, g(Xe))
    for c in cols:
        xg = _grid(X, Xe, c, np.zeros(4, bool))
        own = EN.curves(base, Xe, c, xg)
        assert np.array_equal(sh.curve(Xe, c, xg, own, pt), EN.curves(g, Xe, c, xg)), (k, c)


def test_a15_e1_read_forward_rows():
    X, base = _stub()
    Xe = X[:6]
    for k in (1, 2, 3):
        cols, signs = list(range(k)), [1] * k
        counted, seen = _counted(base)
        sh = EN.A15Shared(counted, X, cols, signs, 5)
        _, pt = sh.predict_with_parts(Xe)
        seen.clear()
        xg = _grid(X, Xe, 0, np.zeros(4, bool))
        sh.curve(Xe, 0, xg, EN.curves(base, Xe, 0, xg), pt)
        assert sum(seen) == 6 * 22 * K.A15_N_REF * (k - 1), k                           # k = 1: zero extra rows (references come from the loss pass)


# ------------------------------------------------------------------------------------------------------------ item 2: stop rule
def _suite_args(n=160, d=3):
    X = RNG.rand(n, d)
    y = X[:, 0] + 0.1 * RNG.randn(n)
    idx = np.arange(n)
    return X, y, [(idx[idx % 2 != f], idx[idx % 2 == f]) for f in range(2)]


def test_stop_rule_raises_on_an_injected_mismatch_at_seed_0_only_and_k1_zero_rule(monkeypatch):
    X, y, folds = _suite_args()
    stub = lambda Xt, yt: (lambda Z: Z[:, 0] + 0.5 * np.sin(12 * Z[:, 0]) + 0.1 * Z[:, 1])  # noqa: E731
    cat = np.zeros(3, bool)
    ok = EN.run_repair_suite("T", "reg", 0, folds, X, y, cat, [("a", 0, 1)], stub, "A1", dict(pava="A2", sort="A8a", a15="A15a"), probe=30, dominance=False)
    assert {r["arm"] for r in ok} >= {"A2", "A8a", "A15a"}
    real = EN.readoff_grid
    monkeypatch.setattr(EN, "readoff_grid", lambda *a, **k: real(*a, **k) + 0.3)
    with pytest.raises(RuntimeError, match="STOP RULE"):
        EN.run_repair_suite("T", "reg", 0, folds, X, y, cat, [("a", 0, 1)], stub, "A1", dict(pava="A2"), probe=30, dominance=False)
    with pytest.raises(RuntimeError, match="STOP RULE"):                                # at k = 2 as well (condition ii at every k)
        EN.run_repair_suite("T", "reg", 0, folds, X, y, cat, [("a", 0, 1), ("b", 1, 1)], stub, "A1", dict(pava="A2"), probe=30)
    EN.run_repair_suite("T", "reg", 1, folds, X, y, cat, [("a", 0, 1)], stub, "A1", dict(pava="A2"), probe=30, dominance=False)   # seed 1: not run
    monkeypatch.setattr(EN, "readoff_grid", real)
    orig = EN.A15Shared
    monkeypatch.setattr(EN, "A15Shared", type("Bad", (orig,), dict(curve=lambda s, *a, **k: orig.curve(s, *a, **k) + 1e-2)))
    with pytest.raises(RuntimeError, match="STOP RULE"):
        EN.run_repair_suite("T", "reg", 0, folds, X, y, cat, [("a", 0, 1)], stub, "A1", dict(a15="A15a"), probe=30, dominance=False)


def test_stop_rule_condition_i_needs_exactly_zero_violations_for_a2_and_a5_at_k1():
    xg = np.tile(np.linspace(0, 1, 22), (5, 1))
    Xe = np.zeros((5, 2))
    bad = lambda Z: np.sin(40 * Z[:, 0])  # noqa: E731   non-monotone unshared predictor, shared value equal to it
    Fu = EN.curves(bad, Xe, 0, xg)
    with pytest.raises(RuntimeError, match="not exactly 0"):
        EN._stop_check("A2", "a", 0, 1, xg, Fu, bad, Xe, K.E1_TOLERANCE, None, 1)
    EN._stop_check("A8a", "a", 0, 1, xg, Fu, bad, Xe, K.E1_TOLERANCE, None, 1)           # only A2 and A5 carry the zero rule
    EN._stop_check("A2", "a", 0, 1, xg, Fu, bad, Xe, K.E1_TOLERANCE, None, 2)            # and only at k = 1
    good = lambda Z: Z[:, 0]  # noqa: E731
    Fg = EN.curves(good, Xe, 0, xg)
    EN._stop_check("A2", "a", 0, 1, xg, Fg, good, Xe, K.E1_TOLERANCE, None, 1)
    EN._stop_check("A2", "a", 0, 1, xg, Fg + 0.4 * K.E1_TOLERANCE * np.ptp(Fg, axis=1)[:, None], good, Xe, K.E1_TOLERANCE, None, 1)   # inside tolerance
    with pytest.raises(RuntimeError, match="differ"):
        EN._stop_check("A2", "a", 0, 1, xg, Fg + 2 * K.E1_TOLERANCE * np.ptp(Fg, axis=1)[:, None], good, Xe, K.E1_TOLERANCE, None, 1)


def test_old_unshared_predictors_still_exist_and_the_suite_reproduces_them_end_to_end():
    X, y, folds = _suite_args(d=3)
    base = lambda Xt, yt: (lambda Z: np.sin(9 * Z[:, 0]) + Z[:, 1] * Z[:, 2])  # noqa: E731
    cat = np.zeros(3, bool)
    feats = [("a", 0, 1), ("b", 1, -1)]
    rows = EN.run_repair_suite("T", "reg", 0, folds, X, y, cat, feats, base, "A1", dict(pava="A2", sort="A8a", a15="A15a"), probe=40)
    from endpoints import curve_vpr, loss
    for arm, mk in (("A2", lambda p, Xt, f: EN.compose_additive_repair(p, Xt, cat, [0, 1], [1, -1], "pava")),
                    ("A8a", lambda p, Xt, f: EN.compose_additive_repair(p, Xt, cat, [0, 1], [1, -1], "sort")),
                    ("A15a", lambda p, Xt, f: EN.a15_predictor(p, Xt, [0, 1], [1, -1], f))):
        pairs = viol = 0
        pr = []
        for f, (tr, te) in enumerate(folds):
            Xp = X[te][EN.probe_rows(f, len(te), 40)]
            g = mk(base(X[tr], y[tr]), X[tr], f)
            pr.append(g(Xp))
            xg = EN.knn_grid(X[tr], Xp, 0, cat)[:20]
            m = curve_vpr(xg, EN.curves(g, Xp[:20], 0, xg), 1, K.E1_TOLERANCE)
            pairs += m["pairs"]; viol += m["viol_pairs"]
        yy = np.concatenate([y[te][EN.probe_rows(f, len(te), 40)] for f, (_, te) in enumerate(folds)])
        got = {(r["metric"], r["feature"]): r["value"] for r in rows if r["arm"] == arm}
        assert got[("loss", "")] == pytest.approx(loss("reg", yy, np.concatenate(pr)), abs=1e-12), arm
        assert got[("vpr", "a")] == pytest.approx(viol / pairs, abs=1e-12), arm


# ------------------------------------------------------------------------------------------------------------ dev tables (LightGBM, CPU)
def _dev_fit(task):
    import lightgbm as lgb
    cls = lgb.LGBMRegressor if task == "reg" else lgb.LGBMClassifier

    def fit(Xtr, ytr):
        m = cls(n_estimators=50, num_leaves=15, learning_rate=0.2, verbose=-1, n_jobs=2, random_state=0).fit(Xtr, ytr)
        return (lambda Z: m.predict(np.asarray(Z, float))) if task == "reg" else (lambda Z: m.predict_proba(np.asarray(Z, float))[:, 1])
    return fit


@pytest.mark.parametrize("tid", ["37", "44977"])
def test_shared_equals_naive_on_dev_tables_within_1e12(tid):
    pytest.importorskip("lightgbm")
    pytest.importorskip("pyarrow")
    if not (DEV / f"dataset_{tid}.pq").is_file():
        pytest.skip("development table not in the pilot cache")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import smoke_c02 as SM
    tb, _ = SM.load_dev(tid)
    X, y, task, cat = tb["X"], tb["y"], tb["task"], tb["cat"]
    j = tb["names"].index(SM.DEV[tid]["signs"][0][0])
    j2 = tb["names"].index(SM.DEV[tid]["signs"][1][0]) if len(SM.DEV[tid]["signs"]) > 1 else next(c for c in range(X.shape[1]) if c != j and not cat[c])
    from sklearn.model_selection import KFold
    tr, te = next(iter(KFold(5, shuffle=True, random_state=0).split(X)))
    predict = _dev_fit(task)(X[tr], y[tr])
    Xtr, Xe = X[tr], X[te][:20]
    clip = task == "clf"
    for cols, signs in (([j], [1]), ([j, j2], [1, 1])):
        byk, parts = EN.node_multi_predict(predict, Xtr, cat, cols, signs, ["pava", "sort"], Xe, clip=clip)
        for kind in ("pava", "sort"):
            g = EN.compose_additive_repair(predict, Xtr, cat, cols, signs, kind, clip=clip)
            assert np.max(np.abs(byk[kind] - g(Xe))) <= 1e-12, (tid, cols, kind)
            for c in cols:
                xg = EN.knn_grid(Xtr, Xe, c, cat)
                sh = EN.node_grid_curves(predict, Xtr, cat, cols, signs, ["pava", "sort"], c, Xe, xg, parts, clip=clip)[kind]
                assert np.max(np.abs(sh - EN.curves(g, Xe, c, xg))) <= 1e-12, (tid, cols, kind, c)
        a15 = EN.a15_predictor(predict, Xtr, cols, signs, 3)
        sh15 = EN.A15Shared(predict, Xtr, cols, signs, 3)
        pr, pt = sh15.predict_with_parts(Xe)
        assert np.max(np.abs(pr - a15(Xe))) <= 1e-12
        xg = EN.knn_grid(Xtr, Xe, cols[0], cat)
        assert np.max(np.abs(sh15.curve(Xe, cols[0], xg, EN.curves(predict, Xe, cols[0], xg), pt) - EN.curves(a15, Xe, cols[0], xg))) <= 1e-12


# ------------------------------------------------------------------------------------------------------------ items 4 and 5, roster
def _t(task="reg", n=140, name="T1"):
    r = np.random.RandomState(0)
    X = r.randn(n, 4)
    z = X[:, 0] - 0.5 * X[:, 1] + 0.3 * r.randn(n)
    return dict(key=name, task=task, X=X, y=(z if task == "reg" else (z > 0)).astype(float), names=["a", "b", "c", "d"], cat=np.zeros(4, bool))


SG = [dict(table_id="T1", feature="a", sign="+", verdict="VERIFIED"), dict(table_id="T1", feature="b", sign="-", verdict="VERIFIED"),
      dict(table_id="T2", feature="a", sign="+", verdict="VERIFIED"), dict(table_id="TB", feature="a", sign="+", verdict="CONFLICT"),
      dict(table_id="TB", feature="b", sign="-", verdict="UNVERIFIED")]
OPTS = dict(K=2, fast=True, max_folds=1)


@pytest.fixture()
def stub_tfm(monkeypatch):
    monkeypatch.setattr(M, "make_tabpfn", lambda task, ne=2, rs=0: M.StubTFM(task, ne, rs))
    monkeypatch.setattr(M, "make_tabicl", lambda task, ne=8, rs=0: M.StubTFM(task, ne, rs))


def _run(item, tier, table_id, tmp_path=None):
    t = _t(name=table_id)
    return EX.execute_unit(RO.Unit(table_id, tier, "D" if tier == "A" else "", 0, item), t, SG, "cpu", probe=20, opts=OPTS, out_dir=tmp_path)[0]


def test_a13r_a15a_has_no_e1_rows_at_k2_but_keeps_loss_and_k1_e1(stub_tfm):
    r2 = _run("a13", "A", "T1")
    a15 = [r for r in r2["rows"] if r["arm"] == "A13r_a15"]
    assert {r["metric"] for r in a15} == {"loss"}                                       # k = 2: loss only (no vpr, vpr_mass, e1b_rate)
    assert {"vpr", "e1b_rate", "loss"} <= {r["metric"] for r in r2["rows"] if r["arm"] == "A13r_pava"}
    assert {"vpr", "loss"} <= {r["metric"] for r in r2["rows"] if r["arm"] == "A13r_a16_a05"}
    r1 = _run("a13", "A", "T2")
    assert {"vpr", "loss"} <= {r["metric"] for r in r1["rows"] if r["arm"] == "A13r_a15"}   # k = 1: read in full, free under items 1 and 3


def test_tier_b_runs_a2_a5_a8_only_no_a15_a16_a13r(stub_tfm):
    for it, must, banned in (("tfm_grid", {"A2", "A8a"}, ("A15a", "A16a")), ("gbdt_lgb", {"A5", "A8b"}, ("A15b", "A16b"))):
        rb = _run(it, "B", "TB")
        got = {r["arm"].split("_a")[0] if r["arm"].startswith("A16") else r["arm"] for r in rb["rows"]}
        assert must <= got and not any(b in got for b in banned), (it, got)
        ra = _run(it, "A", "T1")
        assert all(b in {r["arm"].split("_a")[0] if r["arm"].startswith("A16") else r["arm"] for r in ra["rows"]} for b in banned)   # tier A unchanged
    cfg = RO.load_config(Path(__file__).resolve().parents[1] / "main_config.json")
    b_units = [u for dev in ("cuda", "cpu") for u in RO.work_plan(cfg, dev) if u.tier == "B"]
    assert b_units and all(u.seed == 0 for u in b_units)
    assert not any(u.item == "a13" for u in b_units)
    for u in b_units:
        assert not set(RO.item_arms(u.item, "B")) & set(RO.TIER_B_EXCLUDED_ARMS)
    assert {"A2", "A8a"} <= set(RO.item_arms("tfm_grid", "B")) and {"A5", "A8b"} <= set(RO.item_arms("gbdt_lgb", "B"))
    assert "A15a" in RO.item_arms("tfm_grid", "A") and "A13r" in RO.item_arms("a13", "A")


def test_a15_stability_item_is_exploratory_schedules_only_the_five_smallest_tier_a_tables_and_runs(stub_tfm):
    spec = RO.ITEMS["a15_refseed"]
    assert spec["exploratory"] and spec["arms"] == ["A15a"] and "a15_refseed" in RO.TFM_ITEMS and "a15_refseed" in EX.EXECUTORS
    cfg = RO.load_config(Path(__file__).resolve().parents[1] / "main_config.json")
    ids = [t for t, _ in RO.tier_a_tables(cfg)]
    meta = dict(table_meta={t: dict(n_rows=3000 - 10 * i) for i, t in enumerate(ids)})
    small = RO.smallest_tier_a(cfg, meta)
    assert small == ids[::-1][:K.A15_STABILITY_TABLES] and len(small) == 5
    plan = [u for u in RO.work_plan(cfg, "cuda", meta=meta) if u.item == "a15_refseed"]
    assert {u.table for u in plan} == set(small) and all(u.seed == 0 and u.tier == "A" for u in plan)
    assert not [u for u in RO.work_plan(cfg, "cuda", meta=None) if u.item == "a15_refseed"]           # sizes unknown: not scheduled
    assert not [u for u in RO.work_plan(cfg, "cuda", meta=meta, exploratory=False) if u.item == "a15_refseed"]
    rec = _run("a15_refseed", "A", "T1")
    assert {r["arm"] for r in rec["rows"]} == {"A15a_ref1", "A15a_ref2"} and {"loss", "vpr"} <= {r["metric"] for r in rec["rows"]}
    assert not EN.a15_refs(_t()["X"], [0], 3, 1)[0].tolist() == EN.a15_refs(_t()["X"], [0], 3, 2)[0].tolist()


def test_own_index_nan_aware_am05a():
    """AM-05a: own_index agrees with np.sort / searchsorted when the sorted path holds NaN (reference or own value)."""
    xg = np.array([[1.0, 2.0, 3.0, np.nan, np.nan], [1.0, 2.0, 3.0, 4.0, np.nan]])
    assert EN.own_index(xg, np.array([2.0, np.nan])).tolist() == [1, 4]
    xs = np.array([[0.5, 1.0, 2.0, 3.0]])
    assert EN.own_index(xs, np.array([2.0])).tolist() == [2]
    refs = np.sort(np.array([3.0, np.nan, 1.0]))
    assert int(EN._own_pos(refs, 2.0)) == int(EN.own_index(np.sort(np.array([[3.0, np.nan, 1.0, 2.0]]), axis=1), np.array([2.0]))[0])


def test_stop_check_admits_base_batch_noise_but_not_logic_error_am05b():
    """AM-05b: batch-size noise of the base model is admitted up to STOP_RULE_BATCH_MULT x d0; a logic offset far above it still raises."""
    rs = np.random.RandomState(0)
    Xe = rs.rand(5, 2)
    xg = np.sort(rs.rand(5, 21), axis=1)

    def f(X):
        return 0.01 * X[:, 0] + 0.001 * X[:, 1]       # nearly flat rows: 1e-3 x range is about 1e-5

    def noisy(X):                                      # batch-size dependent noise of order 1e-4 (TabPFN on GPU)
        return f(X) + (1e-4 if len(X) > 200 else 0.0)

    big = np.vstack([Xe, rs.rand(300, 2)])
    Fbase_big = EN.curves(noisy, big, 0, np.vstack([xg, np.sort(rs.rand(300, 21), axis=1)]))[:5]
    Fshared = Fbase_big                                # an identity "repair": shared = base in the big batch
    with pytest.raises(RuntimeError, match="STOP RULE"):
        EN._stop_check("A8a", "a", 0, 1, xg, Fshared, noisy, Xe, K.E1_TOLERANCE, None, 2)               # frozen rule: fires on noise
    EN._stop_check("A8a", "a", 0, 1, xg, Fshared, noisy, Xe, K.E1_TOLERANCE, None, 2, predict=noisy, base_shared=Fbase_big)
    with pytest.raises(RuntimeError, match="STOP RULE"):
        EN._stop_check("A8a", "a", 0, 1, xg, Fshared + 0.05, noisy, Xe, K.E1_TOLERANCE, None, 2, predict=noisy, base_shared=Fbase_big)
    EN._stop_check("A8a", "a", 0, 1, xg, EN.curves(f, Xe, 0, xg), f, Xe, K.E1_TOLERANCE, None, 2,
                   predict=f, base_shared=EN.curves(f, Xe, 0, xg))                                       # deterministic: d0 = 0


def test_stop_check_d0_ceiling_am06(capsys):
    """AM-06 (GATE AM05 R2): base batch noise above STOP_RULE_D0_MAX_REL x the base span stops the unit; d0 is printed (R1)."""
    rs = np.random.RandomState(1)
    Xe = rs.rand(5, 2)
    xg = np.sort(rs.rand(5, 21), axis=1)

    def f(X):
        return X[:, 0]

    Fb = EN.curves(f, Xe, 0, xg)
    EN._stop_check("A8a", "a", 0, 1, xg, Fb, f, Xe, K.E1_TOLERANCE, None, 2, predict=f, base_shared=Fb)
    assert "stop-check d0" in capsys.readouterr().out
    with pytest.raises(RuntimeError, match="AM-06"):
        EN._stop_check("A8a", "a", 0, 1, xg, Fb, f, Xe, K.E1_TOLERANCE, None, 2, predict=f, base_shared=Fb + 0.5)


def test_stop_check_batch_position_noise_am07():
    """AM-07: a base model whose output depends on the row's position in its 128-row batch (identical inputs at another offset) is admitted
    through the shifted-batch probe; the grid-only d0 of AM-05 would be 0 here and the check would fire."""
    rs = np.random.RandomState(2)
    Xe = rs.rand(5, 2)
    xg = np.sort(rs.rand(5, 21), axis=1)

    def f(X):                                          # near-flat along feature 0, row levels spread by feature 1 (span about 1)
        X = np.asarray(X, float)
        return 0.01 * X[:, 0] + X[:, 1]

    def pos(X):                                        # +1e-4 on rows at positions >= 105 of every 128-row block
        X = np.asarray(X, float)
        return f(X) + 1e-4 * ((np.arange(len(X)) % 128) >= 105)

    def unshared(X):                                   # identical inputs predicted 30 rows later in the batch
        X = np.asarray(X, float)
        return pos(np.vstack([X[:30], X]))[30:]

    Fb = EN.curves(pos, Xe, 0, xg)
    with pytest.raises(RuntimeError, match="STOP RULE"):
        EN._stop_check("A8a", "a", 0, 1, xg, Fb, unshared, Xe, K.E1_TOLERANCE, None, 2)
    EN._stop_check("A8a", "a", 0, 1, xg, Fb, unshared, Xe, K.E1_TOLERANCE, None, 2, predict=pos, base_shared=Fb)
    with pytest.raises(RuntimeError, match="STOP RULE"):
        EN._stop_check("A8a", "a", 0, 1, xg, Fb + 0.005, unshared, Xe, K.E1_TOLERANCE, None, 2, predict=pos, base_shared=Fb)


def test_k1_zero_rule_admits_noise_dip_only_with_measured_d0_am08():
    """AM-08: condition (i) at k = 1. A noise-sized dip in the unshared A2 curve is admitted when the base model's batch noise d0 > 0 is measured;
    with d0 = 0 (deterministic model) the frozen exact rule applies; a dip far above 10 x d0 still stops."""
    rs = np.random.RandomState(3)
    Xe = rs.rand(5, 2)
    xg = np.sort(rs.rand(5, 21), axis=1)

    def f(X):
        X = np.asarray(X, float)
        return 0.001 * X[:, 0] + X[:, 1]       # per grid step about 5e-5, so a 2e-4 dip is a violation at tol

    def pos(X):
        X = np.asarray(X, float)
        return f(X) + 1e-4 * ((np.arange(len(X)) % 128) >= 105)

    def dip(eps):
        def g(X):
            X = np.asarray(X, float)
            out = f(X)
            out[10::21] -= eps          # one interior grid point per row dips by eps (21 grid points per row)
            return out
        return g

    Fb = EN.curves(pos, Xe, 0, xg)
    EN._stop_check("A2", "a", 0, 1, xg, EN.curves(dip(2e-4), Xe, 0, xg), dip(2e-4), Xe, K.E1_TOLERANCE, None, 1, predict=pos, base_shared=Fb)
    with pytest.raises(RuntimeError, match="not exactly 0"):
        EN._stop_check("A2", "a", 0, 1, xg, EN.curves(dip(2e-4), Xe, 0, xg), dip(2e-4), Xe, K.E1_TOLERANCE, None, 1)          # d0 = 0: frozen
    with pytest.raises(RuntimeError, match="not exactly 0"):
        EN._stop_check("A2", "a", 0, 1, xg, EN.curves(dip(5e-3), Xe, 0, xg), dip(5e-3), Xe, K.E1_TOLERANCE, None, 1, predict=pos, base_shared=Fb)
