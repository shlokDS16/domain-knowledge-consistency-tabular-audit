"""Unit tests of the item executors (S15 port): every item of roster.ITEMS runs once on a tiny synthetic table with tiny models; TFM items use
models.StubTFM. No held-out table, no TabPFN/TabICL weights, no GPU. Tests that need an optional library skip when it is not installed."""
import json
import os

import numpy as np
import pytest

import constants as K
import engine as EN
import executors as EX
import models as M
import roster as RO

SIGNS = [dict(table_id="T1", feature="a", sign="+", verdict="VERIFIED"), dict(table_id="T1", feature="b", sign="-", verdict="VERIFIED"),
         dict(table_id="T2", feature="a", sign="+", verdict="VERIFIED")]
OPTS = dict(K=2, fast=True, max_folds=1)


def table(task="reg", n=140, seed=0, name="T1"):
    r = np.random.RandomState(seed)
    X = r.randn(n, 4)
    z = X[:, 0] - 0.5 * X[:, 1] + 0.3 * r.randn(n)
    y = z if task == "reg" else (z > 0).astype(int)
    return dict(key=name, task=task, X=X, y=y.astype(float), names=["a", "b", "c", "d"], cat=np.zeros(4, bool))


def unit(item, name="T1", tier="A"):
    return RO.Unit(name, tier, "D" if tier == "A" else "", 0, item)


def run(item, tmp, task="reg", name="T1", tier="A", opts=None):
    rec, _ = EX.execute_unit(unit(item, name, tier), table(task, name=name), SIGNS, "cpu", probe=10, opts=opts or OPTS, out_dir=tmp)
    return rec


def arms(rec, metric=None):
    return {r["arm"] for r in rec["rows"] if metric is None or r["metric"] == metric}


@pytest.fixture()
def stub(monkeypatch):
    monkeypatch.setattr(M, "make_tabpfn", lambda task, ne=2, rs=0: M.StubTFM(task, ne, rs))
    monkeypatch.setattr(M, "make_tabicl", lambda task, ne=8, rs=0: M.StubTFM(task, ne, rs))


# ---------------------------------------------------------------------------------------------------------------- plumbing
def test_every_roster_item_has_an_executor():
    assert set(EX.EXECUTORS) >= set(RO.ITEMS) and set(RO.EXECUTORS_PORTED) == set(RO.ITEMS)
    assert RO.ITEMS["jitter"]["scope"] == "AB1" and list(RO.ITEMS)[0] == "jitter"
    assert "gbdt_k64" in RO.ITEMS


def test_signed_features_tier_b_uses_unverified_rows():
    rows = SIGNS + [dict(table_id="T3", feature="a", sign="+", verdict="UNVERIFIED-MISSING-SOURCE")]
    assert EX.signed_features(rows, "T3", ["a", "b"], verified_only=True) == []
    assert EX.signed_features(rows, "T3", ["a", "b"], verified_only=False) == [("a", 0, 1)]


def test_stub_executors_raise_clear_errors(monkeypatch):
    with pytest.raises(EX.OwnerApprovalRequired, match="owner approval"):
        EX.EXECUTORS["gpu_pending"](unit("gpu_pending"), None)
    c = EX.build_ctx(unit("mono_nets"), table(), SIGNS, "cpu", 15, OPTS)
    monkeypatch.setattr(EX.LB, "MAX_FEATURES", 3)   # AM-03: A11b on a table wider than a single lattice allows is a named limitation
    with pytest.raises(EX.NamedLimitation, match=r"2\*\*d kernel"):
        EX.build_fit(c, "A11b")


def test_gpu_pending_through_execute_unit(tmp_path):
    with pytest.raises(EX.OwnerApprovalRequired):
        run("gpu_pending", tmp_path)


# ---------------------------------------------------------------------------------------------------------------- engine additions
def test_flat_floor_excludes_rows_and_reports_share():
    t = table()
    c = EX.build_ctx(unit("gbdt_lgb"), t, SIGNS, "cpu", 15, OPTS)
    fit = lambda X, y: (lambda Z: Z[:, 0] * 1e-9)  # noqa: E731  a numerically flat model
    rows = EN.run_repair_suite("T1", "reg", 0, c.folds, c.X, c.y, c.cat, c.feats, fit, "F", {}, probe=15, flat_floor=1e-6)
    sh = [r["value"] for r in rows if r["metric"] == "flat_share"]
    assert sh and min(sh) == pytest.approx(1.0)


def test_dominance_pairs_are_capped():
    t = table()
    c = EX.build_ctx(unit("gbdt_lgb"), t, SIGNS, "cpu", 60, OPTS)
    fit = lambda X, y: (lambda Z: Z[:, 0] - Z[:, 1])  # noqa: E731
    rows = EN.run_repair_suite("T1", "reg", 0, c.folds, c.X, c.y, c.cat, c.feats, fit, "F", {}, probe=60, max_dom_pairs=7)
    assert any(r["metric"] == "e1b_rate" and r["value"] == 0 for r in rows)
    assert K.MAX_DOMINANCE_PAIRS == 1000 and EN.MAX_DOMINANCE_PAIRS == 1000


def test_a16_only_never_fits_the_full_training_rows():
    c = EX.build_ctx(unit("gbdt_lgb"), table(), SIGNS, "cpu", 10, OPTS)
    sizes = []

    def fit(X, y):
        sizes.append(len(X))
        return lambda Z: Z[:, 0]
    tr_len = len(c.folds[0][0])
    EN.run_repair_suite("T1", "reg", 0, c.folds, c.X, c.y, c.cat, c.feats, fit, "A1", dict(a16="A16a"), probe=10, a16_only=True)
    assert sizes and max(sizes) < tr_len                       # proper-train only (70 %): one TFM instance alive at a time
    sizes.clear()
    EN.run_repair_suite("T1", "reg", 0, c.folds, c.X, c.y, c.cat, c.feats, fit, "A1", dict(pava="A2"), probe=10)
    assert sizes == [tr_len]


def test_curve_sink_collects_base_arm_curves():
    c = EX.build_ctx(unit("gbdt_lgb"), table(), SIGNS, "cpu", 15, OPTS)
    sink = {}
    EN.run_repair_suite("T1", "reg", 0, c.folds, c.X, c.y, c.cat, c.feats, lambda X, y: (lambda Z: Z[:, 0]), "B", {}, probe=15, curve_sink=sink)
    assert {k[0] for k in sink} == {"B"} and all(v[1].shape == v[0].shape for v in sink.values())


def test_grid_41_points():
    t = table()
    xg = EN.knn_grid(t["X"], t["X"][:5], 0, t["cat"], ngrid=41, lo=0.025, hi=0.975)
    assert xg.shape == (5, 42)   # 41 quantiles plus the row's own value


# ---------------------------------------------------------------------------------------------------------------- CPU executors (real small models)
def test_gbdt_lgb_reg_and_clf(tmp_path):
    for task in ("reg", "clf"):
        rec = run("gbdt_lgb", tmp_path, task)
        assert {"A3", "A4", "A5", "A8b", "A15b", "A16b_a05", "A16b_a01"} <= arms(rec, "loss") and "A4" in arms(rec, "vpr")
        assert all(np.isfinite(r["value"]) for r in rec["rows"] if r["metric"] == "loss")
        assert rec["curves_file"] and (tmp_path / "results" / rec["curves_file"]).is_file()
    # a natively constrained LightGBM has zero dominance violations: the harness check of plan s3
    assert [r["value"] for r in rec["rows"] if r["arm"] == "A4" and r["metric"] == "e1b_rate"] == [0.0]


@pytest.mark.parametrize("item,lib,expect", [("gbdt_xgb", "xgboost", {"A6u", "A6"}), ("gbdt_cat", "catboost", {"A17u", "A17"})])
def test_gbdt_families(tmp_path, item, lib, expect):
    pytest.importorskip(lib)
    rec = run(item, tmp_path)
    assert expect <= arms(rec, "loss")
    assert [r["value"] for r in rec["rows"] if r["arm"] == ("A6" if item == "gbdt_xgb" else "A17") and r["metric"] == "e1b_rate"] == [0.0]


def test_baselines_a10_zero_violation_a20_constant(tmp_path):
    rec = run("baselines", tmp_path)
    assert not rec["arm_errors"] and {"A10", "A19", "A20"} <= arms(rec, "loss")
    assert all(r["value"] == 0 for r in rec["rows"] if r["arm"] == "A10" and r["metric"] in ("vpr", "e1b_rate"))
    assert all(r["value"] == 0 for r in rec["rows"] if r["arm"] == "A20" and r["metric"] == "vpr")


def test_ebm_three_arms_and_monotonize(tmp_path):
    pytest.importorskip("interpret")
    rec = run("ebm", tmp_path)
    assert not rec["arm_errors"] and {"A9u", "A9", "A9m"} <= arms(rec, "loss")
    assert all(r["value"] < 1e-9 for r in rec["rows"] if r["arm"] == "A9m" and r["metric"] == "vpr")   # monotonize after fit: per-term isotonic, additive model


def test_mono_nets_runs_a11a_b_c_d_e(tmp_path):   # AM-03: A11b and A11e run through the lattice worker (venv prp4-lattice312)
    pytest.importorskip("monotonenorm")
    pytest.importorskip("pygam")
    import lattice_bridge as LB
    if not os.path.exists(LB.LATTICE_PY):
        pytest.skip("lattice venv not installed")
    rec = run("mono_nets", tmp_path)
    assert not rec["named_limitations"] and not rec["arm_errors"]
    assert {"A11a", "A11b", "A11c", "A11d", "A11e"} <= arms(rec, "loss")
    assert all(r["value"] < 1e-6 for r in rec["rows"] if r["arm"] in ("A11b", "A11e") and r["metric"] == "vpr")   # monotone by construction
    assert all(r["value"] < 1e-6 for r in rec["rows"] if r["arm"] == "A11c" and r["metric"] == "vpr")   # monotone by construction


def test_monodense_reimplementation_is_monotone():
    pytest.importorskip("torch")
    t = table()
    M.configure(seed=0, fast=True)
    f = M.fit_monodense("reg", t["X"], t["y"], [1, -1, 0, 0], dict(lr=3e-3, width=16, depth=3, wd=0.0))
    r = np.random.RandomState(1)
    base = r.randn(200, 4)
    for j, s in ((0, 1), (1, -1)):
        lo, hi = base.copy(), base.copy()
        hi[:, j] += 0.7
        assert (s * (f(hi) - f(lo)) >= -1e-6).all()


def test_deep_realmlp(tmp_path):
    pytest.importorskip("pytabkit")
    rec = run("deep", tmp_path)
    assert not rec["arm_errors"] and "A18" in arms(rec, "loss")


def test_gbdt_k64_prefix_contains_k16():
    a, b = M.space("lgb", False, 16), M.space("lgb", False, 64)
    assert a[:15] == b[:15] and len(b) == 64                      # same Sobol seed and slot 0: K = 16 is a prefix (plan s10.16)


def test_gbdt_k64_executor(tmp_path, monkeypatch):
    pytest.importorskip("xgboost")
    pytest.importorskip("catboost")
    monkeypatch.setattr(EX, "K_CONFIGS_BUDGET", 3)
    rec = run("gbdt_k64", tmp_path)
    assert not rec["arm_errors"] and {"A4_K64", "A6_K64", "A17_K64"} <= arms(rec, "loss")


def test_e9_and_factorial_with_stub_teacher(tmp_path, stub):
    pytest.importorskip("catboost")
    rl = run("fact_labels_tfm", tmp_path)
    assert len(rl["labels"]) == 1 and (tmp_path / "labels" / rl["labels"][0]).is_file()
    rs = run("fact_students", tmp_path)
    assert not rs["arm_errors"], rs["arm_errors"]
    assert {"R0", "R1", "A21", "A22", "A23", "A24"} <= arms(rs, "loss")
    assert all(r["value"] == 0 for r in rs["rows"] if r["arm"] in ("R1", "A22", "A24") and r["metric"] == "e1b_rate")   # student zero is a unit test
    ra = run("e9_ablation", tmp_path)
    assert not ra["arm_errors"] and {"T0n", "T1n"} <= arms(ra, "loss")


def test_factorial_students_need_labels(tmp_path):
    rs = run("fact_students", tmp_path)   # no label file: the TabPFN cells fail with NeedsInput, raw cells still run
    assert "A21" in rs["arm_errors"] and "NeedsInput" in rs["arm_errors"]["A21"] and {"R0", "R1"} <= arms(rs, "loss")


def test_e10_runs_available_arms(tmp_path):
    pytest.importorskip("xgboost")
    pytest.importorskip("catboost")
    pytest.importorskip("interpret")
    pytest.importorskip("monotonenorm")
    pytest.importorskip("pygam")
    rec = run("e10_cp", tmp_path)
    got = arms(rec, "e10_vpr_counterfactual")
    assert {"A4", "A6", "A17", "A9", "A9m", "A11a", "A11b", "A11c", "A11d"} <= got   # A11b added by AM-03 fix F1
    assert "A22" in rec["arm_errors"]   # no TabPFN labels in this run
    assert all(r["value"] < 1e-6 for r in rec["rows"] if r["arm"] == "A4" and r["metric"] == "e10_vpr_insupport")


# ---------------------------------------------------------------------------------------------------------------- TFM executors (stub model)
def test_tfm_grid_and_a13(tmp_path, stub):
    rec = run("tfm_grid", tmp_path)
    assert {"A1", "A2", "A8a", "A15a", "A16a_a05"} <= arms(rec, "loss") and rec["device"] == "cpu" and rec["n_estimators_resolved"] == 1
    # P3-04: E1 of the repairs is read on the deployed predictor; a nonzero value is a reported property, so only finiteness is asserted
    assert all(0.0 <= r["value"] <= 1.0 for r in rec["rows"] if r["arm"] in ("A2", "A8a") and r["metric"] == "vpr")
    r13 = run("a13", tmp_path)
    assert {"A13", "A13r_pava", "A13r_sort", "A13r_a15", "A13r_a16_a05"} <= arms(r13, "loss")


def test_e1_grid41_and_e6_and_e5_arm_names(tmp_path, stub):
    assert arms(run("e1_grid41", tmp_path), "vpr") == {"A1_41"}
    r6 = run("e6_ne", tmp_path)
    assert {"A1_ne1", "A1_ne_default", "A1_rs1", "A1_rs2", "A13_ne1"} <= arms(r6, "vpr") and r6["default_n_estimators_resolved"] == 1
    r5 = run("e5_tfm", tmp_path, opts=OPTS)
    assert {"A1_n100", "A13_n100"} <= arms(r5, "vpr")
    assert not any(a.endswith("_n300") for a in arms(r5))   # 300 > the 112 training rows: skipped, the full size is the base arm


def test_e5_gbdt(tmp_path):
    rec = run("e5_gbdt", tmp_path)
    assert "A3_n100" in arms(rec, "vpr")


def test_jitter_writes_floor_and_other_executors_use_it(tmp_path, stub):
    rec = run("jitter", tmp_path)
    fl = json.loads((tmp_path / "floors" / "T1.json").read_text())
    assert fl["floor_abs_p99"] == rec["floor_abs_p99"] and fl["table"] == "T1" and EX.read_floor(tmp_path, "T1") == rec["floor_abs_p99"]
    assert {"jitter_floor_rel_p99", "jitter_floor_abs_p99", "jitter_floor_above_1e-4"} <= arms(rec) | {r["metric"] for r in rec["rows"]}
    r2 = run("tfm_grid", tmp_path)
    assert r2["flat_floor_used"] == rec["floor_abs_p99"] and any(r["metric"] == "flat_share" for r in r2["rows"])


def test_e1b_joint_checks(tmp_path, stub):
    rec = run("e1b_joint", tmp_path)
    assert {"A1", "A2", "A15a"} <= arms(rec, "e1b_diag_vpr") and {"A1", "A2", "A15a"} <= arms(rec, "e1b_grid_rate")
    one = EX.execute_unit(unit("e1b_joint", "T2"), table(name="T2"), SIGNS, "cpu", probe=15, opts=OPTS, out_dir=tmp_path)[0]
    assert one["rows"] == [] and "not defined" in one["note"]


def test_joint_checks_detect_monotone_and_reversed_functions():
    t = table()
    good = lambda X: X[:, 0] - X[:, 1]    # '+' in a, '-' in b
    bad = lambda X: -X[:, 0] + X[:, 1]
    res = EX.joint_checks({"good": good, "bad": bad}, t["X"], t["X"][:60], [0, 1], [1, -1], 0)
    assert res["good"]["diag_viol"] == 0 and res["good"]["grid_viol"] == 0
    assert res["bad"]["diag_viol"] > 0 and res["bad"]["grid_viol"] > 0
    assert res["good"]["diag_pairs"] == K.E1B_DIAG_ROWS * (K.E1B_DIAG_POINTS - 1)


def test_e7_simulation_stub_models():
    fits = {"A1": lambda X, y: (lambda Z: np.tanh(2 * Z[:, 0])), "A3": lambda X, y: (lambda Z: -Z[:, 0])}
    rec = EX.execute_sim(n_train=(30,), repeats=2, probe=20, fit_models=fits)
    v = {a: np.mean([r["value"] for r in rec["rows"] if r["arm"] == a and r["metric"] == "vpr"]) for a in ("A1_n30", "A3_n30")}
    assert v["A1_n30"] == 0 and v["A3_n30"] > 0.9 and len(rec["rows"]) > 0
    assert {r["repeat"] for r in rec["rows"]} == {0, 1}


def test_run_main_sim_flag(tmp_path, monkeypatch):
    import run_main as RM
    monkeypatch.setattr(EX, "execute_sim", lambda device="cpu": dict(rows=[dict(table="SIM", seed=0, arm="A1_n100", feature="x1", metric="vpr", value=0.0)], device=device))
    monkeypatch.setattr(RM, "check_device_lock", lambda out, dev: None)
    assert RM.main(["--sim", "--out", str(tmp_path)]) == 0
    assert (tmp_path / "results" / "SIM__s0__e7_sim.json").is_file()


# ---------------------------------------------------------------------------------------------------------------- P3-04: E1 on the deployed predictor
def _e1_fixture():
    r = np.random.RandomState(3)
    X = r.randn(90, 2)
    y = r.randn(90)
    folds = [(np.arange(65), np.arange(65, 90))]
    cat = np.zeros(2, bool)
    fit = lambda Xt, yt: (lambda Z: np.sin(4 * Z[:, 0]) + 0.3 * Z[:, 1])  # noqa: E731  non-monotone in column 0
    return X, y, folds, cat, fit


def test_e1_of_repairs_is_read_on_the_deployed_predictor_p3_04():
    from endpoints import curve_vpr
    X, y, folds, cat, fit = _e1_fixture()
    feats = [("a", 0, 1)]
    rows = EN.run_repair_suite("T1", "reg", 0, folds, X, y, cat, feats, fit, "A1", dict(pava="A2", sort="A8a"), probe=25, dominance=False)
    tr, te = folds[0]
    Xtr, Xp = X[tr], X[te][EN.probe_rows(0, len(te), 25)]
    base = fit(Xtr, y[tr])
    xg = EN.knn_grid(Xtr, Xp, 0, cat)
    for kind, arm in (("pava", "A2"), ("sort", "A8a")):
        g = EN.compose_grid_repair(base, Xtr, cat, 0, 1, kind)          # the deployed predictor, rebuilt independently
        m = curve_vpr(xg, EN.curves(g, Xp, 0, xg), 1, K.E1_TOLERANCE)
        got = [r["value"] for r in rows if r["arm"] == arm and r["metric"] == "vpr" and r["feature"] == "a"]
        assert got == [m["viol_pairs"] / m["pairs"]] == [0.0]          # P3-07: exactly 0 at k = 1


def test_e1_deployed_path_calls_the_repaired_predictor_not_the_base(monkeypatch):
    X, y, folds, cat, fit = _e1_fixture()
    seen = []
    real = EN.curves

    def spy(predict, Xq, col, xg):
        seen.append(id(predict))
        return real(predict, Xq, col, xg)
    monkeypatch.setattr(EN, "curves", spy)
    EN.run_repair_suite("T1", "reg", 0, folds, X, y, cat, [("a", 0, 1)], fit, "A1", dict(pava="A2"), probe=10, dominance=False)
    assert len(set(seen)) == 2          # the base predictor and the deployed (composed) A2 predictor


def test_a15_e1_is_the_reshaped_predictor_with_random_references_p3_04():
    from endpoints import curve_vpr
    X, y, folds, cat, fit = _e1_fixture()
    rows = EN.run_repair_suite("T1", "reg", 0, folds, X, y, cat, [("a", 0, 1)], fit, "A1", dict(a15="A15a"), probe=25, dominance=False)
    tr, te = folds[0]
    Xtr, Xp = X[tr], X[te][EN.probe_rows(0, len(te), 25)]
    g = EN.a15_predictor(fit(Xtr, y[tr]), Xtr, [0], [1], 0)
    xg = EN.knn_grid(Xtr, Xp, 0, cat)
    m = curve_vpr(xg, EN.curves(g, Xp, 0, xg), 1, K.E1_TOLERANCE)
    got = [r["value"] for r in rows if r["arm"] == "A15a" and r["metric"] == "vpr" and r["feature"] == "a"]
    assert got == [m["viol_pairs"] / m["pairs"]]
