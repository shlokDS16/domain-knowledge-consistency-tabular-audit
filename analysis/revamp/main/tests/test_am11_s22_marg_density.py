"""AM-11 staged tests, S22: sensitivity (i) hooks (grid_fn, roster items, executors), sensitivity (ii) density pass, the floors helper and the unit list.
Toy data only; no held-out table, no GPU model (TabPFN is the models.StubTFM stub)."""
from __future__ import annotations

import importlib.util
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from am11_paths import MAIN, REF, STAGE  # noqa: E402
sys.path.insert(0, str(MAIN))
sys.path.insert(0, str(STAGE))

import am11_copy_floors as CF  # noqa: E402
import am11_density_pass as DP  # noqa: E402
import am11_sens as SE  # noqa: E402
import am11_units as UN  # noqa: E402
import engine as EN  # noqa: E402  (staged)
import executors as EX  # noqa: E402  (staged)
import models as M  # noqa: E402  (staged)
import roster as RO  # noqa: E402  (staged)
from endpoints import curve_vpr  # noqa: E402

CFG = RO.load_config(MAIN / "main_config.json")
NEW_ITEMS = ("e1_marg_tfm", "e1_marg_lgb")


def _frozen(name, fname):
    spec = importlib.util.spec_from_file_location(name, REF / fname)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod          # dataclasses look the defining module up in sys.modules
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def frozen_engine():
    return _frozen("frozen_engine_s22", "engine.py")


@pytest.fixture(scope="module")
def frozen_roster():
    return _frozen("frozen_roster_s22", "roster.py")


SIGNS = [dict(table_id="T1", feature="a", sign="+", verdict="VERIFIED"), dict(table_id="T1", feature="b", sign="-", verdict="VERIFIED")]
OPTS = dict(K=2, fast=True, max_folds=1)


def toy(n=140, seed=0, nan_col=None):
    r = np.random.RandomState(seed)
    X = r.randn(n, 4)
    y = (X[:, 0] - 0.5 * X[:, 1] + 0.3 * r.randn(n)).astype(float)
    if nan_col is not None:
        X[r.choice(n, 12, replace=False), nan_col] = np.nan
    return X, y


def fit_fn(Xtr, ytr):
    return lambda Z: np.sin(1.5 * Z[:, 0]) - 0.3 * Z[:, 1] + 0.1 * Z[:, 2]


def suite(engine, X, y, **kw):
    folds = EX.make_folds("reg", y, X, 0)
    sink = {}
    rows = engine.run_repair_suite("T1", "reg", 0, folds, X, y, np.zeros(4, bool), [("a", 0, 1), ("b", 1, -1)], fit_fn, "A1", {}, probe=25,
                                   dominance=False, stop_rule=False, curve_sink=sink, **kw)
    return rows, sink, folds


def canon(rows):
    return json.dumps(rows, sort_keys=True, default=float)


# ---------------------------------------------------------------------------------------------------------------- (i) grid_fn
def test_grid_fn_none_is_byte_identical_to_the_frozen_engine(frozen_engine):
    X, y = toy()
    rows_s, sink_s, _ = suite(EN, X, y)
    rows_f, sink_f, _ = suite(frozen_engine, X, y)
    assert canon(rows_s) == canon(rows_f)
    assert sink_s.keys() == sink_f.keys() and all(sink_s[k][0].tobytes() == sink_f[k][0].tobytes() and sink_s[k][1].tobytes() == sink_f[k][1].tobytes() for k in sink_s)
    rows_n, _, _ = suite(EN, X, y, grid_fn=None)
    assert canon(rows_n) == canon(rows_f)
    sig = EN.run_repair_suite.__code__.co_varnames[:EN.run_repair_suite.__code__.co_argcount]
    assert sig[-1] == "grid_fn" and EN.run_repair_suite.__defaults__[-1] is None


def test_grid_fn_marginal_grid_gives_the_quantile_grid_and_changes_the_curves(frozen_engine):
    X, y = toy()
    rows_m, sink_m, folds = suite(EN, X, y, grid_fn=SE.marginal_grid)
    _, sink_k, _ = suite(EN, X, y)
    assert sink_m.keys() == sink_k.keys()
    for (arm, name, f), (xg, F) in sink_m.items():
        c = {"a": 0, "b": 1}[name]
        q = np.quantile(X[folds[f][0], c], np.linspace(0.05, 0.95, 21))
        assert xg.shape == (25, 21) and F.shape == xg.shape and (xg == q[None, :]).all()           # no own value, row independent
        assert sink_k[(arm, name, f)][0].shape == (25, 22)                                           # the primary grid keeps 21 + own value
    assert {r["arm"] for r in rows_m} == {"A1"} and any(r["metric"] == "vpr" for r in rows_m)


def test_grid_fn_is_a_pure_hook_other_metrics_unchanged(frozen_engine):
    """loss rows (probe rows, base predictor) do not depend on the grid."""
    X, y = toy()
    rows_m, _, _ = suite(EN, X, y, grid_fn=SE.marginal_grid)
    rows_k, _, _ = suite(EN, X, y)
    lm = [r for r in rows_m if r["metric"] == "loss"]
    lk = [r for r in rows_k if r["metric"] == "loss"]
    assert lm and canon(lm) == canon(lk)


# ---------------------------------------------------------------------------------------------------------------- (i) roster and executors
def test_roster_items_and_plan_counts():
    assert RO.ITEMS["e1_marg_tfm"]["arms"] == ["A1_marg"] and RO.ITEMS["e1_marg_tfm"]["device"] == "gpu" and RO.ITEMS["e1_marg_tfm"]["scope"] == "A3"
    assert RO.ITEMS["e1_marg_lgb"]["arms"] == ["A3_marg"] and RO.ITEMS["e1_marg_lgb"]["device"] == "cpu" and RO.ITEMS["e1_marg_lgb"]["scope"] == "A3"
    assert "e1_marg_tfm" in RO.TFM_ITEMS and "e1_marg_lgb" not in RO.TFM_ITEMS
    assert set(RO.EXECUTORS_PORTED) == set(RO.ITEMS) and set(EX.EXECUTORS) >= set(RO.ITEMS)
    g = RO.work_plan(CFG, "cuda", items=["e1_marg_tfm"], tfm_device="cuda")
    c = RO.work_plan(CFG, "cpu", items=["e1_marg_lgb"], tfm_device="cuda")
    assert len(g) == 42 and len(c) == 42
    assert {u.tier for u in g + c} == {"A"} and {u.seed for u in g + c} == {0, 1, 2}
    assert len({u.table for u in g}) == 14
    assert RO.work_plan(CFG, "cpu", items=["e1_marg_tfm"], tfm_device="cuda") == []                    # a CPU launch never schedules the GPU item
    assert RO.memory_limits("e1_marg_tfm", RO.item_device("e1_marg_tfm", "cuda"))["cap_gb"] == 4.0   # GPU class as every TFM item
    assert RO.memory_limits("e1_marg_lgb", "cpu")["cap_gb"] == 2.5


@pytest.mark.parametrize("device", ["cuda", "cpu"])
def test_adding_the_items_leaves_the_existing_plan_unchanged(frozen_roster, device):
    new = RO.work_plan(CFG, device, tfm_device="cuda")
    old = frozen_roster.work_plan(CFG, device, tfm_device="cuda")
    assert [u.key for u in new if u.item not in NEW_ITEMS] == [u.key for u in old]
    assert RO.ITEM_ORDER[0] == "jitter"


def test_run_order_jitter_comes_before_every_floor_reader_on_each_table():
    items = ["jitter", "tfm_grid", "e1_marg_tfm", "fact_labels_tfm"]
    plan = RO.work_plan(CFG, "cuda", items=items, tfm_device="cuda")
    for t in {u.table for u in plan}:
        seq = [u for u in plan if u.table == t]
        assert seq[0].item == "jitter" and seq[0].seed == 0, t
    assert [b[0] for b in UN.BLOCKS][:4] == ["C1", "C2", "C3", "C4"]          # C1 (floors) is the first block of the unit list


def test_unit_list_counts_per_block():
    cnt = {b: len(UN.plan_for(CFG, items, tabs, dev)) for b, items, tabs, dev, _ in UN.BLOCKS}
    assert cnt == dict(C1=7, C2=15, C3=15, C4=15, N3=6, N4=6, N5=6, N6=6, N5x=6, N6x=6, S1=42, S2=42)
    gpu = sum(len(UN.plan_for(CFG, i, t, d)) for _, i, t, d, _ in UN.BLOCKS if d == "cuda")
    cpu = sum(len(UN.plan_for(CFG, i, t, d)) for _, i, t, d, _ in UN.BLOCKS if d == "cpu")
    assert (gpu, cpu) == (76, 96)
    ext = UN.plan_for(CFG, ("fact_labels_tfm", "fact_students"), UN.FACT_EXT, "cuda") + UN.plan_for(CFG, ("fact_labels_tfm", "fact_students"), UN.FACT_EXT, "cpu")
    assert {(u.table, u.seed, u.item) for u in ext} == {(t, s, i) for t in UN.FACT_EXT for s in (0, 1, 2) for i in ("fact_labels_tfm", "fact_students")}


def _stub_tfm(monkeypatch):
    monkeypatch.setattr(M, "make_tabpfn", lambda task, ne=2, rs=0: M.StubTFM(task, ne, rs))


def _run(item, tmp):
    X, y = toy()
    tb = dict(key="T1", task="reg", X=X, y=y, names=["a", "b", "c", "d"], cat=np.zeros(4, bool))
    u = RO.Unit("T1", "A", "D", 0, item)
    return EX.execute_unit(u, tb, SIGNS, "cpu", probe=12, opts=OPTS, out_dir=tmp)[0]


def test_executor_e1_marg_tfm_labels_rows_and_saves_marginal_curves(monkeypatch, tmp_path):
    _stub_tfm(monkeypatch)
    rec = _run("e1_marg_tfm", tmp_path)
    assert {r["arm"] for r in rec["rows"]} == {"A1_marg"}
    assert {r["metric"] for r in rec["rows"]} >= {"vpr", "loss"} and {r["feature"] for r in rec["rows"] if r["metric"] == "vpr"} == {"a", "b"}
    z = np.load(tmp_path / "results" / rec["curves_file"])
    xs = [k for k in z.files if k.endswith("__x")]
    assert xs and all(k.startswith("A1_marg__") for k in xs) and all(z[k].shape[1] == 21 for k in xs)
    assert all((z[k] == z[k][0]).all() for k in xs)                                                  # row independent marginal quantiles


def test_executor_e1_marg_lgb_labels_rows_and_saves_marginal_curves(tmp_path):
    pytest.importorskip("lightgbm")
    rec = _run("e1_marg_lgb", tmp_path)
    assert {r["arm"] for r in rec["rows"]} == {"A3_marg"} and any(r["metric"] == "vpr" for r in rec["rows"])
    z = np.load(tmp_path / "results" / rec["curves_file"])
    xs = [k for k in z.files if k.endswith("__x")]
    assert xs and all(k.startswith("A3_marg__") and z[k].shape[1] == 21 for k in xs)


def test_run_main_dry_run_with_the_staged_overlay_lists_42_and_42(tmp_path):
    ov = tmp_path / "analysis" / "revamp" / "main"
    ov.mkdir(parents=True)
    for p in MAIN.glob("*.py"):
        shutil.copyfile(p, ov / p.name)
    shutil.copyfile(MAIN / "main_config.json", ov / "main_config.json")
    for n in ("roster.py", "engine.py", "executors.py", "models.py", "analyze_main.py", "am11_sens.py"):
        shutil.copyfile(STAGE / n, ov / n)

    def dry(items, dev):
        r = subprocess.run([sys.executable, str(ov / "run_main.py"), "--out", str(tmp_path / "o"), "--dry-run", "--device", dev, "--items", items],
                           capture_output=True, text=True, cwd=tmp_path, timeout=120)
        assert r.returncode == 0, r.stderr[-500:]
        lines = [x for x in r.stdout.splitlines() if x.strip()]
        return lines[:-1], lines[-1]
    body, last = dry("e1_marg_tfm", "cuda")
    assert last == "42 units, device=cuda" and len(body) == 42 and all("e1_marg_tfm" in x and "NOT PORTED" not in x for x in body)
    body, last = dry("e1_marg_lgb", "cpu")
    assert last == "42 units, device=cpu" and len(body) == 42 and all("e1_marg_lgb" in x and "NOT PORTED" not in x for x in body)
    assert dry("e1_marg_tfm", "cpu")[1] == "0 units, device=cpu"                                      # no GPU item on a CPU launch
    assert not (tmp_path / "o").exists()                                                             # dry run writes nothing


# ---------------------------------------------------------------------------------------------------------------- floors helper
def test_floors_helper_copies_only_unaffected_tier_a_floors_and_never_overwrites(tmp_path):
    ids = [t for c in CFG["tier_a"].values() for t in c]
    fr, out = tmp_path / "fr", tmp_path / "out"
    (fr / "floors").mkdir(parents=True)
    for t in ids + ["38", "46920"]:
        (fr / "floors" / f"{t}.json").write_text(json.dumps(dict(floor_abs_p99=float(len(t)))))
    before = {p.name: p.read_bytes() for p in (fr / "floors").iterdir()}
    pairs, missing = CF.plan(fr, out, ids)
    assert missing == [] and len(pairs) == 10 and {s.stem for s, _ in pairs} == set(ids) - set(CF.AFFECTED_TIER_A)
    cfgp = tmp_path / "cfg.json"
    cfgp.write_text(json.dumps(CFG))
    assert CF.main(["--frozen", str(fr), "--out", str(out), "--config", str(cfgp)]) == 0
    assert not out.exists()                                                                          # no --apply: nothing written
    (out / "floors").mkdir(parents=True)
    keep = ids[0] if ids[0] not in CF.AFFECTED_TIER_A else ids[-1]
    (out / "floors" / f"{keep}.json").write_text("existing")
    assert CF.main(["--frozen", str(fr), "--out", str(out), "--config", str(cfgp), "--apply"]) == 0
    got = sorted(p.stem for p in (out / "floors").iterdir())
    assert got == sorted(set(ids) - set(CF.AFFECTED_TIER_A)) and not set(got) & set(CF.AFFECTED_TIER_A)
    assert (out / "floors" / f"{keep}.json").read_text() == "existing"
    assert before == {p.name: p.read_bytes() for p in (fr / "floors").iterdir()}


# ---------------------------------------------------------------------------------------------------------------- (ii) density pass
def brute_density(Xtr, Xp, col, xg, cat, m=10, q=0.95):
    """Independent reference: median fill, standardise, squared distance with a 0/1 mismatch per categorical column."""
    med = np.nanmedian(Xtr, axis=0)
    A = np.where(np.isnan(Xtr), med, Xtr)
    mu, sd = A.mean(0), A.std(0)
    sd = np.where(sd == 0, 1, sd)

    def d2(b, braw, a, araw):
        s = 0.0
        for j in range(A.shape[1]):
            if cat[j]:
                s += float(braw[j] != araw[j])
            else:
                s += (((b[j] - mu[j]) / sd[j]) - ((a[j] - mu[j]) / sd[j])) ** 2
        return s
    loo = []
    for i in range(len(A)):
        ds = sorted(d2(A[i], Xtr[i], A[k], Xtr[k]) for k in range(len(A)) if k != i)
        loo.append(ds[m - 1])
    thr = np.quantile(loo, q)
    mask = np.zeros(xg.shape, bool)
    for i in range(len(Xp)):
        for j in range(xg.shape[1]):
            p = Xp[i].copy()
            p[col] = xg[i, j]
            pf = np.where(np.isnan(p), med, p)
            ds = sorted(d2(pf, p, A[k], Xtr[k]) for k in range(len(A)))
            mask[i, j] = ds[m - 1] <= thr
    return mask, thr


def test_density_mask_equals_an_independent_brute_force_reference_with_nan_and_a_categorical_column():
    r = np.random.RandomState(5)
    Xtr = np.column_stack([r.randn(60), r.randn(60), r.randn(60), r.randint(0, 3, 60).astype(float)])
    Xtr[r.choice(60, 6, replace=False), 2] = np.nan
    cat = np.array([False, False, False, True])
    Xp = np.column_stack([r.randn(4), r.randn(4), r.randn(4), r.randint(0, 3, 4).astype(float)])
    Xp[1, 2] = np.nan
    xg = np.tile(np.array([-1.0, 0.0, 1.0, 4.0, 40.0]), (4, 1))
    ref, thr_ref = brute_density(Xtr, Xp, 0, xg, cat)
    assert np.isclose(SE.density_threshold(Xtr, cat), thr_ref)
    got = SE.density_mask(Xtr, Xp, 0, xg, cat)
    assert (got == ref).all() and not got[:, 4].any() and got.any()


def test_a_nan_grid_value_is_never_a_kept_point():
    r = np.random.RandomState(2)
    Xtr = r.randn(80, 3)
    xg = np.tile(np.array([-0.2, 0.1, np.nan]), (3, 1))
    assert not SE.density_mask(Xtr, r.randn(3, 3), 0, xg, np.zeros(3, bool))[:, 2].any()


def test_dropped_middle_point_makes_its_neighbours_adjacent():
    xg = np.tile(np.arange(8, dtype=float), (3, 1))
    F = np.tile(np.array([0.0, 1.0, 2.0, 1.5, 2.5, 3.0, 4.0, 5.0]), (3, 1))   # the only decrease is on the pair (2 -> 3)
    full = curve_vpr(xg, F, +1, 1e-3)
    mask = np.ones_like(xg, bool)
    mask[:, 3] = False
    kept = SE.curve_vpr_density(xg, F, +1, mask, 1e-3)
    assert (full["pairs"], full["viol_pairs"]) == (21, 3)
    assert (kept["pairs"], kept["viol_pairs"]) == (18, 0)              # 7 points kept: pairs (2,4) and (4,5) are formed; the dropped point is removed, not skipped over
    mask2 = np.ones_like(xg, bool)
    mask2[:, 2] = False                                                # dropping the high end of the decrease: (1 -> 3) is now the pair, 1.0 -> 1.5 rises
    assert SE.curve_vpr_density(xg, F, +1, mask2, 1e-3)["viol_pairs"] == 0


def _unit_inputs(seed=0, probe=30, nan_own=False):
    X, y = toy(n=200, seed=3, nan_col=None)
    if nan_own:                                                       # NaN in the constrained column "a" itself (the 196 horsepower situation)
        X[np.random.RandomState(9).choice(200, 70, replace=False), 0] = np.nan
    rows, sink, folds = suite(EN, X, y)
    feats = [("a", 0, 1), ("b", 1, -1)]
    curves = {}
    for (arm, name, f), (xg, F) in sorted(sink.items(), key=lambda kv: (kv[0][1], kv[0][2])):
        curves.setdefault(name, []).append((xg, F))
    saved = {r["feature"]: r["value"] for r in rows if r["metric"] == "vpr"}
    fold_inputs = [(X[tr], X[te][EN.probe_rows(seed * 100 + f, len(te), 25)]) for f, (tr, te) in enumerate(folds)]
    return X, feats, curves, saved, fold_inputs


def test_density_unit_selfcheck_reproduces_the_saved_rows_and_infinite_threshold_changes_nothing():
    X, feats, curves, saved, fold_inputs = _unit_inputs()
    cat = np.zeros(4, bool)
    r, bad = DP.density_unit("T1", 0, "A1", feats, fold_inputs, curves, cat, None, {}, saved_vpr=saved)
    assert bad == [] and {x["arm"] for x in r} == {"A1_dens"} and {x["metric"] for x in r} == {"vpr", "pairs", "dropped_share"}
    ds = [x["value"] for x in r if x["metric"] == "dropped_share"]
    assert all(0.0 <= v <= 1.0 for v in ds)
    thr = {f: np.inf for f in range(len(fold_inputs))}
    r_all, bad = DP.density_unit("T1", 0, "A1", feats, fold_inputs, curves, cat, None, thr, saved_vpr=saved)
    for x in r_all:
        if x["metric"] == "vpr":
            assert x["value"] == pytest.approx(saved[x["feature"]], abs=1e-15, nan_ok=True)
        if x["metric"] == "dropped_share":
            assert x["value"] == 0.0


def test_density_unit_threshold_is_shared_across_features_and_a_wrong_probe_set_raises():
    X, feats, curves, saved, fold_inputs = _unit_inputs()
    cat = np.zeros(4, bool)
    thr = {}
    DP.density_unit("T1", 0, "A1", feats, fold_inputs, curves, cat, None, thr, selfcheck=False)
    assert sorted(thr) == list(range(len(fold_inputs))) and all(np.isfinite(v) and v > 0 for v in thr.values())
    wrong = [(Xtr, Xp[::-1] + 0.123) for Xtr, Xp in fold_inputs]
    with pytest.raises(RuntimeError, match="not the saved ones"):
        DP.density_unit("T1", 0, "A1", feats, wrong, curves, cat, None, {}, selfcheck=False)


def test_density_unit_selfcheck_flags_a_mismatch():
    X, feats, curves, saved, fold_inputs = _unit_inputs()
    bad_saved = {k: (v + 0.25 if np.isfinite(v) else 0.5) for k, v in saved.items()}
    _, bad = DP.density_unit("T1", 0, "A1", feats, fold_inputs, curves, np.zeros(4, bool), None, {}, saved_vpr=bad_saved)
    assert {b["feature"] for b in bad} == {"a", "b"}


def test_density_unit_accepts_probe_rows_with_a_nan_own_value_and_treats_them_as_the_frozen_code_does():
    """196 horsepower: a probe row can have a NaN own value; its saved grid row then holds NaN. The integrity check is NaN-aware (NaN == NaN there only);
    the NaN grid cell is never a kept point (density_mask), exactly as the frozen curve_vpr drops it (dedup_rows sorts NaN last, np.diff > 0 is False)."""
    X, feats, curves, saved, fold_inputs = _unit_inputs(nan_own=True)
    cat = np.zeros(4, bool)
    assert sum(int(np.isnan(Xp[:, 0]).sum()) for _, Xp in fold_inputs) >= 1          # precondition: the probe sets do contain a NaN own value
    r, bad = DP.density_unit("T1", 0, "A1", feats, fold_inputs, curves, cat, None, {}, saved_vpr=saved)
    assert bad == []
    thr = {f: np.inf for f in range(len(fold_inputs))}
    r_all, bad = DP.density_unit("T1", 0, "A1", feats, fold_inputs, curves, cat, None, thr, saved_vpr=saved)
    assert bad == []                                                                  # all-kept pass reproduces the saved rows (NaN own value included)
    nan_share = float(np.mean(np.concatenate([~np.isfinite(xg).ravel() for xg, _ in curves["a"]])))
    got = {x["metric"]: x["value"] for x in r_all if x["feature"] == "a"}
    assert nan_share > 0 and got["dropped_share"] == pytest.approx(nan_share, abs=1e-12)
    # the NaN own-value grid cell is dropped under the mask and under the frozen code alike: same pairs as the saved computation
    xg0, F0 = curves["a"][0]
    nanrow = int(np.where(~np.isfinite(xg0).all(1))[0][0])
    mk = SE.density_mask(fold_inputs[0][0], fold_inputs[0][1], 0, xg0, cat, thr=np.inf)
    assert (mk[nanrow] == np.isfinite(xg0[nanrow])).all()
    full, kept = curve_vpr(xg0, F0, +1, 1e-3), SE.curve_vpr_density(xg0, F0, +1, mk, 1e-3)
    assert (full["pairs"], full["viol_pairs"]) == (kept["pairs"], kept["viol_pairs"])
    # a wrong probe set still raises with NaN own values present
    wrong = [(Xtr, Xp[::-1] + 0.123) for Xtr, Xp in fold_inputs]
    with pytest.raises(RuntimeError, match="not the saved ones"):
        DP.density_unit("T1", 0, "A1", feats, wrong, curves, cat, None, {}, selfcheck=False)


# ---------------------------------------------------------------------------------------------------------------- S23: density reading B (D0030)
_NAN = np.nan
_G_XG = np.array([[0, 1, 2, 3, 4, 5, 6, 7], [0, 1, 2, 3, 4, 5, 6, 7], [7, 6, 5, 4, 3, 2, 1, 0], [0, 1, 1, 3, 4, _NAN, 6, 7.]])
_G_F = np.array([[0, 1, 2, 1.2, 2.5, 3, 2.9, 5], [5, 4, 3, 2, 1, 0, 0.5, 0.2], [0, 1, 2, 1.5, 3, 4, 3.9, 6], [0, 2, 2, 1, 3, 4, 2, 5.]])
_G_MK = np.array([[1, 1, 1, 0, 1, 1, 1, 1], [1, 0, 1, 1, 0, 1, 1, 1], [1, 1, 0, 1, 1, 1, 0, 1], [1, 1, 1, 1, 0, 1, 1, 1]], bool)
# golden values of reading A, computed with the staged code BEFORE reading B was added (S23, 2026-12-01)
_GOLD_A = dict(n_rows=4, n_incl=3, n_excl=1, n_flat=0, flat_share=0.0, pairs=16, viol_pairs=10, rows_any=3, mass_sum=2.0700000000000003, vpr=0.625,
               mass=0.12937500000000002, excl_share=0.25)


def test_reading_a_is_unchanged_golden_toy_values():
    assert SE.curve_vpr_density(_G_XG, _G_F, +1, _G_MK, 1e-3) == _GOLD_A                         # exact equality, no tolerance
    assert DP.pooled([(_G_XG, _G_F), (_G_XG[:2], _G_F[:2])], +1, 1e-3, None, [_G_MK, _G_MK[:2]]) == (27, 15)
    assert DP.pooled([(_G_XG, _G_F), (_G_XG[:2], _G_F[:2])], -1, 1e-3, 0.001, [_G_MK, _G_MK[:2]]) == (27, 12)
    assert DP.pooled([(_G_XG, _G_F), (_G_XG[:2], _G_F[:2])], +1, 1e-3, None, [_G_MK, _G_MK[:2]], reading="A") == (27, 15)


def test_reading_b_with_all_points_kept_equals_reading_a_and_the_frozen_pairs():
    allk = np.ones_like(_G_XG, bool)
    allk &= np.isfinite(_G_XG)                                                                  # a NaN grid cell is never kept (density_mask)
    for sign in (+1, -1):
        for floor in (None, 0.001):
            full = curve_vpr(_G_XG, _G_F, sign, 1e-3, flat_abs_floor=floor)
            a = SE.curve_vpr_density(_G_XG, _G_F, sign, allk, 1e-3, flat_abs_floor=floor)
            b = SE.curve_vpr_density_b(_G_XG, _G_F, sign, allk, 1e-3, flat_abs_floor=floor)
            assert b == full == a
    parts = [(_G_XG, _G_F), (_G_XG[:2], _G_F[:2])]
    assert DP.pooled(parts, +1, 1e-3, None, [allk, allk[:2]], reading="B") == DP.pooled(parts, +1, 1e-3, None)


def test_reading_b_toy_curve_dropping_one_interior_point_removes_two_pairs_while_a_bridges_them():
    xg = np.tile(np.arange(10, dtype=float), (3, 1))
    F = np.tile(np.array([0.0, 2.0, 3.0, 1.0, 2.5, 4.0, 5.0, 6.0, 7.0, 8.0]), (3, 1))          # one decrease, on the pair (2 -> 3): 3.0 -> 1.0
    mask = np.ones_like(xg, bool)
    mask[:, 3] = False                                                                         # drop the low point itself
    full = curve_vpr(xg, F, +1, 1e-3)
    a = SE.curve_vpr_density(xg, F, +1, mask, 1e-3)
    b = SE.curve_vpr_density_b(xg, F, +1, mask, 1e-3)
    assert (full["pairs"], full["viol_pairs"]) == (27, 3)                                      # 9 pairs per row, 1 violating
    # A: 9 kept points, 8 pairs per row; the bridge 3.0 -> 2.5 (points 2 and 4) decreases by 0.5 > 1e-3 * 8: 1 of 8 violates; 3 rows: 3 of 24
    assert (a["pairs"], a["viol_pairs"], a["vpr"]) == (24, 3, 0.125)
    # B: the pairs (2,3) and (3,4) are gone, nothing bridges; 7 pairs per row, none violates: 0 of 21
    assert (b["pairs"], b["viol_pairs"], b["vpr"]) == (21, 0, 0.0)
    assert b["pairs"] == a["pairs"] - 3                                                        # one bridged pair per row is not formed under B
    mask2 = np.ones_like(xg, bool)
    mask2[:, 6] = False                                                                        # a drop away from the decrease: B loses two pairs, keeps the violation
    b2, a2 = SE.curve_vpr_density_b(xg, F, +1, mask2, 1e-3), SE.curve_vpr_density(xg, F, +1, mask2, 1e-3)
    assert (b2["pairs"], b2["viol_pairs"]) == (21, 3) and (a2["pairs"], a2["viol_pairs"]) == (24, 3)


def test_reading_b_treats_a_nan_own_value_row_as_reading_a_does():
    """s10.3: the NaN own-value grid cell is dropped by dedup_rows and is never a kept point; it is not a pair endpoint under A or B."""
    x = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, _NAN]], float)
    F = np.array([[0, 1, 2, 3, 4, 5, 6, 7, 8, 99.0]])                                          # the NaN-x cell carries a wild value that must never count
    mk = np.isfinite(x)
    full = curve_vpr(x, F, +1, 1e-3)
    assert full["pairs"] == 8
    assert SE.curve_vpr_density(x, F, +1, mk, 1e-3) == full and SE.curve_vpr_density_b(x, F, +1, mk, 1e-3) == full
    mk2 = mk.copy()
    mk2[0, 4] = False
    assert SE.curve_vpr_density(x, F, +1, mk2, 1e-3)["pairs"] == 7 and SE.curve_vpr_density_b(x, F, +1, mk2, 1e-3)["pairs"] == 6
    # through the pass: a table whose probe rows have a NaN own value; all-kept B reproduces the saved rows and A rows are identical with and without B
    X, feats, curves, saved, fold_inputs = _unit_inputs(nan_own=True)
    cat = np.zeros(4, bool)
    thr = {f: np.inf for f in range(len(fold_inputs))}
    rb = []
    r_b, bad = DP.density_unit("T1", 0, "A1", feats, fold_inputs, curves, cat, None, thr, saved_vpr=saved, rows_b=rb)
    r_plain, _ = DP.density_unit("T1", 0, "A1", feats, fold_inputs, curves, cat, None, thr, saved_vpr=saved)
    assert bad == [] and json.dumps(r_b) == json.dumps(r_plain) and {x_["metric"] for x_ in rb} == {"vpr_B", "pairs_B"}
    for x_ in rb:
        if x_["metric"] == "vpr_B":
            assert x_["value"] == pytest.approx(saved[x_["feature"]], abs=1e-15, nan_ok=True)
    pa = {x_["feature"]: x_["value"] for x_ in r_b if x_["metric"] == "pairs"}
    assert {x_["feature"]: x_["value"] for x_ in rb if x_["metric"] == "pairs_B"} == pa         # nothing dropped: same pair counts


def test_density_unit_reading_b_rows_with_a_real_threshold_never_exceed_a_pairs_and_leave_a_rows_untouched():
    X, feats, curves, saved, fold_inputs = _unit_inputs()
    cat = np.zeros(4, bool)
    rb = []
    r_b, _ = DP.density_unit("T1", 0, "A1", feats, fold_inputs, curves, cat, None, {}, saved_vpr=saved, rows_b=rb)
    r_plain, _ = DP.density_unit("T1", 0, "A1", feats, fold_inputs, curves, cat, None, {}, saved_vpr=saved)
    assert json.dumps(r_b) == json.dumps(r_plain)
    pa = {x["feature"]: x["value"] for x in r_b if x["metric"] == "pairs"}
    pb = {x["feature"]: x["value"] for x in rb if x["metric"] == "pairs_B"}
    assert set(pa) == set(pb) and all(pb[k] <= pa[k] for k in pa)
