import json
from pathlib import Path

import pytest

import data_loader as DL
import roster as RO
import run_main as RM

CFG = RO.load_config(Path(__file__).resolve().parents[1] / "main_config.json")
QUIET = dict(log=lambda *a: None)


def test_config_has_14_tier_a_tables_and_no_data_rows():
    a = RO.tier_a_tables(CFG)
    assert len(a) == 14 and sum(c == "D" for _, c in a) == 5 and sum(c == "B" for _, c in a) == 9
    assert [t for t, _ in a][-1] == "UCI-304" and [t for t, _ in a][:3] == ["196", "982", "1050"]
    assert len(set(RO.tier_b_tables(CFG))) == len(CFG["tier_b_ids"]) and RO.tier_b_tables(CFG) == RO.tier_b_tables(CFG)


def test_device_split_and_seed_rules():
    cpu = RO.work_plan(CFG, "cpu")
    gpu = RO.work_plan(CFG, "cuda")
    assert cpu and gpu and not {u.item for u in cpu} & {u.item for u in gpu}
    assert all(RO.item_device(u.item) == "cpu" for u in cpu) and all(RO.item_device(u.item) == "gpu" for u in gpu)
    assert not any(u.item == "a13" and u.tier == "B" for u in gpu)                       # cut c3
    assert all(u.seed == 0 for u in cpu + gpu if u.tier == "B")                          # tier B seed 0
    assert {u.seed for u in gpu if u.item == "tfm_grid" and u.tier == "A"} == {0, 1, 2}
    assert not any(u.item == "gpu_pending" for u in gpu)                                 # G1-G5 need owner approval
    assert any(u.item == "gpu_pending" for u in RO.work_plan(CFG, "cuda", include_pending=True))
    assert {u.table for u in gpu if u.item == "e1_grid41"} == set(CFG["tier_a"]["D"])    # cut c2


def test_run_order_tier_a_first_then_tier_b():
    plan = RO.work_plan(CFG, "cpu")
    tiers = [u.tier for u in plan]
    assert tiers == sorted(tiers)
    assert plan[0].table == "196"


def test_tfm_items_follow_single_device_switch_f4():
    assert any(u.item == "tfm_grid" for u in RO.work_plan(CFG, "cpu", tfm_device="cpu"))
    assert not any(u.item == "tfm_grid" for u in RO.work_plan(CFG, "cuda", tfm_device="cpu"))


def test_gpu_never_scheduled_on_default_launch():
    assert all(RO.item_device(u.item) == "cpu" for u in RO.work_plan(CFG, "cpu"))


def test_device_lock_and_mixed_device_detection(tmp_path):
    RM.check_device_lock(tmp_path, "cuda", meta_fn=lambda d: dict(tfm_device=d, torch="x"))
    assert RM.check_device_lock(tmp_path, "cuda")["torch"] == "x"
    with pytest.raises(RM.DeviceLockError):
        RM.check_device_lock(tmp_path, "cpu")
    (tmp_path / "results").mkdir()
    for dev, item in (("cuda", "tfm_grid"), ("cpu", "a13")):
        (tmp_path / "results" / f"1050__s0__{item}.json").write_text(json.dumps(dict(item=item, table="1050", seed=0, device=dev, rows=[])))
    assert RM.mixed_device_table_seeds(tmp_path) == [("1050", 0)]


def mini_plan():
    return [RO.Unit("1050", "A", "D", s, "gbdt_lgb") for s in (0, 1, 2)]


def test_resume_skips_done_and_one_item_stops(tmp_path):
    calls = []

    def ex(u):
        calls.append(u.key)
        return dict(rows=[])
    r1 = RM.run_plan(mini_plan(), ex, tmp_path, one_item=True, only_ported=True, **QUIET)
    assert r1["status"] == "one_item" and calls == ["1050__s0__gbdt_lgb"]
    r2 = RM.run_plan(mini_plan(), ex, tmp_path, only_ported=True, **QUIET)
    assert calls == ["1050__s0__gbdt_lgb", "1050__s1__gbdt_lgb", "1050__s2__gbdt_lgb"]
    assert r2["skipped"] == ["1050__s0__gbdt_lgb"] and r2["status"] == "complete"
    RM.run_plan(mini_plan(), ex, tmp_path, only_ported=True, **QUIET)
    assert len(calls) == 3


class Boom(Exception):
    def __init__(self, kind):
        super().__init__(kind)
        self.kind = kind


def test_memcap_recorded_never_retried_and_free_ram_exit(tmp_path):
    seq = iter(["cap", "free"])

    def ex(u):
        k = next(seq, None)
        if k:
            raise Boom(k)
        return dict(rows=[])
    r = RM.run_plan(mini_plan(), ex, tmp_path, only_ported=True, **QUIET)
    assert r["memcap"] == ["1050__s0__gbdt_lgb"] and r["status"] == "free_ram"
    assert "memcap_exceeded" in json.loads((tmp_path / "results" / "1050__s0__gbdt_lgb.json").read_text())
    r2 = RM.run_plan(mini_plan(), ex, tmp_path, only_ported=True, **QUIET)
    assert "1050__s0__gbdt_lgb" in r2["skipped"] and set(r2["done"]) == {"1050__s1__gbdt_lgb", "1050__s2__gbdt_lgb"}


def test_error_is_logged_not_retried_and_unported_refused(tmp_path):
    def bad(u):
        raise ValueError("x")
    r = RM.run_plan(mini_plan()[:1], bad, tmp_path, only_ported=True, **QUIET)
    assert r["errors"] and r["status"] == "errors"
    r = RM.run_plan(mini_plan()[:1], lambda u: dict(rows=[]), tmp_path, only_ported=True, **QUIET)
    assert r["skipped"] and not r["done"]
    with pytest.raises(SystemExit):
        RM.run_plan([RO.Unit("1050", "A", "D", 0, "ebm")], bad, tmp_path, ported=("gbdt_lgb",), **QUIET)   # the refusal still works for an unported item
    assert set(RO.EXECUTORS_PORTED) == set(RO.ITEMS)                                                      # S15: every roster item has an executor


def test_blocked_by_needs(tmp_path):
    u = RO.Unit("1050", "A", "D", 0, "fact_students")
    assert RM.blocked_by(tmp_path, u) == ["fact_labels_tfm"]
    r = RM.run_plan([u], lambda x: dict(rows=[]), tmp_path, ported=("fact_students",), **QUIET)
    assert r["blocked"] == [u.key]


def test_dry_run_and_main_refuses_without_after_freeze(tmp_path, capsys):
    assert RM.main(["--dry-run", "--out", str(tmp_path)]) == 0
    assert "units" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        RM.main(["--out", str(tmp_path), "--only-ported"])


# ---------------------------------------------------------------- loader guard (plan s9)
def test_loader_raises_before_freeze_without_touching_files(monkeypatch, tmp_path):
    import pandas as pd

    def boom(*a, **k):
        raise AssertionError("file access before the freeze")
    monkeypatch.setattr(pd, "read_parquet", boom)
    with pytest.raises(DL.FreezeError):
        DL.load_table(CFG, "1050", 0)
    with pytest.raises(DL.FreezeError):
        DL.load_table(CFG, "1050", 0, after_freeze=True, root=tmp_path)   # flag but no freeze file


def _write_meta(root, tm, capped=()):
    p = root / CFG["table_meta_file"]
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(dict(table_meta=tm, capped_tables=list(capped))), encoding="utf-8")


def test_table_meta_lives_outside_the_frozen_config():
    assert "table_meta" not in CFG and "capped_tables" not in CFG
    assert CFG["table_meta_file"] == "analysis/revamp/main/table_meta.json"
    assert (Path(__file__).resolve().parents[1] / "table_meta.json").is_file()


def test_missing_or_incomplete_table_meta_refuses(tmp_path):
    with pytest.raises(DL.FreezeError):
        DL.read_table_meta(CFG, root=tmp_path)                       # file absent
    with pytest.raises(DL.FreezeError):
        DL.check_table_meta(CFG, ["77"], root=tmp_path)
    _write_meta(tmp_path, {"77": dict(oid=77, task="reg", target="t")})
    DL.check_table_meta(CFG, ["77"], root=tmp_path)                  # complete: passes
    with pytest.raises(DL.FreezeError):
        DL.check_table_meta(CFG, ["77", "78"], root=tmp_path)        # id 78 missing
    (tmp_path / CFG["freeze_file"]).parent.mkdir(parents=True)
    (tmp_path / CFG["freeze_file"]).write_text("frozen")
    with pytest.raises(DL.FreezeError):
        DL.load_table(CFG, "78", 0, after_freeze=True, root=tmp_path)


def test_loader_needs_meta_even_after_freeze(tmp_path):
    f = tmp_path / CFG["freeze_file"]
    f.parent.mkdir(parents=True)
    f.write_text("frozen")
    with pytest.raises(DL.FreezeError):
        DL.load_table(CFG, "1050", 0, after_freeze=True, root=tmp_path)   # table_meta not filled by the data-steward


def test_loader_loads_synthetic_table_after_freeze(tmp_path):
    pd = pytest.importorskip("pandas")
    pytest.importorskip("pyarrow")
    import numpy as np
    cfg = CFG
    _write_meta(tmp_path, {"77": dict(oid=77, task="reg", target="t")})
    (tmp_path / CFG["freeze_file"]).parent.mkdir(parents=True)
    (tmp_path / CFG["freeze_file"]).write_text("frozen")
    (tmp_path / CFG["data_dir"]).mkdir(parents=True)
    pd.DataFrame(dict(a=np.random.randn(30), b=np.random.randn(30), t=np.random.randn(30))).to_parquet(tmp_path / CFG["data_dir"] / "dataset_77.pq")
    tb = DL.load_table(cfg, "77", 0, after_freeze=True, root=tmp_path)
    assert tb["X"].shape == (30, 2) and tb["names"] == ["a", "b"]


def test_memory_limits_tfm_gpu_class_p3_02():
    """P3-02: TFM items on the GPU get the teacher cap (4 GB, launch at >= 4.5 GB free); CPU arm and TFM-on-CPU keep 2.5 GB (s10.13)."""
    gpu = dict(cap_gb=4.0, launch_free_gb=4.5, min_free_gb=1.0)   # AM-04: 4.5 GB at launch, 1.0 GB floor during the unit
    for it in RO.TFM_ITEMS:
        assert RO.memory_limits(it, RO.item_device(it, "cuda")) == gpu, it
    cpu_items = [i for i in RO.ITEMS if i not in RO.TFM_ITEMS]
    for it in cpu_items:
        assert RO.memory_limits(it, RO.item_device(it, "cuda"))["cap_gb"] == 2.5, it
    for it in RO.TFM_ITEMS:
        if RO.ITEMS[it].get("mem") != "teacher":
            assert RO.memory_limits(it, RO.item_device(it, "cpu"))["cap_gb"] == 2.5, it
    assert RO.memory_limits("tfm_grid", "gpu")["cap_gb"] == 4.0


def test_jitter_runs_first_at_seed0_on_every_table_on_the_tfm_device_p3_05():
    for tfm in ("cuda", "cpu"):
        plan = RO.work_plan(CFG, tfm, tfm_device=tfm)
        tables = {(u.table, u.tier) for u in plan}
        assert len(tables) == 14 + len(CFG["tier_b_ids"])                  # every tier A and tier B table
        for t, tier in tables:
            seq = [u for u in plan if u.table == t]
            assert seq[0].item == "jitter" and seq[0].seed == 0, (t, tfm)  # first unit of the table, seed 0
            assert [u for u in seq if u.item == "jitter"] == [seq[0]]     # once per table
    # the jitter item is a TFM item: it follows the single TFM device switch and is absent from the other device's launch
    assert "jitter" in RO.TFM_ITEMS and RO.item_device("jitter", "cuda") == "gpu" and RO.item_device("jitter", "cpu") == "cpu"
    assert not any(u.item == "jitter" for u in RO.work_plan(CFG, "cpu", tfm_device="cuda"))


# ---------------------------------------------------------------- environment guard (S15-B1 task 5)
def test_environment_matches_the_lock_and_mismatches_are_reported(tmp_path):
    assert RM.check_environment() == []                      # the run environment equals requirements.lock today
    lock = tmp_path / "l.lock"
    lock.write_text("numpy==1.0.0\ninterpret-core==0.7.8\n# c\n-e c:/x\nfoo @ file:///y\n", encoding="utf-8")
    fake = {"numpy": "1.0.0", "interpret-core": "0.7.8", "torch": "2.0", "pandas": None}
    bad = RM.check_environment(lock, packages=("numpy", "interpret", "torch", "pandas"), installed=lambda n: fake.get(n))
    assert bad == ["torch: installed 2.0, absent from the lock", "pandas: not installed, lock None"]
    bad = RM.check_environment(lock, packages=("numpy",), installed=lambda n: "1.0.1")
    assert bad == ["numpy: installed 1.0.1, lock 1.0.0"]
    assert set(RM.GUARDED_PACKAGES) == {"tabpfn", "tabicl", "torch", "lightgbm", "xgboost", "catboost", "interpret", "numpy", "pandas", "scikit-learn"}


def test_confirmatory_launch_refuses_on_environment_mismatch(monkeypatch, tmp_path):
    monkeypatch.setattr(RM, "check_environment", lambda *a, **k: ["tabpfn: installed 9.9, lock 10.0.0"])
    with pytest.raises(SystemExit, match="environment differs"):
        RM.main(["--out", str(tmp_path), "--after-freeze", "--only-ported"])


def test_launch_check_am04():
    """AM-04: a GPU-class unit starts only at >= 4.5 GB free; during the unit the floor is 1.0 GB; the CPU class is unchanged."""
    import pytest
    from models import MemGuard
    lim = RO.memory_limits("tfm_grid", "cuda")
    RM.launch_check(lim, free_gb=4.6)
    with pytest.raises(MemGuard) as e:
        RM.launch_check(lim, free_gb=4.4)
    assert e.value.kind == "free"
    assert lim["min_free_gb"] == 1.0 and lim["cap_gb"] == 4.0
    cpu_item = next(i for i in RO.ITEMS if i not in RO.TFM_ITEMS)
    cpu = RO.memory_limits(cpu_item, "cpu")
    assert cpu["min_free_gb"] == 0.5 and cpu["cap_gb"] == 2.5


def test_sim_limits_am09(monkeypatch, tmp_path):
    """AM-09: the --sim branch applies the GPU class on cuda (4 GB cap, launch at >= 4.5 GB, floor 1.0 GB) and the CPU class on cpu,
    checks free RAM before fitting, and sets the guard's environment variables before execute_sim runs."""
    import os
    import pytest
    import executors
    from models import MemGuard
    assert RM.sim_limits("cuda") == RO.memory_limits("tfm_grid", "cuda")
    assert RM.sim_limits("cpu") == dict(cap_gb=2.5, launch_free_gb=0.5, min_free_gb=0.5)
    seen = {}
    real_launch_check = RM.launch_check

    def fake_sim(device):
        seen.update(device=device, cap=os.environ.get("C02_USS_CAP_GB"), floor=os.environ.get("C02_FREE_MIN_GB"))
        return dict(rows=[])
    monkeypatch.setattr(executors, "execute_sim", fake_sim)
    monkeypatch.setattr(RM, "check_device_lock", lambda out, dev: None)
    monkeypatch.setattr(RM, "launch_check", lambda lim, free_gb=None: seen.setdefault("lim", lim))
    monkeypatch.delenv("C02_USS_CAP_GB", raising=False)
    monkeypatch.delenv("C02_FREE_MIN_GB", raising=False)
    assert RM.main(["--sim", "--device", "cuda", "--out", str(tmp_path)]) == 0
    assert seen["device"] == "cuda" and seen["cap"] == "4.0" and seen["floor"] == "1.0" and seen["lim"]["launch_free_gb"] == 4.5
    rec = json.loads(next((tmp_path / "results").glob("*e7_sim*.json")).read_text(encoding="utf-8"))
    assert rec["memory_limits"]["cap_gb"] == 4.0
    with pytest.raises(MemGuard):
        real_launch_check(RM.sim_limits("cuda"), free_gb=4.4)
