"""AM-14 tests for run_e4_timing.py (--device cuda). No GPU, no TabPFN, no data table: torch.cuda, nvidia-smi, the data loader and the predictors are mocked.
Staged: research/revamp/design/am14_staging/tests; applied: analysis/revamp/main/tests (the import below then finds the applied script)."""
from __future__ import annotations

import datetime as dt
import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "tools" / "freeze_c02.py").is_file())
sys.path.insert(0, str(ROOT / "analysis" / "revamp" / "main"))
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import run_e4_timing as E  # noqa: E402
try:
    from test_am13_regression_run_e4_timing import rich_unit  # noqa: E402   (staged)
except ImportError:
    from test_run_e4_timing import rich_unit  # noqa: E402   (applied: the AM-13 test file)


# ------------------------------------------------------------------------------------------------------------- cpu path unchanged
def test_cpu_defaults_resolve_to_the_am13_values():
    a = E.resolve_args(E.build_parser().parse_args(["--out", "x"]))
    assert (a.device, a.tfm_max_train, a.reps, a.reps_fast, a.reps_plain, a.batch, a.min_free_gb, a.min_disk_gb, a.seed, a.fold, a.features) == ("cpu", 1200, 3, 11, 7, 128, 4.5, 20.0, 0, 0, "first")
    assert a.arms.split(",") == list(E.DEFAULT_ARMS) and a.labels_dirs == "runs/C02-am11,runs/C02-main"
    assert E.DEFAULT_ARMS == ("A2", "A8a", "A15a", "A16a", "A5", "A8b", "A15b", "A16b", "A4", "A22") and E.EARLY_DEVICE == "cpu"
    frozen_src = (ROOT / "research" / "revamp" / "design" / "am13_staging" / "run_e4_timing.py").read_text(encoding="utf-8")
    for needle in ('"--tfm-max-train", type=int, default=1200', '"--reps", type=int, default=3', '"--reps-fast", type=int, default=11', '"--reps-plain", type=int, default=7'):
        assert needle in frozen_src


def test_cuda_defaults_resolve_to_the_am14_values():
    a = E.resolve_args(E.build_parser().parse_args(["--out", "x", "--device", "cuda"]))
    assert (a.tfm_max_train, a.reps, a.reps_plain, a.min_free_vram_gb, a.vram_fraction) == (None, 5, 11, 4.0, 0.8)
    assert a.arms.split(",") == list(E.TFM_ARMS)


def test_early_device_reads_argv():
    assert E.early_device(["--out", "x"]) == "cpu"
    assert E.early_device(["--device", "cuda", "--out", "x"]) == "cuda"
    assert E.early_device(["--device=cuda"]) == "cuda" and E.early_device(["--device"]) == "cpu"


def _frozen():
    spec = importlib.util.spec_from_file_location("frozen_e4", ROOT / "research" / "revamp" / "design" / "am13_staging" / "run_e4_timing.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_cpu_summary_is_byte_identical_to_the_frozen_script(tmp_path):
    F = _frozen()
    d1, d2 = tmp_path / "staged", tmp_path / "frozen"
    for d in (d1, d2):
        rich_unit(d, "tA", 128, 2.0, 0.0005, 0.0005)
        rich_unit(d, "tC", 128, 90.0, 0.0005, 0.0020, tfm_skipped="n_train 2400 > --tfm-max-train 1200")
        rich_unit(d, "tD", 61, 1.0, 0.0005, 0.0005)
    E.summarise(d1)
    F.summarise(d2)
    for name in ("e4_timing.json", "e4_multiples.csv", "E4_TIMING.md"):
        assert (d1 / name).read_bytes() == (d2 / name).read_bytes(), name


def test_cpu_median_time_is_the_frozen_one():
    F = _frozen()
    c1, c2 = E.Counting(lambda X: X.sum(0)), F.Counting(lambda X: X.sum(0))
    X = np.arange(40.0).reshape(10, 4)
    t1, r1, k1 = E.median_time(c1, X, 3)
    t2, r2, k2 = F.median_time(c2, X, 3)
    assert (len(t1), r1, k1) == (len(t2), r2, k2) == (3, 10, 1)


def test_cpu_preflight_still_refuses_a_visible_cuda_device(tmp_path):
    with pytest.raises(SystemExit, match="CPU only"):
        E.preflight(tmp_path, 0.0, 0.0, dict(torch_cuda_available=True))


# ------------------------------------------------------------------------------------------------------------- never mix devices
def test_refuses_to_mix_devices_in_one_out_dir(tmp_path):
    cpu = tmp_path / "cpu"
    rich_unit(cpu, "tA", 128, 2.0, 0.0005, 0.0005)                 # AM-13 style file: no device field = cpu
    E.check_device_dir(cpu, "cpu")
    with pytest.raises(SystemExit, match="never pooled"):
        E.check_device_dir(cpu, "cuda")
    gpu = tmp_path / "gpu"
    (gpu / "results").mkdir(parents=True)
    (gpu / "results" / "t__s0__f0.json").write_text(json.dumps(dict(device="cuda")))
    E.check_device_dir(gpu, "cuda")
    with pytest.raises(SystemExit, match="never pooled"):
        E.check_device_dir(gpu, "cpu")
    (gpu / "anchors").mkdir()
    (gpu / "anchors" / "a.json").write_text(json.dumps(dict(device="cpu")))
    with pytest.raises(SystemExit):
        E.check_device_dir(gpu, "cuda")
    E.check_device_dir(tmp_path / "empty", "cuda")                 # a new directory is fine


def test_summarise_refuses_a_mixed_directory(tmp_path):
    rich_unit(tmp_path, "tA", 128, 2.0, 0.0005, 0.0005)
    (tmp_path / "results" / "tB__s0__f0.json").write_text(json.dumps(dict(device="cuda", table="tB")))
    with pytest.raises(SystemExit, match="mixes devices"):
        E.summarise(tmp_path)


def test_main_refuses_cpu_run_into_a_gpu_dir_and_the_reverse(tmp_path):
    gpu = tmp_path / "gpu"
    (gpu / "results").mkdir(parents=True)
    (gpu / "results" / "t__s0__f0.json").write_text(json.dumps(dict(device="cuda")))
    with pytest.raises(SystemExit, match="never pooled"):
        E.main(["--out", str(gpu), "--summarise"])
    with pytest.raises(SystemExit, match="never pooled"):
        E.main(["--out", str(gpu), "--dry-run"])
    cpu = tmp_path / "cpu"
    rich_unit(cpu, "tA", 128, 2.0, 0.0005, 0.0005)
    with pytest.raises(SystemExit, match="never pooled"):
        E.main(["--out", str(cpu), "--device", "cuda", "--summarise"])


def test_main_refuses_lightgbm_arms_and_low_reps_on_cuda(tmp_path):
    with pytest.raises(SystemExit, match="LightGBM-family"):
        E.main(["--out", str(tmp_path / "o"), "--device", "cuda", "--arms", "A2,A5"])
    with pytest.raises(SystemExit, match="--reps >= 5"):
        E.main(["--out", str(tmp_path / "o"), "--device", "cuda", "--reps", "3"])
    with pytest.raises(SystemExit, match="--reps-plain >= 11"):
        E.main(["--out", str(tmp_path / "o"), "--device", "cuda", "--reps-plain", "7"])


# ------------------------------------------------------------------------------------------------------------- stop-at
def test_parse_stop_at_and_deadline_rule():
    now = dt.datetime(2026, 12, 4, 10, 30, 0)
    d = E.parse_stop_at("11:10", now)
    assert d == dt.datetime(2026, 12, 4, 11, 10)
    for bad in ("1110", "25:00", "11:61", "", "abc"):
        with pytest.raises(SystemExit):
            E.parse_stop_at(bad, now)
    assert E.would_pass_deadline(now, None, 999) is False
    assert E.would_pass_deadline(now, d, 39 * 60) is False                 # 10:30 + 39 min = 11:09 <= 11:10
    assert E.would_pass_deadline(now, d, 41 * 60) is True                  # 11:11 > 11:10
    assert E.would_pass_deadline(dt.datetime(2026, 12, 4, 11, 11), d, None) is True      # already past, no duration known
    assert E.would_pass_deadline(now, d, None) is False


def _patch_main_for_fake_tables(monkeypatch, tmp_path, fake):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(E, "hardware", lambda device="cpu": dict(torch_cuda_available=True, device=device))
    monkeypatch.setattr(E, "gpu_info", lambda snapshot=None: dict(name="fake", driver="0"))
    monkeypatch.setattr(E, "preflight", lambda *a, **k: dict(fake=True))
    monkeypatch.setattr(E, "check_gpu_locks", lambda holder=None, **k: dict(held_by=holder))
    monkeypatch.setattr(E, "session_environment", lambda: dict(versions={}))
    monkeypatch.setattr(E, "time_table", fake)
    import torch
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a, **k: None, raising=False)


def _rec(t, wall=60.0):
    return dict(table=t, batch=128, n_train=100, wall_s=wall, cells=[], errors={}, plain={}, task="reg", device="cuda")


def test_stop_at_exits_cleanly_before_a_table_that_would_overrun(monkeypatch, tmp_path, capsys):
    done = []

    def fake(t, cfg, sign_rows, a, hw):
        done.append(t)
        return _rec(t, 3600.0)                                             # one table took an hour

    _patch_main_for_fake_tables(monkeypatch, tmp_path, fake)
    monkeypatch.setattr(E, "summarise", lambda *a, **k: None)
    monkeypatch.setattr(E, "parse_stop_at", lambda txt, now=None: dt.datetime.now() + dt.timedelta(minutes=30))
    rc = E.main(["--out", str(tmp_path / "g"), "--device", "cuda", "--tables", "196,982,1510", "--stop-at", "11:10", "--lock-held-by", "X", "--anchor-table", ""])
    out = capsys.readouterr().out
    assert rc == 0 and done == ["196"] and "stopped at deadline; resume with the same command" in out
    assert (tmp_path / "g" / "results" / "196__s0__f0.json").is_file() and not (tmp_path / "g" / "results" / "982__s0__f0.json").exists()
    meta = json.loads(next((tmp_path / "g" / "sessions").glob("*.json")).read_text())
    assert meta["stop_reason"] == "deadline" and meta["tables_done"] == ["196"] and meta["tables_not_run"] == ["982", "1510"] and meta["device"] == "cuda"
    done.clear()                                                           # resume: the existing result is skipped
    monkeypatch.setattr(E, "parse_stop_at", lambda txt, now=None: dt.datetime.now() + dt.timedelta(days=1))
    assert E.main(["--out", str(tmp_path / "g"), "--device", "cuda", "--tables", "196,982,1510", "--stop-at", "23:59", "--lock-held-by", "X", "--anchor-table", ""]) == 0
    assert done == ["982", "1510"]


def test_stop_at_in_the_past_runs_no_table(monkeypatch, tmp_path, capsys):
    done = []
    _patch_main_for_fake_tables(monkeypatch, tmp_path, lambda t, *a: done.append(t) or _rec(t))
    monkeypatch.setattr(E, "summarise", lambda *a, **k: None)
    monkeypatch.setattr(E, "parse_stop_at", lambda txt, now=None: dt.datetime.now() - dt.timedelta(minutes=1))
    assert E.main(["--out", str(tmp_path / "g"), "--device", "cuda", "--tables", "196", "--stop-at", "00:01", "--lock-held-by", "X", "--anchor-table", ""]) == 0
    assert done == [] and "stopped at deadline; resume with the same command" in capsys.readouterr().out


def test_keyboard_interrupt_leaves_no_partial_result_file(monkeypatch, tmp_path, capsys):
    def fake(t, cfg, sign_rows, a, hw):
        if t == "982":
            a.current_rec = dict(table=t, cells=[dict(arm="A2")], errors={})
            raise KeyboardInterrupt("ctrl+break")
        return _rec(t)

    _patch_main_for_fake_tables(monkeypatch, tmp_path, fake)
    monkeypatch.setattr(E, "summarise", lambda *a, **k: None)
    rc = E.main(["--out", str(tmp_path / "g"), "--device", "cuda", "--tables", "196,982,1510", "--lock-held-by", "X", "--anchor-table", ""])
    assert rc == 130 and "no partial result file" in capsys.readouterr().out
    res = sorted(p.name for p in (tmp_path / "g" / "results").iterdir())
    assert res == ["196__s0__f0.json"]                                     # not 982, not 1510, no .tmp
    part = list((tmp_path / "g" / "interrupted").glob("982*.json"))
    assert len(part) == 1 and json.loads(part[0].read_text())["cells"][0]["cell_status"] == "interrupted"
    E.check_device_dir(tmp_path / "g", "cuda")                              # the interrupted file carries the device


def test_atomic_write_never_leaves_a_partial_result(tmp_path, monkeypatch):
    p = tmp_path / "t.json"
    E.atomic_write(p, '{"a": 1}')
    assert p.read_text() == '{"a": 1}' and not list(tmp_path.glob("*.tmp"))
    real = os.replace

    def boom(*a, **k):
        raise OSError("disk")

    monkeypatch.setattr(os, "replace", boom)
    with pytest.raises(OSError):
        E.atomic_write(p, '{"a": 2}')
    monkeypatch.setattr(os, "replace", real)
    assert p.read_text() == '{"a": 1}'                                     # the old file is intact; the leftover temp is not a result
    assert [x.name for x in tmp_path.glob("*.json")] == ["t.json"]


# ------------------------------------------------------------------------------------------------------------- GPU locks
def _locks(tmp_path, md_holder="none", files=None):
    d = tmp_path / "locks"
    d.mkdir(exist_ok=True)
    for name, body in (files or {}).items():
        (d / name).write_text(body)
    md = tmp_path / "GPU_LOCK.md"
    md.write_text(f"# GPU lock\n\nholder: {md_holder}\nlast: x\n")
    return d, md


def test_lock_free_passes_and_any_hold_refuses(tmp_path):
    d, md = _locks(tmp_path)
    assert E.check_gpu_locks(None, d, md)["held_by"] is None
    d2, md2 = _locks(tmp_path / "b" if (tmp_path / "b").mkdir() is None else tmp_path, files={"other.lock": "holder DRR-S18"})
    with pytest.raises(SystemExit, match="lock file"):
        E.check_gpu_locks(None, d2, md2)
    d3, md3 = _locks(tmp_path / "c" if (tmp_path / "c").mkdir() is None else tmp_path, md_holder="DRR-S18")
    with pytest.raises(SystemExit, match="not none"):
        E.check_gpu_locks(None, d3, md3)


def test_lock_held_by_must_match_both_places(tmp_path):
    (tmp_path / "a").mkdir()
    d, md = _locks(tmp_path / "a", md_holder="PRP4-S28", files={"PRP4-S28.lock": "job E4"})
    assert E.check_gpu_locks("PRP4-S28", d, md)["held_by"] == "PRP4-S28"
    (tmp_path / "b").mkdir()
    d, md = _locks(tmp_path / "b", md_holder="DRR-S18", files={"PRP4-S28.lock": "x"})
    with pytest.raises(SystemExit, match="holder is 'DRR-S18'"):
        E.check_gpu_locks("PRP4-S28", d, md)
    (tmp_path / "c").mkdir()
    d, md = _locks(tmp_path / "c", md_holder="PRP4-S28", files={})
    with pytest.raises(SystemExit, match="no lock file"):
        E.check_gpu_locks("PRP4-S28", d, md)
    (tmp_path / "d").mkdir()
    d, md = _locks(tmp_path / "d", md_holder="PRP4-S28", files={"PRP4-S28.lock": "x", "DRR-S18.lock": "y"})
    with pytest.raises(SystemExit, match="another holder"):
        E.check_gpu_locks("PRP4-S28", d, md)
    (tmp_path / "e").mkdir()
    d, md = _locks(tmp_path / "e")
    md.write_text("no holder line here")
    with pytest.raises(SystemExit, match="no `holder:` line"):
        E.check_gpu_locks("PRP4-S28", d, md)


# ------------------------------------------------------------------------------------------------------------- cuda preflight
SNAP = dict(name="GPU", driver="1", total_mb=12288.0, free_mb=11000.0, used_mb=1000.0, procs=[])


def test_cuda_preflight_refusals(tmp_path, monkeypatch):
    monkeypatch.setattr(E, "check_gpu_locks", lambda holder=None, **k: dict(held_by=holder))
    hw = dict(torch_cuda_available=True)
    pf = E.preflight(tmp_path, 0.0, 0.0, hw, device="cuda", min_free_vram_gb=4.0, snapshot=SNAP)
    assert pf["free_vram_gb"] == pytest.approx(10.74, abs=0.01)
    with pytest.raises(SystemExit, match="torch.cuda.is_available"):
        E.preflight(tmp_path, 0.0, 0.0, dict(torch_cuda_available=False), device="cuda", snapshot=SNAP)
    with pytest.raises(SystemExit, match="torch.cuda.is_available"):
        E.preflight(tmp_path, 0.0, 0.0, dict(torch_cuda_available=None), device="cuda", snapshot=SNAP)
    with pytest.raises(SystemExit, match="free VRAM"):
        E.preflight(tmp_path, 0.0, 0.0, hw, device="cuda", min_free_vram_gb=4.0, snapshot=dict(SNAP, free_mb=3000.0))
    with pytest.raises(SystemExit, match="another process is using the GPU"):      # C4: ANY foreign compute process refuses at the start, small or large
        E.preflight(tmp_path, 0.0, 0.0, hw, device="cuda", snapshot=dict(SNAP, procs=[("123", 5000.0)]))
    with pytest.raises(SystemExit, match="another process is using the GPU"):
        E.preflight(tmp_path, 0.0, 0.0, hw, device="cuda", snapshot=dict(SNAP, procs=[("123", 300.0)]))
    with pytest.raises(SystemExit, match="another process is using the GPU"):
        E.preflight(tmp_path, 0.0, 0.0, hw, device="cuda", snapshot=dict(SNAP, procs=[("123", None)]))
    E.preflight(tmp_path, 0.0, 0.0, hw, device="cuda", snapshot=dict(SNAP, procs=[(str(os.getpid()), 900.0)]))      # this process is not foreign
    monkeypatch.setattr(E, "own_pids", lambda: {str(os.getpid()), "777"})
    E.preflight(tmp_path, 0.0, 0.0, hw, device="cuda", snapshot=dict(SNAP, procs=[("777", 900.0)]))                  # nor is a child of this process


def test_gpu_state_excludes_the_own_process_tree_and_flags_foreign(monkeypatch):
    monkeypatch.setattr(E, "own_pids", lambda: {"10", "11"})
    monkeypatch.setattr(E, "nvsmi", lambda: dict(SNAP, procs=[("10", 500.0), ("11", None), ("99", 200.0)]))
    monkeypatch.setattr(E.subprocess, "run", lambda *a, **k: types.SimpleNamespace(stdout="5, 40, 30, 1000, 2000, P0\n"))
    st = E.gpu_state()
    assert st["other_procs"] == [("99", 200.0)] and st["util_pct"] == "5"


def test_cuda_preflight_refuses_when_locks_are_held(tmp_path, monkeypatch):
    d, md = _locks(tmp_path, md_holder="DRR-S18", files={"x.lock": "DRR-S18"})
    monkeypatch.setattr(E, "LOCK_DIR", d)
    monkeypatch.setattr(E, "LOCK_MD", md)
    with pytest.raises(SystemExit, match="lock"):
        E.preflight(tmp_path, 0.0, 0.0, dict(torch_cuda_available=True), device="cuda", snapshot=SNAP)


# ------------------------------------------------------------------------------------------------------------- timing mechanics
def test_median_time_synchronises_around_every_timed_call_and_times_warmup_separately():
    ev = []
    fn = lambda X: ev.append("F") or X.sum()  # noqa: E731
    info = {}
    ts, _, _ = E.median_time(fn, np.ones((20, 2)), 3, warm_rows=20, sync=lambda: ev.append("S"), warm_calls=2, info=info)
    assert ev.count("F") == 2 + 3 and len(ts) == 3 and len(info["warmup_s"]) == 2 and info["warmup_rows"] == 20 and "utc_start" in info and "utc_end" in info
    timed = ev[ev.index("F", ev.index("F") + 1) + 1:]                     # after both warm-ups
    k = [i for i, x in enumerate(timed) if x == "F"]
    assert len(k) == 3 and all(timed[i - 1] == "S" and timed[i + 1] == "S" for i in k)
    assert ev[0] == "S" and ev[1] == "F" and ev[2] == "S"                  # warm-up is bracketed too


# ------------------------------------------------------------------------------------------------------------- time_table on cuda with mocks
class FakeModel:
    def __init__(self, dev):
        self.devices_ = [types.SimpleNamespace(type=dev)]


def _setup_fake_time_table(monkeypatch, tmp_path, model_dev="cuda", oom_arm="A8a"):
    import data_loader
    import executors as EX
    import torch

    n, d = 300, 3
    rng = np.random.RandomState(0)
    X = rng.randn(n, d)
    y = X[:, 0]
    tr, te = np.arange(0, 200), np.arange(200, 300)
    ctx = types.SimpleNamespace(folds=[(tr, te)], X=X, y=y, feats=[("f0", 0, 1)], cat=np.zeros(d, bool), task="reg", mono=[1, 0, 0], K=1, device="cuda")
    monkeypatch.setattr(data_loader, "load_table", lambda *a, **k: {"names": ["a", "b", "c"]})
    monkeypatch.setattr(EX, "build_ctx", lambda *a, **k: ctx)
    model = FakeModel(model_dev)

    def tfm_fit(kind, task, ne, rs, state=None):
        def fit(Xtr, ytr):
            if state is not None:
                state["n_estimators_resolved"] = 2
            return lambda Xq: np.asarray(Xq, float)[:, 0] + (0 * len([model]))
        return fit

    monkeypatch.setattr(EX, "tfm_fit", tfm_fit)

    def repaired(arm, predict, Xtr, cat, cols, signs, task, seed, f):
        if arm == oom_arm:
            def g(Xq):
                raise RuntimeError("CUDA out of memory. Tried to allocate 2.00 GiB")
            return g
        return lambda Xq: predict(Xq) * 1.0

    monkeypatch.setattr(E, "repaired", repaired)
    calls = dict(sync=0, empty=0, reset=0)
    monkeypatch.setattr(E, "cuda_sync", lambda: calls.__setitem__("sync", calls["sync"] + 1))
    monkeypatch.setattr(E, "free_cuda", lambda: calls.__setitem__("empty", calls["empty"] + 1))
    monkeypatch.setattr(E, "gpu_state", lambda: dict(procs=[], other_procs=[], util_pct="1"))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda *a, **k: calls.__setitem__("reset", calls["reset"] + 1), raising=False)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *a, **k: 3 * 2 ** 30, raising=False)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *a, **k: 1 * 2 ** 30, raising=False)
    # the closure of the plain predictor must expose the model object so the device is asserted from the model
    orig = EX.tfm_fit

    def tfm_fit_with_model(kind, task, ne, rs, state=None):
        fit = orig(kind, task, ne, rs, state)

        def fit2(Xtr, ytr):
            f = fit(Xtr, ytr)
            return lambda Xq: (model, f)[1](Xq)
        return fit2

    monkeypatch.setattr(EX, "tfm_fit", tfm_fit_with_model)
    a = types.SimpleNamespace(device="cuda", seed=0, fold=0, batch=64, features="first", arms=["A2", "A8a"], reps=5, reps_fast=11, reps_plain=11, tfm_max_train=None, root=".", out=str(tmp_path),
                              labels_dirs=[], deadline=None, session_id="S1", order_index=3)
    hw = dict(gpu=dict(name="Fake GPU"))
    return a, hw, calls


def test_time_table_cuda_records_device_status_oom_and_continues(monkeypatch, tmp_path):
    a, hw, calls = _setup_fake_time_table(monkeypatch, tmp_path)
    cfg = {}
    rec = E.time_table("tX", cfg, [], a, hw)
    assert rec["device"] == "cuda" and rec["lgb_family_device"] == "cpu" and rec["gpu"]["name"] == "Fake GPU" and rec["session_id"] == "S1" and rec["order_index"] == 3
    a2 = next(c for c in rec["cells"] if c["arm"] == "A2")
    assert a2["cell_status"] == "ok" and a2["device_asserted"] == "cuda" and a2["device_assertion_source"] == "model" and a2["arm_device"] == "cuda"
    assert len(a2["times_s"]) == 5 and len(a2["warmup_s"]) == 2 and a2["peak_gpu_mem_gb"] == 3.0 and a2["warmup_rows"] == 64
    assert [c["arm"] for c in rec["cells"]] == ["A2"]                      # A8a OOM: no cell, error recorded, the run continued
    assert "CUDA_OOM" in rec["errors"]["A8a:f0"] and calls["empty"] == 1
    assert rec["failed_cells"][0]["cell_status"] == "oom" and rec["cell_status_counts"]["oom"] == 1 and rec["cell_status_counts"]["ok"] == 1
    assert len(rec["plain"]["A1"]["times_s"]) == 11 and len(rec["plain"]["A1"]["times_post_s"]) == 11 and rec["contended"] is False
    assert calls["sync"] >= 2 * (11 + 11 + 5) and calls["reset"] >= 3        # synchronize before and after every timed TFM call
    assert rec["tfm_max_train"] is None and "tfm_skipped" not in rec           # full coverage on cuda: no n_train limit


def test_time_table_cuda_device_assertion_failure_is_not_ok(monkeypatch, tmp_path):
    a, hw, calls = _setup_fake_time_table(monkeypatch, tmp_path, model_dev="cpu", oom_arm="none")
    rec = E.time_table("tX", {}, [], a, hw)
    assert all(c["cell_status"] == "error" and c["error_class"] == "device_assertion" for c in rec["cells"]) and rec["cell_status_counts"]["ok"] == 0


def test_time_table_cuda_marks_contended_when_another_process_computes(monkeypatch, tmp_path):
    a, hw, calls = _setup_fake_time_table(monkeypatch, tmp_path, oom_arm="none")
    monkeypatch.setattr(E, "gpu_state", lambda: dict(procs=[("999", None)], other_procs=[("999", None)]))
    rec = E.time_table("tX", {}, [], a, hw)
    assert rec["contended"] is True and all(c["cell_status"] == "contended" for c in rec["cells"])


def test_time_table_deadline_between_arms_raises_without_a_result(monkeypatch, tmp_path):
    a, hw, calls = _setup_fake_time_table(monkeypatch, tmp_path, oom_arm="none")
    a.deadline = dt.datetime.now() - dt.timedelta(seconds=1)
    with pytest.raises(E.DeadlineStop):
        E.time_table("tX", {}, [], a, hw)
    assert a.current_rec["table"] == "tX"                                    # main() writes it to interrupted/, never to results/


def test_cpu_time_table_adds_no_gpu_fields(monkeypatch, tmp_path):
    a, hw, calls = _setup_fake_time_table(monkeypatch, tmp_path, oom_arm="none")
    a.device, a.tfm_max_train, a.reps, a.reps_plain = "cpu", 1200, 2, 2
    rec = E.time_table("tX", {}, [], a, hw)
    assert "device" not in rec and "gpu" not in rec and "failed_cells" not in rec and calls["sync"] == 0 and all("cell_status" not in c for c in rec["cells"])
    assert all("warmup_s" not in c for c in rec["cells"])


# ------------------------------------------------------------------------------------------------------------- cuda summary
def gpu_unit(out, table, order, n_train=500, batch=128, arms=("A2", "A8a", "A15a", "A16a"), mult=10.0, drift=False, sid="S1", status="ok", post=True):
    plain_t = 0.5
    plain = dict(times_s=[plain_t] * 11, t_median_s=plain_t, base_rows_per_call=batch)
    if post:
        plain["times_post_s"] = [plain_t * (3 if drift else 1)] * 11
    cells = []
    for arm in arms:
        cl = dict(arm=arm, feature="f", times_s=[plain_t * mult] * 5, t_median_s=plain_t * mult, base_rows_per_call=21 * batch, denominator="A1", device_asserted="cuda", device_assertion_source="model", device_name="Fake", arm_device="cuda",
                  cell_status=status, reps=5, warmup_s=[1.0, 0.5], peak_gpu_mem_gb=2.0, multiple=mult)
        cl.update(E.cell_diagnostics(cl, plain, batch))
        cells.append(cl)
    rec = dict(table=table, seed=0, fold=0, task="reg", n_train=n_train, batch=batch, device="cuda", session_id=sid, order_index=order, errors={}, plain={"A1": dict(plain, t_median_s=plain_t)}, cells=cells,
               failed_cells=[], plain_device_ok=True, contended=False, gpu=dict(name="Fake"), gpu_peak_mem_gb_table=2.5, hardware=dict(gpu=dict(name="Fake")))
    (Path(out) / "results").mkdir(parents=True, exist_ok=True)
    (Path(out) / "results" / f"{table}__s0__f0.json").write_text(json.dumps(rec))


def test_cuda_summary_coverage_rule_status_and_no_pooling(tmp_path):
    for i, t in enumerate(["1590", "982", "42192", "196", "46919", "1510", "46929"]):
        gpu_unit(tmp_path, t, i, n_train=2400 if t in ("1590", "42192", "46919", "46929") else 300, batch=128 if i != 1 else 61, mult=10.0 + i)
    gpu_unit(tmp_path, "1480", 7, arms=("A2", "A8a"))                       # partial: 2 of 4 arms
    gpu_unit(tmp_path, "1068", 8, status="contended")                       # contended: not complete
    gpu_unit(tmp_path, "46932", 9, drift=True, n_train=2400)                # complete, drift cells excluded from the median
    cpu_ref = tmp_path / "cpuref"
    cpu_ref.mkdir()
    (cpu_ref / "e4_timing.json").write_text(json.dumps(dict(tfm_skipped={"1590": "x", "42192": "x", "46919": "x", "46929": "x", "46932": "x", "46950": "x", "UCI-304": "x"})))
    res = E.summarise(tmp_path, cpu_ref)
    assert res["device"] == "cuda" and res["n_complete"] == 8 and res["n_complete_B128"] == 7 and res["citable_by_ruling3"] is True
    assert res["partial_tables"] == ["1068", "1480"] and "46950" in res["not_run_tables"] and "UCI-304" in res["not_run_tables"]
    assert res["cpu_skipped_tables_now_covered"] == ["1590", "42192", "46919", "46929", "46932"]
    s = res["summary_strata"]["A2|B>=128|all"]
    assert s["n_cells"] == 7 and s["n_drift"] == 1 and s["drift_tables"] == ["46932"] and s["n_used"] == 6
    assert s["multiple"]["median"] == pytest.approx(np.median([10, 12, 13, 14, 15, 16]))        # tables 1590, 42192, 196, 46919, 1510, 46929 (982 is B = 61, 46932 drift)
    assert "A2|B<128|all" in res["summary_strata"]
    assert res["cell_status_counts"]["contended"] == 4 and all(r["multiple_vs_A1"] == "" for r in res["cells"]) and all(r["device"] == "cuda" for r in res["cells"])
    md = (tmp_path / "E4_TIMING_GPU.md").read_text(encoding="utf-8")
    assert "Nothing here is pooled with the AM-13 CPU run" in md and "CPU-skipped tables now covered by the GPU run: 1590, 42192, 46919, 46929, 46932" in md
    assert (tmp_path / "e4_multiples_gpu.csv").is_file() and not (tmp_path / "e4_timing.json").exists() and not (tmp_path / "E4_TIMING.md").exists()
    assert "per_rep_times_s" in (tmp_path / "e4_multiples_gpu.csv").read_text(encoding="utf-8").splitlines()[0]


def test_cuda_summary_not_citable_below_seven_tables_and_sessions_split_on_env_difference(tmp_path):
    for i, t in enumerate(["1590", "982", "42192"]):
        gpu_unit(tmp_path, t, i, sid="S1" if i < 2 else "S2")
    (tmp_path / "sessions").mkdir()
    for sid, drv in (("S1", "595.71"), ("S2", "596.00")):
        (tmp_path / "sessions" / f"{sid}.json").write_text(json.dumps(dict(session_id=sid, device="cuda", hardware=dict(gpu=dict(name="G", driver=drv, torch_version="2", cuda_version="13")), environment=dict(versions={}), code_md5={"a": "1"})))
    (tmp_path / "anchors").mkdir()
    for sid, v in (("S1", 0.5), ("S2", 1.2)):
        for which in ("start", "end"):
            (tmp_path / "anchors" / f"{sid}__{which}.json").write_text(json.dumps(dict(device="cuda", session_id=sid, which=which, plain_median_s=v, A2_median_s=v * 10)))
    res = E.summarise(tmp_path)
    assert res["citable_by_ruling3"] is False and res["environment_agrees_across_sessions"] is False and "driver" in res["environment_fields_that_differ"]
    assert {v["session"] for v in res["summary_strata"].values()} == {"S1", "S2"}              # two sub-lines, no pooled median
    assert any("start anchors differ across sessions" in f for f in res["anchor_flags"])
    assert set(res["absolute_median_s_by_session"]) == {"S1", "S2"}


def test_failed_cells_are_listed_not_imputed(tmp_path):
    gpu_unit(tmp_path, "1590", 0, arms=("A2", "A8a", "A15a"))
    p = tmp_path / "results" / "1590__s0__f0.json"
    rec = json.loads(p.read_text())
    rec["failed_cells"] = [dict(label="A16a:f:setup", cell_status="oom", error_class="CUDA_OOM", message="out of memory")]
    p.write_text(json.dumps(rec))
    res = E.summarise(tmp_path)
    assert res["complete_tables"] == [] and res["failed_cells"][0]["table"] == "1590" and res["failed_cells"][0]["cell_status"] == "oom"
    assert "Failed cells (disclosed, never imputed)" in (tmp_path / "E4_TIMING_GPU.md").read_text(encoding="utf-8")


def test_table_order_is_fixed_and_covers_the_fourteen_tables_with_uci304_last():
    o = E.CUDA_TABLE_ORDER
    assert len(o) == 14 and len(set(o)) == 14 and o[-1] == "UCI-304" and o[0] == "1590"
    cpu_skipped = {"1590", "42192", "46919", "46929", "46932", "46950", "UCI-304"}
    assert sum(1 for t in o[:8] if t in cpu_skipped) >= 4                    # the CPU-skipped tables come early
    assert set(o) == cpu_skipped | {"982", "196", "1510", "1480", "1068", "44972", "1050"}


# ------------------------------------------------------------------------------------------------------------- fix round S28b (gate F1-F7, statistician C1-C10)
def test_f5_lock_holder_is_a_whole_token_not_a_substring(tmp_path):
    (tmp_path / "a").mkdir()
    d, md = _locks(tmp_path / "a", md_holder="PRP4-S2", files={"PRP4-S28.lock": "job"})
    with pytest.raises(SystemExit, match="no lock file"):                  # PRP4-S2 must not match the file of PRP4-S28
        E.check_gpu_locks("PRP4-S2", d, md)
    (tmp_path / "b").mkdir()
    d, md = _locks(tmp_path / "b", md_holder="PRP4-S28", files={"x.lock": "holder: PRP4-S28 started 09:00"})
    assert E.check_gpu_locks("PRP4-S28", d, md)["held_by"] == "PRP4-S28"   # contents, whole token
    (tmp_path / "c").mkdir()
    d, md = _locks(tmp_path / "c", md_holder="PRP4-S28", files={"x.lock": "holder PRP4-S289"})
    with pytest.raises(SystemExit, match="no lock file"):
        E.check_gpu_locks("PRP4-S28", d, md)


def test_f1_arm_gate_uses_the_measured_arm_duration_with_a_future_deadline(monkeypatch, tmp_path):
    a, hw, calls = _setup_fake_time_table(monkeypatch, tmp_path, oom_arm="none")
    a.deadline = dt.datetime.now() + dt.timedelta(hours=1)               # FUTURE deadline: the old gate never fired
    seen = []

    def spy(now, deadline, last):
        seen.append(last)
        return (last or 0.0) > 0.0                                          # stop when an arm duration is known (any positive duration "overruns")

    monkeypatch.setattr(E, "would_pass_deadline", spy)
    with pytest.raises(E.DeadlineStop):
        E.time_table("tX", {}, [], a, hw)
    assert seen[0] in (0.0, None) and len(seen) == 2 and seen[1] > 0.0     # second gate (before arm 2) saw the measured duration of arm 1
    assert [c["arm"] for c in a.current_rec["cells"]] == ["A2"]             # stopped BEFORE the overrunning arm; A2 was kept in the partial


def test_f1_arm_gate_adds_the_anchor_reserve(monkeypatch, tmp_path):
    a, hw, calls = _setup_fake_time_table(monkeypatch, tmp_path, oom_arm="none")
    a.deadline, a.anchor_reserve_s = dt.datetime.now() + dt.timedelta(hours=1), 123.0
    seen = []
    monkeypatch.setattr(E, "would_pass_deadline", lambda now, d, last: seen.append(last) or False)
    E.time_table("tX", {}, [], a, hw)
    assert all(x >= 123.0 for x in seen)


def test_f1_first_table_estimate_stops_a_session_that_cannot_fit_a_table(monkeypatch, tmp_path, capsys):
    done = []
    _patch_main_for_fake_tables(monkeypatch, tmp_path, lambda t, *a: done.append(t) or _rec(t))
    monkeypatch.setattr(E, "summarise", lambda *a, **k: None)
    monkeypatch.setattr(E, "parse_stop_at", lambda txt, now=None: dt.datetime.now() + dt.timedelta(seconds=120))
    argv = ["--out", str(tmp_path / "g"), "--device", "cuda", "--tables", "196", "--stop-at", "11:10", "--lock-held-by", "X", "--anchor-table", ""]
    assert E.main(argv) == 0 and done == [] and "stopped at deadline" in capsys.readouterr().out      # default estimate 300 s > 120 s
    assert E.main(argv + ["--first-table-estimate-s", "10"]) == 0 and done == ["196"]


def test_f2_table_peak_is_the_max_over_every_series(monkeypatch, tmp_path):
    import torch
    a, hw, calls = _setup_fake_time_table(monkeypatch, tmp_path, oom_arm="none")
    peaks = iter([1, 5, 2, 3, 2, 1, 1, 1, 1, 1])
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda *x, **k: next(peaks) * 2 ** 30, raising=False)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *x, **k: 0, raising=False)
    rec = E.time_table("tX", {}, [], a, hw)
    assert rec["gpu_peak_mem_gb_table"] == 5.0


def test_f3_staged_files_use_lf_line_endings():
    for f in (Path(E.__file__), Path(__file__)):
        assert b"\r\n" not in f.read_bytes(), f


def test_f3_docstring_example_is_valid_on_cuda():
    ex = [ln for ln in E.__doc__.splitlines() if "--device cuda --out" in ln][0]
    a = E.resolve_args(E.build_parser().parse_args(ex.split("run_e4_timing.py")[1].split()))
    assert a.reps >= E.MIN_REPS_CUDA and a.reps_plain >= E.MIN_REPS_PLAIN_CUDA


def test_f4_cpu_keyboard_interrupt_is_not_swallowed(monkeypatch, tmp_path):
    monkeypatch.chdir(ROOT)
    monkeypatch.setattr(E, "hardware", lambda device="cpu": dict(torch_cuda_available=False))
    monkeypatch.setattr(E, "preflight", lambda *a, **k: dict(fake=True))
    summarised = []
    monkeypatch.setattr(E, "summarise", lambda *a, **k: summarised.append(1))

    def boom(*a, **k):
        raise KeyboardInterrupt()

    monkeypatch.setattr(E, "time_table", boom)
    monkeypatch.setattr(E, "install_interrupt_handlers", lambda: pytest.fail("cpu must not install handlers"))
    with pytest.raises(KeyboardInterrupt):                                  # AM-13 behaviour: propagates, nothing summarised, no interrupted/ file
        E.main(["--out", str(tmp_path / "c"), "--tables", "196"])
    assert summarised == [] and not (tmp_path / "c" / "interrupted").exists()


def test_f6_lock_is_rechecked_before_every_table(monkeypatch, tmp_path, capsys):
    done, n = [], [0]
    _patch_main_for_fake_tables(monkeypatch, tmp_path, lambda t, *a: done.append(t) or _rec(t))
    monkeypatch.setattr(E, "summarise", lambda *a, **k: None)

    def locks(holder=None, **k):
        n[0] += 1
        if n[0] >= 4:                                                       # start, table 1, table 2 ok; before table 3 the lock is gone
            raise SystemExit("refused: lock gone")
        return dict(held_by=holder)

    monkeypatch.setattr(E, "check_gpu_locks", locks)
    rc = E.main(["--out", str(tmp_path / "g"), "--device", "cuda", "--tables", "196,982,1510", "--lock-held-by", "X", "--anchor-table", ""])
    assert rc == 3 and done == ["196", "982"] and "GPU lock check failed before 1510" in capsys.readouterr().out
    meta = json.loads(next((tmp_path / "g" / "sessions").glob("*.json")).read_text())
    assert meta["stop_reason"] == "lock_lost"


def test_f6_end_anchor_only_if_it_fits_before_stop_at(monkeypatch, tmp_path, capsys):
    anchors = []
    _patch_main_for_fake_tables(monkeypatch, tmp_path, lambda t, *a: _rec(t))
    monkeypatch.setattr(E, "summarise", lambda *a, **k: None)
    monkeypatch.setattr(E, "run_anchor", lambda which, *a: anchors.append(which) or dict(which=which))
    monkeypatch.setattr(E, "parse_stop_at", lambda txt, now=None: dt.datetime.now() + dt.timedelta(seconds=20))
    assert E.main(["--out", str(tmp_path / "g1"), "--device", "cuda", "--tables", "196", "--stop-at", "11:10", "--lock-held-by", "X"]) == 0
    assert anchors == ["start"] and "no end anchor: it would end after --stop-at" in capsys.readouterr().out         # reserve 30 s > 20 s left
    meta = json.loads(next((tmp_path / "g1" / "sessions").glob("*.json")).read_text())
    assert meta["end_anchor_skipped"] == "would end after --stop-at"
    anchors.clear()
    monkeypatch.setattr(E, "parse_stop_at", lambda txt, now=None: dt.datetime.now() + dt.timedelta(days=1))
    assert E.main(["--out", str(tmp_path / "g2"), "--device", "cuda", "--tables", "196", "--stop-at", "11:10", "--lock-held-by", "X"]) == 0
    assert anchors == ["start", "end"]


def test_c8_refuses_a_cuda_session_when_not_plugged_in(monkeypatch, tmp_path):
    _patch_main_for_fake_tables(monkeypatch, tmp_path, lambda t, *a: _rec(t))
    monkeypatch.setattr(E, "session_environment", lambda: dict(versions={}, ac_plugged_in=False))
    with pytest.raises(SystemExit, match="NOT plugged in"):
        E.main(["--out", str(tmp_path / "g"), "--device", "cuda", "--tables", "196", "--lock-held-by", "X", "--anchor-table", "", "--dry-run"])
    monkeypatch.setattr(E, "session_environment", lambda: dict(versions={}, ac_plugged_in=None))
    assert E.main(["--out", str(tmp_path / "g"), "--device", "cuda", "--tables", "196", "--lock-held-by", "X", "--anchor-table", "", "--dry-run"]) == 0


def test_c1_baseline_aware_device_assertion():
    none_model = lambda X: X  # noqa: E731
    assert E.assert_device(none_model, dict(alloc_above_baseline=False)) == ("unknown", "cuda_allocation_above_baseline")   # resident weights alone (peak == baseline) prove nothing
    assert E.assert_device(none_model, dict(alloc_above_baseline=True)) == ("cuda", "cuda_allocation_above_baseline")
    m = FakeModel("cuda")
    assert E.assert_device(lambda X: (m, X)[1], dict(alloc_above_baseline=False)) == ("cuda", "model")


def test_c1_meas_records_baseline_and_flag(monkeypatch, tmp_path):
    import torch
    a, hw, calls = _setup_fake_time_table(monkeypatch, tmp_path, oom_arm="none")
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda *x, **k: 3 * 2 ** 30, raising=False)     # baseline 3 GB == peak 3 GB: nothing allocated above the resident bytes
    rec = E.time_table("tX", {}, [], a, hw)
    c = rec["cells"][0]
    assert c["baseline_gpu_mem_gb"] == 3.0 and c["peak_gpu_mem_gb"] == 3.0 and c["alloc_above_baseline"] is False and c["device_assertion_source"] == "model"


def test_c1_param_device_check_once_per_session(monkeypatch, tmp_path):
    a, hw, calls = _setup_fake_time_table(monkeypatch, tmp_path, oom_arm="none")

    class Net:
        def parameters(self):
            return iter([types.SimpleNamespace(device="cuda:0")])

    class M:
        model_ = Net()
        devices_ = [types.SimpleNamespace(type="cuda")]

    fn = (lambda m: (lambda X: (m, X)[1]))(M())
    assert E.tfm_param_device(fn) == "cuda:0" and E.tfm_param_device(lambda X: X) is None
    E.time_table("tX", {}, [], a, hw)
    assert a.param_device["table"] == "tX" and a.param_device["model_device"] == "cuda"
    a.param_device = dict(table="first")
    E.time_table("tY", {}, [], a, hw)
    assert a.param_device["table"] == "first"                                # only the first table of the session


def test_c2_plain_device_failure_makes_the_table_incomplete(monkeypatch, tmp_path):
    a, hw, calls = _setup_fake_time_table(monkeypatch, tmp_path, model_dev="cpu", oom_arm="none")
    rec = E.time_table("tX", {}, [], a, hw)
    assert rec["plain_device_ok"] is False and rec["plain"]["A1"]["device_asserted"] == "cpu"
    gpu_unit(tmp_path, "1590", 0)
    p = tmp_path / "results" / "1590__s0__f0.json"
    r = json.loads(p.read_text())
    r["plain_device_ok"] = False
    p.write_text(json.dumps(r))
    res = E.summarise(tmp_path)
    assert res["complete_tables"] == [] and res["partial_tables"] == ["1590"]
    r["plain_device_ok"] = True
    p.write_text(json.dumps(r))
    assert E.summarise(tmp_path)["complete_tables"] == ["1590"]


def test_c3_citable_is_computed_for_the_larger_session_when_environment_differs(tmp_path):
    for i, t in enumerate(["1590", "982", "42192", "196"]):
        gpu_unit(tmp_path, t, i, sid="S1", batch=128)
    for i, t in enumerate(["46919", "1510", "46929", "1480"]):
        gpu_unit(tmp_path, t, 4 + i, sid="S2", batch=128)
    (tmp_path / "sessions").mkdir()
    for sid, drv in (("S1", "595.71"), ("S2", "596.00")):
        (tmp_path / "sessions" / f"{sid}.json").write_text(json.dumps(dict(session_id=sid, device="cuda", hardware=dict(gpu=dict(name="G", driver=drv, torch_version="2", cuda_version="13")), environment=dict(versions={}), code_md5={"a": "1"})))
    res = E.summarise(tmp_path)
    assert res["n_complete"] == 8 and res["environment_agrees_across_sessions"] is False
    assert res["citable_by_ruling3"] is False and res["coverage_counts_used"] == dict(n_complete=4, n_complete_B128=4) and "larger session alone" in res["coverage_basis"]
    assert res["coverage_by_session"]["S1"]["n_complete"] == 4
    md = (tmp_path / "E4_TIMING_GPU.md").read_text(encoding="utf-8")
    assert "larger session alone" in md and "NO" in md
    for sid in ("S1", "S2"):                                                # same environment: pooled 8 tables -> citable
        f = tmp_path / "sessions" / f"{sid}.json"
        j = json.loads(f.read_text())
        j["hardware"]["gpu"]["driver"] = "595.71"
        f.write_text(json.dumps(j))
    res2 = E.summarise(tmp_path)
    assert res2["citable_by_ruling3"] is True and res2["coverage_counts_used"]["n_complete"] == 8


def test_c5_no_median_below_three_cells(tmp_path):
    gpu_unit(tmp_path, "1590", 0, mult=10.0)
    gpu_unit(tmp_path, "982", 1, mult=14.0)
    res = E.summarise(tmp_path)
    v = res["summary_strata"]["A2|B>=128|all"]
    assert v["n_used"] == 2 and v["multiple"] is None and v["cell_multiples"] == {"1590": 10.0, "982": 14.0} and v["added_ms"] is None
    md = (tmp_path / "E4_TIMING_GPU.md").read_text(encoding="utf-8")
    assert "n<3: 1590 10.00x, 982 14.00x" in md


def test_c1_summary_counts_device_sources_per_arm(tmp_path):
    gpu_unit(tmp_path, "1590", 0)
    res = E.summarise(tmp_path)
    assert "A2" in res["device_source_counts_by_arm"] and "Device assertion source per arm" in (tmp_path / "E4_TIMING_GPU.md").read_text(encoding="utf-8")
