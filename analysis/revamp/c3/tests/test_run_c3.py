"""Tests T-R1 to T-R7 of CONF_PLAN_FINAL.md 10.5 for run_c3.py and c3_launcher.py (fixture tables, StubTFM for the TFM arms, the real
frozen tree code with LightGBM only and K = 2 to keep the suite fast)."""
from __future__ import annotations

import builtins
import json
from pathlib import Path

import numpy as np
import pytest

import c3_constants as C
import c3_launcher as L
import c3_seal as SL
import executors as EX
import models as M
import run_am15_rule as AR
import run_c3 as R
from roster import Unit

SIGNS = [dict(id="9001", feature_index=i, feature=f, sign=s, class_v1="D", cut="")
         for i, (f, s) in enumerate((("x0", "+"), ("x1", "-"), ("x4", "+"), ("x2", "+"), ("x3", "-")))]
FAST = R.Settings(probe=8, ngrid=5, max_folds=2, K=2, tfm_device="cpu", stub_tfm=True)


@pytest.fixture
def sroot(tmp_path, monkeypatch):
    """Sealed root in tmp; tree arms reduced to A4 (LightGBM) for speed; StubTFM factories restored after the test."""
    monkeypatch.setattr(SL, "ROOT", tmp_path)
    monkeypatch.setattr(R, "TREE_ARMS", {"A4": "lgb"})
    monkeypatch.setattr(AR, "TREE_ARMS", {"A4": ("lgb", "A4")})
    monkeypatch.setattr(M, "make_tabpfn", M.make_tabpfn)
    monkeypatch.setattr(M, "make_tabicl", M.make_tabicl)
    return tmp_path


def _feats(did="9001", task="reg", n=2):
    tb = R.fixture_table(int(did), task)
    feats = R.evaluable_features([dict(r, id=did) for r in SIGNS], did, tb)[:n]
    return tb, feats


def test_tr1_features_reach_a2_and_trees(tmp_path, monkeypatch):
    """T-R1: A2 and the three tree arms use exactly the evaluable signed features of features/<id>.json with their signs, and the frozen
    A2 executor accepts that set (one fold, StubTFM)."""
    tb = R.fixture_table(9001, "reg")
    rec = R.load_only(9001, tb, SIGNS, tmp_path)
    back = json.loads((tmp_path / "features" / "9001.json").read_text(encoding="utf-8"))
    assert back == rec and [f["name"] for f in back["features"]] == ["x0", "x1", "x2", "x3"]   # x4 has 4 distinct values: dropped
    feats = R.feats_from_record(back)
    ctx = EX.build_ctx(Unit("9001", "A", "D", 0, "tfm_grid"), tb, R.c3_sign_rows(9001, feats), "cpu", probe=6, opts={"max_folds": 1})
    assert ctx.feats == [(f["name"], f["column"], f["sign"]) for f in feats]
    assert ctx.mono == R.tree_monotone(feats, tb["X"].shape[1]) == [1, -1, 1, -1, 0]
    monkeypatch.setattr(M, "make_tabpfn", lambda task, ne=2, rs=0: M.StubTFM(task, ne, rs))
    monkeypatch.setattr(SL, "ROOT", tmp_path)
    tr = R.TableRun(9001, tb, feats, "runs/C3-t", R.Settings(probe=6, ngrid=5, max_folds=1, K=2, tfm_device="cpu"))
    assert tr.ctx.feats == ctx.feats and tr.ctx.mono == ctx.mono
    rows = EX._suite(tr._local(0), EX.tfm_fit("tabpfn", "reg", 2, 0), "A1", {"pava": "A2"}, dominance=False, stop_rule=False)
    assert any(r.get("arm") == "A2" for r in rows)


def _drawn(root, run_set, codex=True, manifest=True):
    """The two byte-identical draw logs (B8) and a stage-A manifest that re-hashes (B7) under a test root."""
    c3 = root / C.C3_DIR
    c3.mkdir(parents=True, exist_ok=True)
    data = SL.canon(dict(run_set=[int(x) for x in run_set], R_star=1))
    (c3 / C.DRAW_LOG).write_bytes(data)
    if codex:
        (c3 / C.DRAW_LOG_CODEX).write_bytes(data)
    if manifest:
        for f in C.RUN_CODE:
            (root / f).parent.mkdir(parents=True, exist_ok=True)
            (root / f).write_bytes(f"# {f}\n".encode())
        (root / C.MANIFEST_A).write_text("".join(f"{SL.sha256_bytes((root / f).read_bytes())}  {f}\n" for f in C.RUN_CODE), encoding="utf-8")


def test_tr2_load_only_before_any_model(sroot, monkeypatch):
    """T-R2: the load-only pass writes features/<id>.json for every table before any model class is constructed (model classes patched to
    raise); the model pass then halts on the patched constructor with the features already on disk."""
    def boom(*a, **k):
        raise AssertionError("model constructed")
    monkeypatch.setattr(M.StubTFM, "__init__", boom)
    monkeypatch.setattr(M, "make_tabpfn", boom)
    monkeypatch.setattr(M, "make_tabicl", boom)
    monkeypatch.setattr(L, "environment_ok", lambda rd, dev: None)
    monkeypatch.setattr(R, "c3_table_meta", lambda frames, root=None: {"9001": {}, "9002": {}})
    monkeypatch.setattr(R, "load_c3_table", lambda did, meta, rd: R.fixture_table(int(did), "reg"))
    (sroot / "signs.csv").write_text("id,feature_index,feature,sign,class_v1,cut\n" + "".join(
        f"{i},{r['feature_index']},{r['feature']},{r['sign']},D,\n" for i in ("9001", "9002") for r in SIGNS), encoding="utf-8")
    S = R.Settings(probe=6, ngrid=5, max_folds=1, K=2, tfm_device="cpu")
    _drawn(sroot, ["9001", "9002"])
    assert L.main_run("9001,9002", "runs/C3-t", "signs.csv", "frames.csv", S, load_only=True) == 0
    assert all((sroot / "runs/C3-t/features" / f"{d}.json").is_file() for d in ("9001", "9002"))
    assert L.main_run("9001,9002", "runs/C3-t", "signs.csv", "frames.csv", S) == 4
    assert (sroot / "runs/C3-t/halt/1.txt").is_file()


def test_tr3_exception_classifier():
    """T-R3: defect when the innermost frame is project code; a library exception is retried once and is a breach when repeated; a
    memory-cap error is a breach; the free-RAM floor is not a breach."""
    try:
        R.evaluable_features([dict(id=1, feature_index="0", feature="a", sign="+")], 1, dict(names=["a"], X=None))
    except Exception as e:  # noqa: BLE001
        assert R.classify_exception(e) == "defect"
    try:
        np.linalg.inv(np.zeros((2, 2)))
    except Exception as e:  # noqa: BLE001
        assert R.classify_exception(e) == "library"
        assert R.classify_exception(e, previous=R.exc_signature(e)) == "breach"
    assert R.classify_exception(MemoryError()) == "breach"
    cap = M.MemGuard("cap")
    cap.kind = "cap"
    free = M.MemGuard("free")
    free.kind = "free"
    assert R.classify_exception(cap) == "breach" and R.classify_exception(free) == "free"


def test_tr4_progress_is_blind(sroot):
    """T-R4: the launcher writes only unit identifiers, wall times, completion flags and code states to progress.jsonl (no outcome key);
    a defect halts; a repeated library error is a breach in COMPLETE.json."""
    def unit(t, before, after):
        before("w1_k0", "cpu")
        after("w1_k0", 0.5)
        if t == "b":
            np.linalg.inv(np.zeros((2, 2)))
        return "complete"
    comp = L.run(["a", "b"], unit, sroot / "r")
    assert {k: v["status"] for k, v in comp["tables"].items()} == {"a": "complete", "b": "breached"}
    for line in (sroot / "r" / "progress.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)
        assert set(rec) <= set(L.PROGRESS_KEYS) and rec["code_state"] == "A" and not SL.KEY_RE.search(line)
    with pytest.raises(ValueError):
        L.write_progress(sroot / "p.jsonl", dict(table="a", vpr=0.1))
    with pytest.raises(ValueError):
        L.write_progress(sroot / "p.jsonl", dict(table="a", unit="regret"))

    def defect(t, before, after):
        R.evaluable_features([dict(id=1, feature_index="0", feature="a", sign="+")], 1, dict(names=["a"], X=None))
    with pytest.raises(L.Halt) as e:
        L.run(["c"], defect, sroot / "d")
    assert e.value.code == 4 and not (sroot / "d" / "COMPLETE.json").exists()
    with pytest.raises(L.Halt) as e:                       # resume refused until amendment 1 is ready (R-C2)
        L.run(["c"], defect, sroot / "d", ready=lambda n: False)
    assert e.value.code == 2


def test_tr5_resume_same_sealed_bytes(sroot):
    """T-R5: a resume from the last checkpoint gives the same sealed bytes as an uninterrupted fixture run; checkpoints are read back
    only through open_sealed(purpose='resume')."""
    tb, feats = _feats("9002", "clf")
    R.TableRun(9002, tb, feats, "runs/C3-a", FAST).run()
    with pytest.raises(R.Crash):
        R.TableRun(9002, tb, feats, "runs/C3-b", FAST).run(stop_after=4)
    assert len(list((sroot / "runs/C3-b/ckpt/9002").glob("*"))) == 3 and (sroot / "runs/C3-b/floors/9002.json").is_file()
    assert R.TableRun(9002, tb, feats, "runs/C3-b", FAST).run() == "complete"
    for f in ("w1_curves.npz", "w4_curves.npz", "w3.json", "w3_outer_preds.npz"):
        assert (sroot / "runs/C3-a/sealed/9002" / f).read_bytes() == (sroot / "runs/C3-b/sealed/9002" / f).read_bytes()
    w3 = json.loads((sroot / "runs/C3-a/sealed/9002/w3.json").read_text(encoding="utf-8"))
    assert len(w3["folds"]) == 2 and all(f["rule"]["R"] in ("A2", "A4") and f["oracle"] in ("A2", "A4") for f in w3["folds"])
    z = np.load(sroot / "runs/C3-a/sealed/9002/w1_curves.npz")
    assert {"f0_k0_x", "f0_k0_F", "f0_k0_own", "f0_k0_y", "k0_ytrain", "A3_f0_k0_x", "A3_f0_k0_F"} <= set(z.files)
    acc = {json.loads(x)["purpose"] for x in (sroot / "runs/C3-b/SEALED_ACCESS.jsonl").read_text(encoding="utf-8").splitlines()}
    assert acc == {"resume"} and SL.sealed_state("runs/C3-b")["ok"]


def test_tr6_no_write_under_data_or_stage_files(sroot, monkeypatch):
    """T-R6: run_c3.py and the launcher open no file under data/c3/ for writing and write no stage-A or stage-B file (write-spy on a
    fixture run)."""
    writes = []
    real_open = builtins.open

    def spy_open(file, mode="r", *a, **k):
        if any(m in mode for m in "wax+"):
            writes.append(Path(file).as_posix())
        return real_open(file, mode, *a, **k)
    monkeypatch.setattr(builtins, "open", spy_open)
    orig_wb, orig_wt = Path.write_bytes, Path.write_text
    monkeypatch.setattr(Path, "write_bytes", lambda self, d: (writes.append(self.as_posix()), orig_wb(self, d))[1])
    monkeypatch.setattr(Path, "write_text", lambda self, d, *a, **k: (writes.append(self.as_posix()), orig_wt(self, d, *a, **k))[1])
    tb, feats = _feats("9003", "reg", 1)
    L.run(["9003"], lambda t, b, a: R.TableRun(9003, tb, feats, "runs/C3-w", FAST).run(b, a), sroot / "runs/C3-w")
    stage = {p for p in C.BUNDLE_A + C.BUNDLE_B if not p.endswith("/")} | {C.MANIFEST_A, C.MANIFEST_B}
    stage_dirs = [p for p in C.BUNDLE_A + C.BUNDLE_B if p.endswith("/")]
    assert writes and not [w for w in writes if "/data/c3" in w or w.startswith("data/")]
    assert not [w for w in writes if any(w.endswith("/" + f) for f in stage) or any("/" + d in w for d in stage_dirs) or "/research/" in w]


def test_tr7_injected_defect_is_masked_and_sealed_io_is_spied(sroot, monkeypatch):
    """T-R7 (R-C2 (ii)): with an injected defect whose message carries outcome keys and numbers, no OUTCOME_KEYS token and no unmasked
    numeric literal of the message appears in progress.jsonl, launcher.log or halt/; every outcome byte goes through write_sealed and is read
    through open_sealed (spies); progress.jsonl records the code state of each unit."""
    w_spy, o_spy = [], []
    real_w, real_o = SL.write_sealed, SL.open_sealed
    monkeypatch.setattr(SL, "write_sealed", lambda rel, data: (w_spy.append(rel), real_w(rel, data))[1])
    monkeypatch.setattr(SL, "open_sealed", lambda rel, who, purpose: (o_spy.append((rel, purpose)), real_o(rel, who, purpose))[1])
    tb, feats = _feats("9004", "reg", 1)
    calls = {"n": 0}
    real_unit = R.TableRun.run_unit

    def flaky(self, u):
        calls["n"] += 1
        if u == "w3t_k1":
            raise ValueError("regret 0.0371 vpr 0.2245 outer_losses A2 = 1.2e-2 f0_k1_F")   # raised in project code -> defect
        return real_unit(self, u)
    monkeypatch.setattr(R.TableRun, "run_unit", flaky)
    rd = sroot / "runs/C3-x"
    with pytest.raises(L.Halt) as e:
        L.run(["9004"], lambda t, b, a: R.TableRun(9004, tb, feats, "runs/C3-x", FAST).run(b, a), rd)
    assert e.value.code == 4
    for f in [rd / "progress.jsonl", rd / "launcher.log"] + list((rd / "halt").glob("*.txt")):
        txt = f.read_text(encoding="utf-8")
        assert not SL.KEY_RE.search(txt.replace("<key>", "")), f.name
        for lit in ("0.0371", "0.2245", "1.2e-2"):
            assert lit not in txt, f.name
    assert "ValueError" in (rd / "halt" / "1.txt").read_text(encoding="utf-8")
    prog = [json.loads(x) for x in (rd / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    assert all(p["code_state"] == "A" for p in prog) and any(p.get("unit") == "w1_k0" for p in prog)
    on_disk = sorted(p.relative_to(sroot).as_posix() for p in (rd / "ckpt").rglob("*") if p.is_file())
    on_disk += sorted(p.relative_to(sroot).as_posix() for p in (rd / "floors").rglob("*") if p.is_file())
    assert sorted(on_disk) == sorted(w_spy)                  # every outcome file on disk was written by write_sealed
    monkeypatch.setattr(R.TableRun, "run_unit", real_unit)
    L.run(["9005"], lambda t, b, a: R.TableRun(9004, tb, feats, "runs/C3-x2", FAST).run(b, a), sroot / "runs/C3-x2")
    assert o_spy and all(p == "resume" for _, p in o_spy)


def test_tr8_cost_stop_from_wall_times(sroot):
    """T-R (red-team B6): the blind cost stop of 6.11. With synthetic wall times only: no projection before a complete table carries GPU
    time; above GPU_CEILING_H the tables still to run are dropped from the END of the rank order (dropped_cost in COMPLETE.json, a cost_stop
    progress record each), never cheapest first; identity-check GPU time counts; CPU units do not."""
    order = [str(9000 + i) for i in range(8)]
    rec = lambda t, u, ev, dev=None, wall=None: {k: v for k, v in dict(table=t, unit=u, event=ev, attempt=1, device=dev, wall_s=wall).items()
                                                  if v is not None}  # noqa: E731
    recs = []
    for t, h in (("9000", 3.0), ("9001", 3.0)):
        recs += [rec(t, "w1_k0", "unit_start", "cuda"), rec(t, "w1_k0", "unit_end", wall=h * 3600), rec(t, "a3_k0", "unit_start", "cpu"),
                 rec(t, "a3_k0", "unit_end", wall=50 * 3600)]
    comp = {"tables": {"9000": dict(status="complete"), "9001": dict(status="complete")}}
    assert L.cost_plan(recs[:0], {"tables": {}}, order) is None
    plan = L.cost_plan(recs, comp, order)
    assert abs(plan["used_h"] - 6.0) < 1e-9 and abs(plan["per_table_h"] - 3.0) < 1e-9     # CPU wall time is not GPU time
    assert plan["keep"] == order[2:6] and plan["drop"] == order[6:]                            # 6 + 3 x 4 = 18 <= 20 < 21
    plan2 = L.cost_plan(recs, comp, order, identity_s=3 * 3600)
    assert plan2["drop"] == order[5:] and plan2["keep"] == order[2:5]                          # identity GPU time counts
    # through the launcher: two tables at 3 GPU-h each (synthetic clock), then the stop fires before the third
    rd = sroot / "runs/C3-cost"
    clock = {"t": 1_000_000.0}
    ran = []

    def unit(t, before, after):
        ran.append(t)
        before("w1_k0", "cuda")
        clock["t"] += 3 * 3600
        after("w1_k0", 3 * 3600)
        return "complete"
    comp = L.run(order, unit, rd, now=lambda: clock["t"], cost_stop=True, identity_s=0.0)
    assert ran == order[:6] and [comp["tables"][t]["status"] for t in order[6:]] == ["dropped_cost"] * 2
    prog = [json.loads(x) for x in (rd / "progress.jsonl").read_text(encoding="utf-8").splitlines()]
    stops = [p for p in prog if p["event"] == "cost_stop"]
    assert [p["table"] for p in stops] == order[6:] and all(set(p) <= set(L.PROGRESS_KEYS) for p in prog)
    assert all(p.get("run_code_sha256") == SL.run_code_hashes() for p in prog if p["event"] == "start")      # B7


def test_tr9_resume_needs_retired_table_and_rehash(sroot):
    """T-R (red-team B7): after halt n, amendment n ready is not enough: the launcher refuses until the crashed table has no live sealed or
    checkpoint file (retire-table); a production start refuses a stage-A file that does not re-hash unless an amendment accepts it or the
    void log records it."""
    rd = sroot / C.RUN_MAIN

    def crash(t, before, after):                                          # a checkpoint is written, then a project-code defect
        before("w1_k0", "cpu")
        SL.write_sealed(f"{C.RUN_MAIN}/ckpt/{t}/w1_k0.npz", b"checkpoint")
        after("w1_k0", 1.0)
        R.evaluable_features([dict(id=1, feature_index="0", feature="a", sign="+")], 1, dict(names=["a"], X=None))
    with pytest.raises(L.Halt) as e:
        L.run(["9006"], crash, rd)
    assert e.value.code == 4 and L.halted_table(rd, 1) == "9006" and SL.table_files("9006", C.RUN_MAIN)
    with pytest.raises(L.Halt) as e:                                      # amendment ready, table not retired
        L.run(["9006"], lambda t, b, a: "complete", rd, ready=lambda n: True)
    assert e.value.code == 2
    SL.retire_table(1, "9006")
    assert SL.table_files("9006", C.RUN_MAIN) == []
    comp = L.run(["9006"], lambda t, b, a: "complete", rd, ready=lambda n: True)
    assert comp["tables"]["9006"]["status"] == "complete"
    # B7 start re-hash
    _drawn(sroot, ["9006"])
    L.check_stage_a_rehash(sroot)
    (sroot / C.RUN_CODE[1]).write_bytes(b"# edited between relaunches\n")
    with pytest.raises(L.Halt) as e:
        L.check_stage_a_rehash(sroot)
    assert e.value.code == 2
    (sroot / C.VOID_LOG).write_text(json.dumps(dict(kind="stage_a_item", path=C.RUN_CODE[1])) + "\n", encoding="utf-8")
    L.check_stage_a_rehash(sroot)                                         # recorded: commitment_void route, not a silent run


def test_tr10_run_set_only_from_the_draw(sroot):
    """T-R (red-team B8): main_run refuses (exit 2) without both draw logs, with logs that differ, or with --ids that differ from the
    run set (order included); without --ids it takes the run set."""
    S = R.Settings(probe=6, ngrid=5, max_folds=1, K=2, tfm_device="cpu")
    assert L.main_run("9001", "runs/C3-t", "signs.csv", "frames.csv", S, load_only=True) == 2        # before the draw
    _drawn(sroot, ["9002", "9001"], codex=False)
    assert L.main_run("", "runs/C3-t", "signs.csv", "frames.csv", S, load_only=True) == 2
    (sroot / C.C3_DIR / C.DRAW_LOG_CODEX).write_bytes(b"{}")
    assert L.main_run("", "runs/C3-t", "signs.csv", "frames.csv", S, load_only=True) == 2
    _drawn(sroot, ["9002", "9001"])
    assert L.drawn_run_set("", sroot) == ["9002", "9001"] and L.drawn_run_set("9002,9001", sroot) == ["9002", "9001"]
    for bad in ("9001,9002", "9002", "9002,9001,9003"):
        with pytest.raises(L.Halt) as e:
            L.drawn_run_set(bad, sroot)
        assert e.value.code == 2
    assert not (sroot / "runs/C3-t").exists()


def test_tr11_quarantined_parquet_loads_from_arff(tmp_path, monkeypatch):
    """T-R (card 16.2): a table whose parquet the data manifest marks quarantined is loaded from its listed ARFF (converted under the run
    directory, typed by the header, '?' missing, mixed quote characters); a changed ARFF is refused."""
    import hashlib
    import data_loader as DL
    import c3_label_frame as LF
    arff = ("@relation 'x'\n@attribute 'class' {'no','yes'}\n@attribute 'x0' numeric\n@attribute 'x1' {'a','b c'}\n@attribute 'x2' real\n"
            "@data\n'yes',1,'a',0.5\n\"no\",2,'b c',1.5\n'no',?,'a',2.5\n'yes',4,?,3.5\n'no',5,'a',4.5\n")
    root = tmp_path
    p = root / "data/c3/raw/openml_arff/dataset_9200.arff"
    p.parent.mkdir(parents=True)
    p.write_bytes(arff.encode())
    rows = [dict(path="data/c3/raw/openml/dataset_9200.pq", sha256="0" * 64),
            dict(path="data/c3/raw/openml/dataset_9200.pq", status="quarantined"),
            dict(path="data/c3/raw/openml_arff/dataset_9200.arff", sha256=hashlib.sha256(arff.encode()).hexdigest())]
    (root / "data/c3/manifest_c3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (root / "frames.csv").write_text("id,task,target,pos_label\n9200,clf,class,yes\n9201,reg,y,\n", encoding="utf-8")
    meta = R.c3_table_meta(root / "frames.csv", root)
    assert meta["9200"]["arff"] == "data/c3/raw/openml_arff/dataset_9200.arff" and "arff" not in meta["9201"]
    with pytest.raises(DL.FreezeError):                                           # the freeze guard holds before stage B
        R.load_c3_table(9200, meta["9200"], root / "runs/C3-q", root=root)
    (root / C.MANIFEST_B).parent.mkdir(parents=True, exist_ok=True)
    (root / C.MANIFEST_B).write_text("fixture stage-B manifest\n", encoding="utf-8")   # the guard's own condition, not a patch
    t = R.load_c3_table(9200, meta["9200"], root / "runs/C3-q", root=root)
    assert t["names"] == ["x0", "x1", "x2"] and t["X"].shape == (5, 3) and list(t["y"]) == [1, 0, 0, 1, 0] and list(t["cat"]) == [False, True, False]
    assert np.isnan(t["X"][2, 0]) and (root / "runs/C3-q/arff_pq/dataset_9200.pq").is_file()
    side = root / "runs/C3-q/arff_pq/dataset_9200.pq.sha256"                     # red-team N22: the cached conversion carries its hash
    assert side.is_file() and R.load_c3_table(9200, meta["9200"], root / "runs/C3-q", root=root)["X"].shape == (5, 3)
    (root / "runs/C3-q/arff_pq/dataset_9200.pq").write_bytes(b"tampered")
    with pytest.raises(RuntimeError):
        R.load_c3_table(9200, meta["9200"], root / "runs/C3-q", root=root)
    assert not list((root / "data").rglob("*.pq"))                                # nothing written under data/
    p.write_bytes(arff.replace("4.5", "9.5").encode())
    (root / "runs/C3-q/arff_pq/dataset_9200.pq").unlink()
    side.unlink()
    with pytest.raises(SystemExit):
        R.load_c3_table(9200, meta["9200"], root / "runs/C3-q", root=root)
    assert LF.local_arff(9201, root) is None


def test_tr12_load_only_quarantined_parquet_synthetic(sroot, monkeypatch):
    """T-R (card 16.2; red-team B9): main_run --load-only (CPU) on a SYNTHETIC table whose parquet the data manifest marks quarantined
    loads it from its listed ARFF and matches its frame row (task, eligible columns present, shape, positive label). No pool-table file is
    read; the freeze guard is not patched (a fixture stage-B manifest exists under the tmp root); before it exists the load refuses."""
    import hashlib
    import data_loader as DL
    rng = np.random.RandomState(0)
    lines = ["@relation 'x'", "@attribute 'class' {'0','1'}", "@attribute 'V1' numeric", "@attribute 'V2' numeric",
             "@attribute 'V3' {'a','b'}", "@attribute 'V4' numeric", "@data"]
    for i in range(40):
        lines.append(f'"{i % 2}",{rng.randint(0, 9)},{i},"{"ab"[i % 3 == 0]}",{"?" if i == 7 else round(float(rng.rand()), 3)}')
    arff = "\n".join(lines) + "\n"
    p = sroot / "data/c3/raw/openml_arff/dataset_9300.arff"
    p.parent.mkdir(parents=True)
    p.write_bytes(arff.encode())
    rows = [dict(path="data/c3/raw/openml/dataset_9300.pq", sha256="0" * 64),
            dict(path="data/c3/raw/openml/dataset_9300.pq", status="quarantined"),
            dict(path="data/c3/raw/openml_arff/dataset_9300.arff", sha256=hashlib.sha256(arff.encode()).hexdigest())]
    (sroot / "data/c3/manifest_c3.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    elig = [[1, "V1", "numeric"], [2, "V2", "numeric"], [4, "V4", "numeric"]]
    (sroot / "frames.csv").write_text("id,task,target,pos_label,n_instances,n_eligible,eligible_json\n"
                                      f"9300,clf,class,0,40,3,\"{json.dumps(elig).replace(chr(34), chr(34) * 2)}\"\n", encoding="utf-8")
    (sroot / "signs.csv").write_text("id,feature_index,feature,sign,class_v1,cut\n9300,0,V2,+,D,\n", encoding="utf-8")
    monkeypatch.setattr(L, "environment_ok", lambda rd, dev: None)
    loaded = {}
    real_load = R.load_c3_table

    def at_tmp_root(did, meta, rd, *a, **k):                       # the tmp root holds the data; the guard runs unchanged
        loaded[did] = (dict(meta), real_load(did, meta, rd, *a, root=sroot, **k))
        return loaded[did][1]
    monkeypatch.setattr(R, "load_c3_table", at_tmp_root)
    _drawn(sroot, ["9300"])
    S = R.Settings(probe=6, ngrid=5, max_folds=1, K=2, tfm_device="cpu")
    with pytest.raises(DL.FreezeError):
        L.main_run("9300", "runs/C3-t", "signs.csv", "frames.csv", S, load_only=True)
    (sroot / C.MANIFEST_B).write_text("fixture stage-B manifest\n", encoding="utf-8")
    assert L.main_run("9300", "runs/C3-t", "signs.csv", "frames.csv", S, load_only=True) == 0
    meta, t = loaded["9300"]
    assert meta["arff"] == "data/c3/raw/openml_arff/dataset_9300.arff" and t["task"] == "clf"
    assert {e[1] for e in elig} <= set(t["names"]) and t["X"].shape == (40, 4) and t["meta"]["pos"] == "0"
    assert list(t["y"]) == [1 - (i % 2) for i in range(40)]
    rec = json.loads((sroot / "runs/C3-t/features/9300.json").read_text(encoding="utf-8"))
    assert [f["name"] for f in rec["features"]] == ["V2"] and not list((sroot / "data").rglob("*.pq"))


def test_tr13_stage_a_lists_deviations_and_conversion_rebuilds(sroot):
    """T-R (red-team N26, N25): BUNDLE_A lists runs/C3-plan/DEVIATIONS.md (DV1 fixed by the stage-A commitment); an ARFF conversion left
    without its sidecar by a crash is rebuilt from the hashed ARFF, with the same bytes, instead of blocking every resume."""
    assert "runs/C3-plan/DEVIATIONS.md" in C.BUNDLE_A and C.BUNDLE_A.index("runs/C3-plan/DEVIATIONS.md") >= C.BUNDLE_A_CARD_ITEMS
    arff = sroot / "x.arff"
    arff.write_text("@relation 'x'\n@attribute 'c' {'0','1'}\n@attribute 'v' numeric\n@data\n'0',1\n'1',2\n", encoding="utf-8")
    out = sroot / "runs/C3-c/arff_pq/dataset_1.pq"
    R.arff_to_parquet(arff, out)
    first = out.read_bytes()
    out.with_name(out.name + ".sha256").unlink()                 # crash between the parquet and its sidecar
    out.write_bytes(b"half-written")
    R.arff_to_parquet(arff, out)
    assert out.read_bytes() == first and out.with_name(out.name + ".sha256").is_file()
