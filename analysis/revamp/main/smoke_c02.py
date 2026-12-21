"""Smoke test of every C02 main-study executor on DEVELOPMENT tables only (S15). NOT a confirmatory run.

Opens only the three development tables that earlier pilots already used (OpenML 37 diabetes, 31 credit-g, 44977 california; plan s1.1) from
the pilot cache data/raw/openml; any other id is refused. Tiny settings: <= 300 rows, K = 2, 2 outer folds, 20 probe rows, tiny epochs / rounds,
seed 0, CPU. One executor at a time in one process. TFM executors run on CPU only when the free RAM at launch is >= 4.5 GB, otherwise the
status is SKIPPED-RAM (and, with --stub-tfm-fallback, the code path is exercised with models.StubTFM and labelled STUB).

    python analysis/revamp/main/smoke_c02.py --out runs/P3-smoke-C02 [--tables 37,44977] [--stub-tfm-fallback]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
ROOT = HERE.parents[2]
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # smoke is CPU only; a TFM can never reach the GPU from here

import numpy as np  # noqa: E402

import executors as EX  # noqa: E402
import models as M  # noqa: E402
import roster as RO  # noqa: E402
import run_main as RM  # noqa: E402
from constants import GPU_TEACHER_MIN_FREE_GB  # noqa: E402

DEV = {   # development tables only (plan s1.1: odd ids used in P01/P03/P07); signs as in the P07 pilot
    "37": dict(oid=37, task="clf", target="class", pos="tested_positive", signs=[("plas", "+"), ("mass", "+")]),
    "31": dict(oid=31, task="clf", target="class", pos="bad", signs=[("duration", "+")]),
    "44977": dict(oid=44977, task="reg", target="medianHouseValue", pos=None, signs=[("medianIncome", "+")]),
}
CAP = 300
LABEL = "SMOKE-NOT-CONFIRMATORY (development tables, tiny sizes, K=2)"


def load_dev(tid):
    if tid not in DEV:
        raise SystemExit(f"smoke refuses table {tid!r}: only the development tables {sorted(DEV)} may be opened")
    import pandas as pd
    spec = DEV[tid]
    d = pd.read_parquet(ROOT / "data" / "raw" / "openml" / f"dataset_{spec['oid']}.pq").drop_duplicates().reset_index(drop=True)
    y, X = d[spec["target"]], d.drop(columns=[spec["target"]])
    drop = [c for c in X.columns if X[c].nunique() <= 1 or (str(X[c].dtype) != "category" and X[c].dtype.kind in "iu" and X[c].nunique() == len(X))]
    X = X.drop(columns=drop)
    cat = []
    for c in X.columns:
        if str(X[c].dtype) == "category":
            cat.append(True)
            X[c] = X[c].cat.codes.astype(float)
        else:
            cat.append(False)
            X[c] = X[c].astype(float)
    yv = (y == spec["pos"]).astype(int).values if spec["task"] == "clf" else y.astype(float).values
    idx = np.sort(np.random.RandomState(0).choice(len(X), min(CAP, len(X)), replace=False))
    X, yv = X.iloc[idx].reset_index(drop=True), yv[idx]
    tb = dict(key=tid, task=spec["task"], X=X.values.astype(float), y=yv, names=list(X.columns), cat=np.array(cat))
    rows = [dict(table_id=tid, feature=f, sign=s, verdict="VERIFIED") for f, s in spec["signs"]]
    return tb, rows


def free_gb():
    import psutil
    return psutil.virtual_memory().available / 2 ** 30


def run_one(out, unit, tb, rows, stub_fallback, force_stub=False):
    """Returns a status dict for one (table, item)."""
    is_tfm = unit.item in RO.TFM_ITEMS or unit.item == "e7_sim"
    st = dict(table=unit.table, item=unit.item, tfm=is_tfm, label=LABEL, free_gb_at_launch=round(free_gb(), 2))
    use_stub = False
    if is_tfm and force_stub:
        use_stub = True
    elif is_tfm and free_gb() < GPU_TEACHER_MIN_FREE_GB:
        st["status"] = "SKIPPED-RAM"
        st["note"] = f"free RAM {free_gb():.2f} GB < {GPU_TEACHER_MIN_FREE_GB} GB at launch: real TFM not loaded"
        if not stub_fallback:
            return st
        use_stub = True
    saved = (M.make_tabpfn, M.make_tabicl)
    if use_stub:
        M.use_stub_tfm()
    t0 = time.time()
    try:
        lim = RO.memory_limits(unit.item, RO.item_device(unit.item, "cpu"))   # smoke runs on CPU
        os.environ["C02_USS_CAP_GB"], os.environ["C02_FREE_MIN_GB"] = str(lim["cap_gb"]), "0.3"
        rec, _ = EX.execute_unit(unit, tb, rows, "cpu", probe=20, opts=dict(K=2, fast=True, max_folds=2), out_dir=out)
        rec["label"] = LABEL
        rec["stub_tfm"] = use_stub
        RM.save_unit(out, unit, rec)
        errs = rec.get("arm_errors") or {}
        st.update(status=("ok" if not errs else "error"), n_rows=len(rec["rows"]), arm_errors=errs, named_limitations=rec.get("named_limitations", {}),
                  arms=sorted({r["arm"] for r in rec["rows"]}))
        if use_stub:
            st["status"] = "STUB-" + st["status"]
    except EX.OwnerApprovalRequired as e:
        st.update(status="ok", note="stub raises as designed: " + str(e)[:120])
    except Exception as e:  # noqa: BLE001
        kind = getattr(e, "kind", None)
        st.update(status="SKIPPED-RAM" if kind == "free" else "error", error=repr(e)[:400], trace=traceback.format_exc()[-600:])
    finally:
        M.make_tabpfn, M.make_tabicl = saved
    st["wall_s"] = round(time.time() - t0, 1)
    return st


def write_status(out, st):
    d = Path(out) / "status"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"{st['table']}__{st['item']}.json").write_text(json.dumps(st, indent=1), encoding="utf-8")


def aggregate(out):
    sts = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((Path(out) / "status").glob("*.json"))]
    (Path(out) / "SMOKE_STATUS.json").write_text(json.dumps(sts, indent=1), encoding="utf-8")
    from collections import Counter
    return Counter(s["status"] for s in sts)


def run_sim(out, stub_fallback, force_stub):
    st = dict(table="SIM", item="e7_sim", label=LABEL, free_gb_at_launch=round(free_gb(), 2))
    t0 = time.time()
    stub = force_stub or free_gb() < GPU_TEACHER_MIN_FREE_GB
    try:
        if stub and not (stub_fallback or force_stub):
            st["status"] = "SKIPPED-RAM"
        else:
            if stub:
                M.use_stub_tfm()
            os.environ["C02_USS_CAP_GB"], os.environ["C02_FREE_MIN_GB"] = "2.5", "0.3"
            rec = EX.execute_sim(n_train=(100,), repeats=1, probe=30, fast=True)
            RM.save_unit(out, RO.Unit("SIM", "A", "", 0, "e7_sim"), dict(rec, label=LABEL, stub_tfm=stub))
            st.update(status=("STUB-ok" if stub else "ok"), n_rows=len(rec["rows"]))
    except Exception as e:  # noqa: BLE001
        st.update(status="SKIPPED-RAM" if getattr(e, "kind", None) == "free" else "error", error=repr(e)[:400], trace=traceback.format_exc()[-600:])
    st["wall_s"] = round(time.time() - t0, 1)
    return st


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="runs/P3-smoke-C02")
    ap.add_argument("--tables", default="37,44977")
    ap.add_argument("--items", default="")
    ap.add_argument("--stub-tfm-fallback", action="store_true")
    ap.add_argument("--force-stub", action="store_true", help="always use models.StubTFM for TFM items (code-path check, labelled STUB)")
    ap.add_argument("--child", action="store_true", help="internal: run the single (table, item) and write its status file")
    ap.add_argument("--no-sim", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    (out / "results").mkdir(parents=True, exist_ok=True)
    (out / "README.txt").write_text(LABEL + " - not a confirmatory run; nothing here enters any analysis.", encoding="utf-8")
    items = [x for x in a.items.split(",") if x] or [i for i in RO.ITEMS if i != "e7_sim"]
    if a.child:   # one item per process, exactly as the runner does (plan s10.6)
        tid, it = a.tables, items[0]
        if tid == "SIM":
            st = run_sim(out, a.stub_tfm_fallback, a.force_stub)
        else:
            tb, rows = load_dev(tid)
            st = run_one(out, RO.Unit(tid, "A", "D", 0, it), tb, rows, a.stub_tfm_fallback, a.force_stub)
        st["force_stub"] = a.force_stub
        write_status(out, st)
        print(f"{tid:>6} {it:<16} {st['status']:<14} {st.get('wall_s', '')}s {st.get('error', '')[:140]}", flush=True)
        return
    import subprocess
    jobs = [(t, i) for t in a.tables.split(",") if t for i in items] + ([] if (a.no_sim or a.items) else [("SIM", "e7_sim")])
    for t, i in jobs:
        cmd = [sys.executable, str(Path(__file__).resolve()), "--child", "--out", str(out), "--tables", t, "--items", i]
        cmd += (["--stub-tfm-fallback"] if a.stub_tfm_fallback else []) + (["--force-stub"] if a.force_stub else [])
        subprocess.call(cmd)
    print(aggregate(out))


if __name__ == "__main__":
    main()
