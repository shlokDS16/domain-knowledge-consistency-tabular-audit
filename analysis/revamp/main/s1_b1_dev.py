"""S1 check of plan s10.18 (RULING P3-06): additive against nested A2 on a DEVELOPMENT table with k >= 2, before the freeze. Development tables only
(OpenML 37 diabetes: plas +, mass +, the two features of the P07 pilot); refuses any other table id. CPU only; real TabPFN-3.5 (n_estimators = 2,
as in the tfm_grid item) on a 300-row subsample (smoke_c02 cap) because of the CPU cost. Settings of the check: 20 probe rows x 5 folds, seed 0.
Resumable per fold (runs/<out>/fold<f>.npz). No decision rule; it reports the median absolute difference of the repaired predictions as a share
of the output range and the relative loss difference.

    python analysis/revamp/main/s1_b1_dev.py --out runs/P3-S1-B1-dev [--table 37] [--folds 5] [--probe 20] [--k1check]

--k1check adds the k = 1 reading of the P3-07 stop rule with the real TabPFN on one fold of the development tables 37 (plas) and 44977
(medianIncome): deployed E1 VPR of A2 on 20 probe rows.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
os.environ["CUDA_VISIBLE_DEVICES"] = ""   # CPU only

import numpy as np  # noqa: E402

import engine as EN  # noqa: E402
import executors as EX  # noqa: E402
import models as M  # noqa: E402
import smoke_c02 as SM  # noqa: E402


def feats_of(tid, tb):
    return [(n, tb["names"].index(n), 1 if sg == "+" else -1) for n, sg in SM.DEV[tid]["signs"]]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--table", default="37")
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--probe", type=int, default=20)
    ap.add_argument("--k1check", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tb, _ = SM.load_dev(a.table)
    feats = feats_of(a.table, tb)
    assert len(feats) >= 2, "S1 needs a development table with k >= 2"
    M.configure(seed=0, device="cpu", fast=False)
    fit = EX.tfm_fit("tabpfn", tb["task"], 2, 0)
    folds = EX.make_folds(tb["task"], tb["y"], tb["X"], 0)[:a.folds]
    parts, t0 = [], time.time()
    for f, (tr, te) in enumerate(folds):
        p = out / f"fold{f}.npz"
        if not p.is_file():
            t1 = time.time()
            r = EN.compare_fold(tb["task"], 0, f, tr, te, tb["X"], tb["y"], tb["cat"], feats, fit, "pava", a.probe)
            np.savez(p, wall_s=time.time() - t1, **r)
            print(f"fold {f} done in {time.time() - t1:.0f}s", flush=True)
        z = np.load(p)
        parts.append({k: z[k] for k in ("y", "additive", "nested", "base")} | {"wall_s": float(z["wall_s"])})
    res = EN.summarize_compare(tb["task"], tb["y"], parts, len(feats))
    res.update(table=a.table, task=tb["task"], features=[f[:1] + (f[2],) for f in feats], model="TabPFN-3.5 n_estimators=2, CPU", seed=0, probe_rows=a.probe,
               folds=len(parts), n_table_rows_used=int(len(tb["y"])), table_subsample="300 rows (smoke_c02 CAP), development table",
               label="S1 development check, not confirmatory; no decision rule",
               wall_s_folds=[p["wall_s"] for p in parts], wall_s_total_this_call=time.time() - t0,
               sources=dict(plan="research/revamp/topic/C02_HELDOUT_PLAN.md s10.18 (S1)", ruling="RULING P3-06/P3-07", code="analysis/revamp/main/engine.py compare_fold, summarize_compare",
                            fold_files=[str(out / f"fold{f}.npz") for f in range(len(parts))]),
               note_output_range="regression: range of y over the table; classification: 1 (probabilities)")
    if a.k1check:
        k1 = {}
        for tid in ("37", "44977"):
            tb1, _ = SM.load_dev(tid)
            f1 = feats_of(tid, tb1)[:1]
            tr, te = EX.make_folds(tb1["task"], tb1["y"], tb1["X"], 0)[0]
            fit1 = EX.tfm_fit("tabpfn", tb1["task"], 2, 0)
            t1 = time.time()
            rows = EN.run_repair_suite(tid, tb1["task"], 0, [(tr, te)], tb1["X"], tb1["y"], tb1["cat"], f1, fit1, "A1", dict(pava="A2", sort="A8a"), probe=a.probe,
                                       dominance=False)
            v = {r["arm"]: r["value"] for r in rows if r["metric"] == "vpr"}
            k1[tid] = dict(feature=f1[0][0], deployed_vpr=v, wall_s=time.time() - t1, folds=1, probe_rows=a.probe)
            print("k1check", tid, v, flush=True)
        res["k1_stop_rule_real_tabpfn"] = k1
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: res[k] for k in ("median_abs_diff_share", "rel_loss_diff", "loss_additive", "loss_nested", "n_rows")}, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
