"""AM-11 sensitivity (ii), plan s3 line 135: the density rule applied to the SAVED E1 grid curves of A1 and A3. NEW file; CPU only; no model is fitted.

    python am11_density_pass.py --runs runs/C02-am11-overlay --out runs/C02-am11-dens --tables 196,1050 [--seeds 0,1,2] [--arms A1,A3]

For every (table, seed, arm) it reads results/<table>__s<seed>__<item>.curves.npz (A1: tfm_grid, A3: gbdt_lgb), rebuilds the outer folds and the probe rows
exactly as engine.run_repair_suite does (executors.make_folds, engine.probe_rows(seed * 100 + fold, len(te), probe)), checks that the rebuilt probe rows
are the saved ones (every saved grid row contains its probe row's own value), computes the density mask of am11_sens.density_mask (threshold = 95th
percentile over the training rows of the leave-one-out squared distance to the 10th nearest other training row; one threshold per fold, shared by all
features and arms), and evaluates E1 on the kept points only. DECISION (controller, fixed before any result): a dropped point is REMOVED, so its two grid
neighbours become adjacent and form a pair (am11_sens.curve_vpr_density). The flat-row floor is the A1 floor of the table (floors/<table>.json of --runs,
or --floors-dir), applied to A1 and A3 alike, as analyze_main.build_data does.
Output (all under --out): density_rows.json (tidy rows, arms A1_dens / A3_dens: metrics vpr, pairs, dropped_share per feature and seed; reading B of D0030 appended as vpr_B, pairs_B), density_table_vpr.json
(table level through analyze_main.table_vpr: per feature the mean over the seeds, then the median over the features), density_meta.json (timings, counts,
self-check). Self-check: with an all-True mask the same code path must reproduce the saved `vpr` rows of the unit exactly (else exit 3).
Stdout carries timings and counts only, never a VPR value.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MAIN = Path(os.environ.get("AM11_FROZEN_DIR", HERE if (HERE / "data_loader.py").is_file() else HERE.parents[3] / "analysis" / "revamp" / "main"))   # staged: frozen dir; applied: HERE itself
for _p in (MAIN, HERE):                      # HERE ends up first: the staged copies shadow the frozen ones; once applied, HERE == MAIN
    if str(_p) in sys.path:
        sys.path.remove(str(_p))
    sys.path.insert(0, str(_p))

import am11_sens as SE  # noqa: E402
import analyze_main as AM  # noqa: E402
import constants as K  # noqa: E402
from endpoints import curve_vpr  # noqa: E402

DENS_ARM = {"A1": "A1_dens", "A3": "A3_dens"}


def pooled(parts, sign, tol, floor, masks=None, reading="A"):
    """Pool curve_vpr over folds: (pairs, viol_pairs). masks None = all points kept (the frozen computation). reading "A" (default, D0027) or "B" (D0030)."""
    pairs = viol = 0
    dens = SE.curve_vpr_density if reading == "A" else SE.curve_vpr_density_b
    for i, (xg, F) in enumerate(parts):
        m = (curve_vpr(xg, F, sign, tol, flat_abs_floor=floor) if masks is None
             else dens(xg, F, sign, masks[i], tol, flat_abs_floor=floor))
        pairs += m["pairs"]
        viol += m["viol_pairs"]
    return pairs, viol


def density_unit(table, seed, arm, feats, fold_inputs, curves, cat, floor, thr_by_fold, tol=K.E1_TOLERANCE, saved_vpr=None, selfcheck=True, rows_b=None):
    """Rows of one (table, seed, arm). fold_inputs: [(Xtr, Xp)] per outer fold; curves: {feature: [(xg, F) per fold]} (analyze_main.load_curves);
    thr_by_fold: dict fold -> threshold (filled on demand and shared); saved_vpr: {feature: saved pooled vpr} for the self-check.
    rows_b: None (default: reading A only, output unchanged) or a list that receives the reading-B rows (arm label of A, metrics vpr_B and pairs_B; same mask, so dropped_share is shared).
    Returns (rows, mismatches)."""
    rows, bad = [], []
    for name, c, sgn in feats:
        parts = curves.get(name)
        if parts is None:
            continue
        if len(parts) != len(fold_inputs):
            raise RuntimeError(f"{table} s{seed} {arm} {name}: {len(parts)} saved folds, {len(fold_inputs)} rebuilt")
        masks, kept, tot = [], 0, 0
        for f, ((Xtr, Xp), (xg, F)) in enumerate(zip(fold_inputs, parts)):
            # equal_nan=True: a probe row whose own value is NaN (196 horsepower) has a NaN in its saved grid row (engine.knn_grid appends Xq[:, col]); NaN matches NaN in this comparison only.
            if len(Xp) != len(xg) or not np.isclose(np.asarray(xg, float), Xp[:, [c]], rtol=0, atol=1e-9, equal_nan=True).any(1).all():
                raise RuntimeError(f"{table} s{seed} {arm} {name} fold {f}: rebuilt probe rows are not the saved ones (own value missing from the grid)")
            if f not in thr_by_fold:
                thr_by_fold[f] = SE.density_threshold(Xtr, cat)
            mk = SE.density_mask(Xtr, Xp, c, xg, cat, thr=thr_by_fold[f])
            masks.append(mk)
            kept += int(mk.sum())
            tot += mk.size
        if selfcheck and saved_vpr is not None and name in saved_vpr:
            p0, v0 = pooled(parts, sgn, tol, floor)
            got = v0 / p0 if p0 else float("nan")
            if not np.isclose(got, saved_vpr[name], rtol=0, atol=1e-12, equal_nan=True):
                bad.append(dict(table=table, seed=seed, arm=arm, feature=name))
        pairs, viol = pooled(parts, sgn, tol, floor, masks)
        lab = DENS_ARM[arm]
        rows.append(dict(table=table, seed=seed, arm=lab, feature=name, metric="vpr", value=(viol / pairs if pairs else float("nan")), fold=-1))
        rows.append(dict(table=table, seed=seed, arm=lab, feature=name, metric="pairs", value=float(pairs), fold=-1))
        rows.append(dict(table=table, seed=seed, arm=lab, feature=name, metric="dropped_share", value=1.0 - kept / max(tot, 1), fold=-1))
        if rows_b is not None:
            pb, vb = pooled(parts, sgn, tol, floor, masks, reading="B")
            rows_b.append(dict(table=table, seed=seed, arm=lab, feature=name, metric="vpr_B", value=(vb / pb if pb else float("nan")), fold=-1))
            rows_b.append(dict(table=table, seed=seed, arm=lab, feature=name, metric="pairs_B", value=float(pb), fold=-1))
    return rows, bad


def saved_vpr_of(run, table, seed, arm):
    p = Path(run) / "results" / f"{table}__s{seed}__{AM.CURVE_ITEM[arm]}.json"
    if not p.is_file():
        return None
    return {r["feature"]: r["value"] for r in json.loads(p.read_text(encoding="utf-8")).get("rows", []) if r["arm"] == arm and r["metric"] == "vpr"}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="runs/C02-main", help="run directory holding results/ and floors/ (read only)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=str(MAIN / "main_config.json"))
    ap.add_argument("--tables", default="", help="comma list; default: every tier-A table")
    ap.add_argument("--seeds", default="")
    ap.add_argument("--arms", default="A1,A3")
    ap.add_argument("--floors-dir", default="")
    ap.add_argument("--probe", type=int, default=K.PROBE_ROWS)
    ap.add_argument("--root", default=".", help="project root (sign file, data directory); run from the project root")
    ap.add_argument("--no-selfcheck", action="store_true")
    a = ap.parse_args(argv)
    import csv

    import executors as EX
    import roster as RO
    from data_loader import load_table
    from engine import probe_rows
    t00 = time.time()
    cfg = RO.load_config(a.config)
    tier_a = [t for t, _ in RO.tier_a_tables(cfg)]
    tabs = [x for x in a.tables.split(",") if x] or tier_a
    arms = [x for x in a.arms.split(",") if x]
    root = Path(a.root)
    sp = Path(cfg["sign_file"])
    sign_rows = list(csv.DictReader(open(sp if sp.is_absolute() else root / sp, encoding="utf-8")))
    floors_dir = Path(a.floors_dir) if a.floors_dir else Path(a.runs) / "floors"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, rows_b, bad, units, timing = [], [], [], [], {}
    for t in tabs:
        tier = "A" if t in tier_a else "B"
        seeds = [int(x) for x in a.seeds.split(",") if x] or list(K.TIER_A_SEEDS if tier == "A" else K.TIER_B_SEEDS)
        fp = floors_dir / f"{t}.json"
        floor = float(json.loads(fp.read_text(encoding="utf-8"))["floor_abs_p99"]) if fp.is_file() else None
        for sd in seeds:
            t0 = time.time()
            tb = load_table(cfg, t, sd, after_freeze=True, root=root)
            feats = EX.signed_features(sign_rows, t, tb["names"], verified_only=(tier == "A"), feature_map=(tb.get("meta") or {}).get("feature_map"))
            for f_ in feats:
                AM.SIGNS[(t, f_[0])] = f_[2]
            folds = EX.make_folds(tb["task"], tb["y"], tb["X"], sd)
            fold_inputs = [(tb["X"][tr], tb["X"][te][probe_rows(sd * 100 + f, len(te), a.probe)]) for f, (tr, te) in enumerate(folds)]
            timing[f"{t}__s{sd}__load"] = time.time() - t0
            thr = {}
            for arm in arms:
                cv = AM.load_curves(a.runs, t, sd, arm)
                if cv is None:
                    continue
                t1 = time.time()
                r, b = density_unit(t, sd, arm, feats, fold_inputs, cv, tb["cat"], floor, thr, saved_vpr=saved_vpr_of(a.runs, t, sd, arm),
                                    selfcheck=not a.no_selfcheck, rows_b=rows_b)
                rows += r
                bad += b
                units.append(f"{t}__s{sd}__{arm}")
                timing[f"{t}__s{sd}__{arm}"] = time.time() - t1
    # reading A rows first and unchanged, then the reading-B rows (metrics vpr_B, pairs_B; D0030)
    (out / "density_rows.json").write_text(json.dumps(rows + rows_b, indent=1), encoding="utf-8")
    import pandas as pd
    df = pd.DataFrame(rows, columns=["table", "seed", "arm", "feature", "metric", "value", "fold"])
    tv = {}
    for arm in DENS_ARM.values():
        v, dropped = AM.table_vpr(df, arm, tabs)
        tv[arm] = dict(values=v, dropped=dropped)
    if rows_b:                                    # reading B beside A: same table_vpr; keys A1_dens_B / A3_dens_B appended after the A keys
        dfb = pd.DataFrame(rows_b, columns=["table", "seed", "arm", "feature", "metric", "value", "fold"])
        dfb = dfb[dfb.metric == "vpr_B"].assign(metric="vpr")
        for arm in DENS_ARM.values():
            v, dropped = AM.table_vpr(dfb, arm, tabs)
            tv[arm + "_B"] = dict(values=v, dropped=dropped)
    (out / "density_table_vpr.json").write_text(json.dumps(tv, indent=1), encoding="utf-8")
    wall = time.time() - t00
    meta = dict(runs=str(a.runs), tables=tabs, arms=arms, units=units, n_rows=len(rows), selfcheck_mismatches=bad, wall_s=wall, timing_s=timing,
                rule="dropped point removed; neighbours adjacent", rule_B="only pairs adjacent on the full deduplicated grid with both endpoints kept (D0030)", floors_dir=str(floors_dir))
    (out / "density_meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    load_s = sum(v for k, v in timing.items() if k.endswith("__load"))
    print(f"units={len(units)} rows={len(rows)} selfcheck_mismatches={len(bad)} wall_s={wall:.1f} load_s={load_s:.1f}")
    return 3 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
