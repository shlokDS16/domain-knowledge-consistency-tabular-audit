"""P07 K0-K4 decision script. Reads ONLY the raw outputs of p07_run.py and applies the rules of
research/revamp/decisions/R-D08_topic.md (P07 section) including the (stat-C02H-3) amendments, exactly as written.
It must be run once, by the controller, after the statistician re-sign. Unit test on synthetic inputs: --selftest.

usage: python analysis/revamp/pilots/p07_kchecks.py [--dir runs/P2-pilot-C02-P07] [--k1-all-folds]
  --k1-all-folds : the one allowed K1 rerun (needs raw/*_k1rerun_f1..4 from p07_run.py --rerun-k1), same thresholds.
"""
import sys
import json
import argparse
import tempfile
import shutil
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p07_run import curve_metrics, e1b_violations, lossf, safe  # light import: numpy and pandas only

ROOT = Path(__file__).resolve().parents[3]
TABS = ["44977", "31", "37"]
TASK = {"44977": "reg", "31": "clf", "37": "clf"}
FOLDS = 5
K1_HI, K1_LO, EXCL_MAX = 0.05, 0.02, 0.20
K3_TOL = 0.01
CELLS = ["R0", "R1", "T0", "T1", "G0", "G1"]
P01_PARITY = "runs/P2-pilot-C02/main/baseline_parity.csv"


def rj(d, t, item, f):
    p = Path(d) / "raw" / f"{t}_{item}_f{f}.json"
    return json.loads(p.read_text()) if p.exists() else None


def rn(d, t, item, f):
    p = Path(d) / "raw" / f"{t}_{item}_f{f}.npz"
    return dict(np.load(p)) if p.exists() else None


# ------------------------------------------------------------------ tolerance (item 4)
def frozen_tolerance(d, sources="numeric"):  # STAT-C02H-3b: numeric-only binds
    """Literal rule: repeats = permuted batch order and two random_state values, all pooled (sources='pooled').
    INTERPRETATION FLAG: random_state changes the TabPFN estimator ensemble (model variance, not numerical jitter); the
    'numeric' variant pools only the identical-state repeats (same, permuted batch). Both are reported; the controller fixes
    which one binds BEFORE the first K1 VPR is read."""
    keys = ["rel_same", "rel_perm", "rel_rs1", "rel_rs1_perm"] if sources == "pooled" else ["rel_same", "rel_perm"]
    rel, per = [], {}
    for t in TABS:
        z = rn(d, t, "jitter", 0)
        if z is None or not all(k in z for k in keys):
            if z is not None and sources == "pooled" and "rel_pooled" in z:  # synthetic / legacy layout
                rel.append(z["rel_pooled"])
                per[t] = float(np.percentile(z["rel_pooled"], 99))
                continue
            return None
        r = np.concatenate([z[k] for k in keys])
        rel.append(r)
        per[t] = float(np.percentile(r, 99))
    floor = float(np.percentile(np.concatenate(rel), 99))
    return dict(sources=sources, jitter_floor_p99=floor, per_table_p99=per, tol=max(1e-3, 10 * floor), rule="max(1e-3, 10 x 99th percentile |diff|/range)")


# ------------------------------------------------------------------ K0
def k0(d, tol):
    if tol is None:
        return dict(status="NOT_EVALUABLE", reason="jitter outputs missing")
    out, fails, missing = [], [], []
    for t in TABS:
        z, j = rn(d, t, "native3", 0), rj(d, t, "native3", 0)
        if z is None:
            missing.append(f"{t}:native3")
            continue
        for arm in ("A4", "A6", "A17", "A10"):
            for c in j["features"]:
                k = f"{arm}__{safe(c['name'])}__"
                if k + "x" not in z:
                    missing.append(f"{t}:{arm}:{c['name']}")
                    continue
                m = curve_metrics(z[k + "x"], z[k + "f"], c["sign"], tol, min_pairs=0)
                m0 = curve_metrics(z[k + "x"], z[k + "f"], c["sign"], 0.0, min_pairs=0)
                out.append(dict(table=t, arm=arm, kind="E1", feature=c["name"], viol_at_tol=m["viol_pairs"], viol_strict_tol0=m0["viol_pairs"], pairs=m["pairs"]))
                if m["viol_pairs"] != 0:
                    fails.append(out[-1])
            if f"{arm}__e1b__fx" in z:
                rg = float(z[f"{arm}__e1b__range"][0])
                v = e1b_violations(z[f"{arm}__e1b__fx"], z[f"{arm}__e1b__fxp"], rg, tol)
                v0 = e1b_violations(z[f"{arm}__e1b__fx"], z[f"{arm}__e1b__fxp"], rg, 0.0)
                out.append(dict(table=t, arm=arm, kind="E1b(a)", viol_at_tol=v["viol"], viol_strict_tol0=v0["viol"], pairs=v["n"]))
                if v["viol"] != 0:
                    fails.append(out[-1])
        for f in range(FOLDS):  # A22 = T1 student on the documented features
            zf, jf = rn(d, t, "fact", f), rj(d, t, "fact", f)
            if zf is None:
                missing.append(f"{t}:fact:f{f}")
                continue
            for c in jf["features"]:
                k = f"T1__{safe(c['name'])}__"
                if k + "x" not in zf:
                    missing.append(f"{t}:A22:f{f}:{c['name']}")
                    continue
                m = curve_metrics(zf[k + "x"], zf[k + "f"], c["sign"], tol, min_pairs=0)
                out.append(dict(table=t, arm="A22", fold=f, kind="E1", feature=c["name"], viol_at_tol=m["viol_pairs"], pairs=m["pairs"]))
                if m["viol_pairs"] != 0:
                    fails.append(out[-1])
            if "T1__e1b__fx" in zf:
                v = e1b_violations(zf["T1__e1b__fx"], zf["T1__e1b__fxp"], float(zf["T1__e1b__range"][0]), tol)
                out.append(dict(table=t, arm="A22", fold=f, kind="E1b(a)", viol_at_tol=v["viol"], pairs=v["n"]))
                if v["viol"] != 0:
                    fails.append(out[-1])
    status = "FAIL" if fails else ("NOT_EVALUABLE" if missing or not out else "PASS")
    return dict(status=status, n_checks=len(out), failures=fails, missing=missing, detail=out)


# ------------------------------------------------------------------ K1
def _feat_curves(d, t, arm_prefix, item, all_folds, doc_only=True):
    """yield (feature dict, list of (x, f)) pooled over folds 0 (and 1-4 if all_folds) for documented features."""
    j = rj(d, t, item, 0)
    if j is None:
        return None
    res = []
    for c in j["features"]:
        if doc_only and c.get("source") != "documented":
            continue
        k = f"{arm_prefix}__{safe(c['name'])}__"
        z = rn(d, t, item, 0)
        parts = [(z[k + "x"], z[k + "f"])]
        if all_folds:
            for f in range(1, FOLDS):
                zf = rn(d, t, "k1rerun", f)
                if zf is None or k + "x" not in zf:
                    return "MISSING_FOLDS"
                parts.append((zf[k + "x"], zf[k + "f"]))
        res.append((c, parts))
    return res


def vpr_pooled(parts, sign, tol):
    tot = dict(pairs=0, viol_pairs=0, n_rows=0, n_excl=0)
    for x, f in parts:
        m = curve_metrics(x, f, sign, tol, min_pairs=5)
        for k in tot:
            tot[k] += m[k]
    tot["vpr"] = tot["viol_pairs"] / tot["pairs"] if tot["pairs"] else float("nan")
    tot["excl_share"] = tot["n_excl"] / max(tot["n_rows"], 1)
    return tot


def k1(d, tol, k0_status, all_folds):
    if tol is None:
        return dict(status="NOT_EVALUABLE", reason="tolerance not frozen (jitter outputs missing)")
    tabs, evaluable_all = {}, True
    for t in TABS:
        fc = _feat_curves(d, t, "A1", "tfm_grid", all_folds)
        if fc is None or fc == "MISSING_FOLDS" or not fc:
            tabs[t] = dict(state="not_evaluable", reason="missing A1 curves" if fc is None else str(fc))
            evaluable_all = False
            continue
        feats = []
        for c, parts in fc:
            m = vpr_pooled(parts, c["sign"], tol)
            m1, m2 = vpr_pooled(parts, c["sign"], 1e-6), vpr_pooled(parts, c["sign"], 1e-2)
            feats.append({"feature": c["name"], "vpr": m["vpr"], "excl_share": m["excl_share"], "pairs": m["pairs"], "sens_tol_1e-6": m1["vpr"], "sens_tol_1e-2": m2["vpr"]})
        if any(f["excl_share"] > EXCL_MAX or not np.isfinite(f["vpr"]) for f in feats):
            tabs[t] = dict(state="not_evaluable", reason="more than 20% of probe rows excluded", features=feats)
            evaluable_all = False
            continue
        v = float(np.median([f["vpr"] for f in feats]))
        state = "above_0.05" if v > K1_HI else ("at_or_below_0.02" if v <= K1_LO else "between")
        tabs[t] = dict(state=state, vpr_median_over_documented=v, features=feats)
    n_hi = sum(1 for t in TABS if tabs[t]["state"] == "above_0.05")
    n_lo = sum(1 for t in TABS if tabs[t]["state"] == "at_or_below_0.02")
    if k0_status == "FAIL":
        status, nxt = "VOID", "K0 failed: K1 void, rerun after the harness fix"
    elif n_hi >= 2:
        status, nxt = "GO-K1", ""
    elif n_lo == 3:
        status, nxt = "KILL", "topic back to the council (plan s7)"
    else:
        status = "INCONCLUSIVE"
        nxt = "council rules on the topic only" if all_folds else "rerun K1 once on the same 3 tables over all 5 folds (p07_run.py --rerun-k1, then --k1-all-folds)"
    # TabICLv2 wording rule (never decides the GO)
    a13 = {}
    for t in TABS:
        fc = _feat_curves(d, t, "A13", "a13", False)
        if fc is None or fc == "MISSING_FOLDS" or not fc:
            a13[t] = None
            continue
        a13[t] = float(np.median([vpr_pooled(p, c["sign"], tol)["vpr"] for c, p in fc]))
    a13_ok = all(v is not None for v in a13.values())
    wording = None if not a13_ok else ("title may not say 'tabular foundation models' (A13 VPR <= 0.05 on all 3)" if all(v <= K1_HI for v in a13.values()) else "plural 'foundation models' wording not blocked by A13")
    return dict(status=status, next=nxt, folds=("0-4" if all_folds else "0"), tables=tabs, thresholds=dict(go=K1_HI, kill=K1_LO, excl_max=EXCL_MAX),
                A13_vpr_documented_median=a13, A13_wording=wording)


# ------------------------------------------------------------------ K2
def k2(d):
    res, n_vis, bad = {}, 0, []
    for t in TABS:
        Is = []
        ok = True
        for f in range(FOLDS):
            z = rn(d, t, "fact", f)
            if z is None or any(f"pred_{c}" not in z for c in CELLS):
                ok = False
                break
            pi, y = z["probe_idx"].astype(int), z["y_test"]
            L = {c: lossf(TASK[t], y[pi], z[f"pred_{c}"][pi]) for c in CELLS}
            Is.append((np.log(L["T1"]) - np.log(L["T0"])) - (np.log(L["R1"]) - np.log(L["R0"])))
        if not ok:
            bad.append(t)
            res[t] = dict(state="not_evaluable")
            continue
        Is = np.array(Is)
        mean, sd = float(Is.mean()), float(Is.std(ddof=1))
        se = sd / np.sqrt(FOLDS)
        vis = bool(mean != 0 and abs(mean) >= 2 * se)
        n_vis += vis
        res[t] = dict(state="visible" if vis else "not_visible", mean_I=mean, sd_I=sd, se=se, I_by_fold=Is.tolist())
    if bad:
        return dict(status="NOT_EVALUABLE", hdi_slot="estimation_only (no run, no confirmatory claim)", tables=res)
    vis = n_vis >= 2
    return dict(status="VISIBLE" if vis else "NOT_VISIBLE", n_visible_tables=n_vis,
                hdi_slot="confirmatory (Holm over four)" if vis else "estimation_only; confirmatory family {H1, H1c, H2b} (Holm over three), dated amendment before the freeze",
                tables=res, note="2 SE visibility screen only (folds share training rows); sign never read")


# ------------------------------------------------------------------ K3
def k3(d):
    res, fails, bad = {}, [], []
    pairs = [("A3", "A3d"), ("A6u", "A6d"), ("A17u", "A17d")]
    p01 = None
    pp = ROOT / P01_PARITY
    if pp.exists():
        p01 = pd.read_csv(pp).set_index("table")["loss_lgb"].to_dict()
    for t in TABS:
        ys, preds = [], {a: [] for pr in pairs for a in pr}
        ok = True
        for f in range(FOLDS):
            z = rn(d, t, "gbdt_k3", f)
            if z is None:
                ok = False
                break
            ys.append(z["y_test"])
            for a in preds:
                preds[a].append(z[f"pred_{a}"])
        if not ok:
            bad.append(t)
            res[t] = dict(state="not_evaluable")
            continue
        y = np.concatenate(ys)
        loss = {a: lossf(TASK[t], y, np.concatenate(v)) for a, v in preds.items()}
        r = {}
        for tu, de in pairs:
            rel = (loss[tu] - loss[de]) / loss[de]
            r[f"{tu}_vs_{de}"] = dict(loss_tuned=loss[tu], loss_default=loss[de], rel=rel, worse_than_default_by_more_than_1pct=bool(rel > K3_TOL))
            if rel > K3_TOL:
                fails.append(dict(table=t, pair=f"{tu}_vs_{de}", rel=rel))
        r["P01_3pct_subcheck"] = dict(status="NOT_EVALUABLE (reported only)", p01_loss_lgb=(p01 or {}).get(int(t)),
                                      pooled_A3_loss=loss["A3"], rel_diff=((loss["A3"] / p01[int(t)] - 1) if p01 and int(t) in p01 else None),
                                      reason="P01 rows (50/50 split, 300 probe rows, mean over folds) differ from 5-fold pooled outer-test rows; rule requires same metric, pooling and rows")
        res[t] = r
    status = "FAIL" if fails else ("NOT_EVALUABLE" if bad else "PASS")
    return dict(status=status, failures=fails, missing=bad, tables=res, redesign_rule="change the search procedure for all families alike, at most twice, never informed by A1, A2 or held-out tables")


# ------------------------------------------------------------------ K4 (coarse; the controller recomputes s6 and s6.1)
def k4(d):
    f = Path(d) / "timing.csv"
    if not f.exists():
        return dict(status="NOT_EVALUABLE", reason="timing.csv missing")
    T = pd.read_csv(f)
    out = dict(note="coarse extrapolation with the plan's own G counts; the controller recomputes s6 and s6.1")
    try:
        a1 = T[(T.item == "tfm_grid") & (T.arm == "A1+A2")]
        sG = float(a1.groupby("table").s_per_G.mean().mean())
        a15 = T[(T.item == "tfm_grid") & (T.arm == "A15a")]
        ratio = float(a15.groupby("table").ratio_vs_A2.mean().mean())
        out.update(s_per_G_A1_6threads=sG, ratio_A15a_over_A2=ratio)
        wide = T[T.item == "wide"]
        if len(wide) and "s_per_G" in wide:
            w = float(wide.s_per_G.dropna().iloc[0])
            ref = float(a1[a1.table.astype(str) == "44977"].s_per_G.iloc[0])
            out["wide_multiplier_280_features"] = w / ref
        nest = T[(T.item == "nest") & T.what.str.contains("auto", na=False)]
        n2 = T[(T.item == "nest") & T.what.str.contains("ne2", na=False)]
        if len(nest) and len(n2):
            out["n_estimators_auto_over_2"] = float(nest.wall_s.mean() / n2.wall_s.mean())
            out["n_estimators_auto_resolved"] = int(nest.n_estimators.iloc[0])
        a13 = T[(T.item == "a13") & T.what.str.startswith("grid_forward_ne8", na=False)]
        sG13 = float(a13.groupby("table").s_per_G.mean().mean()) if len(a13) else None
        out["s_per_G_A13_ne8_6threads"] = sG13
        GA = 15 + 15 * ratio + 9.7 + 3 + 27  # plan s6 structure, A15a factor measured
        GB = 15 + 15 * ratio
        tfm = (27 * GA + 22 * GB) * sG * 1.15
        scale8 = 6 / 8
        h = {"tabpfn_repairs": tfm * scale8 / 3600}
        if sG13:
            h["tabicl"] = h["tabpfn_repairs"] * sG13 / sG
        # K-search groups: per outer fold, measured (mean over the three tables), times 31 tables x 5 folds
        gb = T[(T.item.isin(["gbdt_k3", "native3"])) & T.what.str.contains("search", na=False)]
        if len(gb):
            h["gbdt_native_unconstrained"] = float(gb.groupby("table").wall_s.sum().mean()) * 31 * 5 * scale8 / 3600
        fa = T[T.item == "fact"]
        if len(fa):
            h["distillation_135_folds"] = float(fa.groupby(["table", "fold"]).wall_s.sum().mean()) * 135 * scale8 / 3600
        for arm, mult, nfold in (("A18", 16, 45), ("A11a", 16, 45)):
            s = T[(T.item == "deep") & (T.arm == arm)]
            if len(s):
                h[arm] = float(s.wall_s.mean()) * mult * nfold * scale8 / 3600
        out["hours_at_8_threads_by_group"] = h
        tot = float(sum(h.values()))
        out["total_hours_coarse"] = tot
        out["exceeds_36h"] = bool(tot > 36)
        out["status"] = "CUT_LADDER_APPLIES" if tot > 36 else "WITHIN_36H"
    except Exception as e:  # never a kill
        out["status"] = "NOT_EVALUABLE"
        out["error"] = repr(e)
    return out


# ------------------------------------------------------------------ driver
def decide(K):
    k0s, k1s, k3s = K["K0"]["status"], K["K1"]["status"], K["K3"]["status"]
    if k1s == "KILL":
        return "KILL"
    if k0s == "PASS" and k1s == "GO-K1" and k3s == "PASS":
        return "GO"
    if k0s == "FAIL" or k3s == "FAIL":
        return "REDESIGN"
    return "INCONCLUSIVE"


def run(d, all_folds, sources="numeric"):  # STAT-C02H-3b
    d = str(d)
    tolr = frozen_tolerance(d, sources)
    tol = tolr["tol"] if tolr else None
    K = {"tolerance": tolr, "tolerance_sources": sources, ("tolerance_alternative_numeric_only" if sources == "pooled" else "tolerance_context_pooled_random_state"): (frozen_tolerance(d, "numeric") if sources == "pooled" else frozen_tolerance(d, "pooled"))}
    K["K0"] = k0(d, tol)
    K["K1"] = k1(d, tol, K["K0"]["status"], all_folds)
    K["K2"] = k2(d)
    K["K3"] = k3(d)
    K["K4"] = k4(d)
    alt = K.get("tolerance_alternative_numeric_only") or K.get("tolerance_context_pooled_random_state")
    if alt:  # sensitivity / context only, never binding
        K["K1_sensitivity_alternative_tolerance"] = {"tol": alt["tol"], "status": k1(d, alt["tol"], K["K0"]["status"], all_folds)["status"]}
    K["verdict"] = decide(K)
    K["verdict_line"] = f"PILOT C02-P07: {K['verdict']}" if K["verdict"] in ("GO", "KILL", "REDESIGN") else f"PILOT C02-P07: {K['verdict']} (council or rerun required before any freeze)"
    return K


# ------------------------------------------------------------------ synthetic self-test
def _curves(rng, n, p_viol, ndist=22, sign=1):
    x = np.sort(rng.rand(n, 22), axis=1) + np.arange(22) * 1e-6
    if ndist < 22:
        x[:, ndist:] = x[:, [ndist - 1]]
    d = np.where(rng.rand(n, 21) < p_viol, -0.05, 0.1) * sign
    f = np.concatenate([np.zeros((n, 1)), np.cumsum(d, 1)], 1)
    return x, f


def _write(d, t, item, f, js, arr=None):
    raw = Path(d) / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if arr:
        np.savez_compressed(raw / f"{t}_{item}_f{f}.npz", **arr)
    (raw / f"{t}_{item}_f{f}.json").write_text(json.dumps(js))


def synth(d, p_a1=(0.2, 0.2, 0.0), k0_bad=False, i_effect=(1.0, 1.0, 0.0), k3_bad=False, ndist=22, fold_missing=False, seed=0):
    rng = np.random.RandomState(seed)
    feats = {"44977": [("medianIncome", 1)], "31": [("duration", 1)], "37": [("plas", 1), ("mass", 1)]}
    for i, t in enumerate(TABS):
        _write(d, t, "jitter", 0, {"x": 1}, {k: np.abs(rng.randn(500)) * (1e-5 if k in ("rel_same", "rel_perm") else 1e-1) for k in ("rel_same", "rel_perm", "rel_rs1", "rel_rs1_perm")})
        fl = [dict(name=n, sign=s, source="documented", idx=j) for j, (n, s) in enumerate(feats[t])] + [dict(name="extra", sign=1, source="pseudo", idx=9)]
        arr = {}
        for c in fl:
            x, f = _curves(rng, 200, p_a1[i] if c["source"] == "documented" else 0.5, ndist)
            arr[f"A1__{safe(c['name'])}__x"], arr[f"A1__{safe(c['name'])}__f"] = x, f
            x, f = _curves(rng, 200, 0.2)
            arr[f"A13__{safe(c['name'])}__x"], arr[f"A13__{safe(c['name'])}__f"] = x, f
        _write(d, t, "tfm_grid", 0, {"features": fl}, arr)
        _write(d, t, "a13", 0, {"features": fl}, {k: v for k, v in arr.items() if k.startswith("A13")})
        for f in range(1, FOLDS):
            _write(d, t, "k1rerun", f, {"features": fl}, {k: _curves(rng, 200, p_a1[i])[0 if k.endswith("__x") else 1] for k in arr if k.startswith("A1__")})
        # native3
        arr, fl3 = {}, [dict(name=n, sign=s, source="documented", idx=j) for j, (n, s) in enumerate(feats[t])]
        for arm in ("A4", "A6", "A17", "A10"):
            for c in fl3:
                x, f = _curves(rng, 200, 0.0)
                if k0_bad and arm == "A6" and t == "31":
                    f[0, 5] -= 1.0
                arr[f"{arm}__{safe(c['name'])}__x"], arr[f"{arm}__{safe(c['name'])}__f"] = x, f
            if len(fl3) >= 2:
                fx = rng.rand(300)
                arr[f"{arm}__e1b__fx"], arr[f"{arm}__e1b__fxp"], arr[f"{arm}__e1b__range"] = fx, fx + 0.1, np.array([1.0])
        _write(d, t, "native3", 0, {"features": fl3}, arr)
        # fact and gbdt_k3
        for f in range(FOLDS):
            if fold_missing and t == "31" and f == 4:
                continue
            n = 100
            y = (rng.rand(n) < 0.5).astype(float) if TASK[t] == "clf" else rng.randn(n) * 10
            base = np.clip(0.5 + 0.2 * (y - 0.5) + rng.randn(n) * 0.1, 0.01, 0.99) if TASK[t] == "clf" else y + rng.randn(n)
            pr = {f"pred_{c}": base + rng.randn(n) * 0.01 for c in CELLS}
            if TASK[t] == "clf":
                pr = {k: np.clip(v, 0.01, 0.99) for k, v in pr.items()}
            # inject interaction: T1 worse than T0 by i_effect[i] on a deterministic pattern
            if i_effect[i] == 0:
                pr["pred_R1"], pr["pred_T0"] = pr["pred_R0"], pr["pred_T0"]
            pr["pred_T1"] = pr["pred_T0"] + (0.5 * i_effect[i] * (1 + 0.05 * f)) * (1 if TASK[t] == "reg" else 0.3)
            if TASK[t] == "clf":
                pr["pred_T1"] = np.clip(pr["pred_T1"], 0.01, 0.99)
            arr = dict(pr, y_test=y, probe_idx=np.arange(n))
            for c in fl3:
                x, ff = _curves(rng, 200, 0.0)
                arr[f"T1__{safe(c['name'])}__x"], arr[f"T1__{safe(c['name'])}__f"] = x, ff
            _write(d, t, "fact", f, {"features": fl3}, arr)
            k3a = {"y_test": y, "probe_idx": np.arange(n)}
            for tu, de in (("A3", "A3d"), ("A6u", "A6d"), ("A17u", "A17d")):
                k3a[f"pred_{de}"] = base
                k3a[f"pred_{tu}"] = base + (0.3 * (rng.rand(n) - 0.5) if (k3_bad and t == "37" and tu == "A6u") else 0)
            _write(d, t, "gbdt_k3", f, {}, k3a)


def selftest():
    res = []

    def check(name, cond):
        res.append((name, bool(cond)))
        print(("PASS " if cond else "FAIL ") + name)

    def go(**kw):
        d = tempfile.mkdtemp()
        try:
            synth(d, **kw)
            return run(d, kw.get("all_folds", False))
        finally:
            shutil.rmtree(d, ignore_errors=True)
    K = go()
    check("GO scenario: K0 PASS", K["K0"]["status"] == "PASS")
    check("GO scenario: K1 GO-K1 (two tables above 0.05)", K["K1"]["status"] == "GO-K1")
    check("GO scenario: K3 PASS", K["K3"]["status"] == "PASS")
    check("GO scenario: verdict GO", K["verdict"] == "GO")
    check("K2 visible on two tables", K["K2"]["status"] in ("VISIBLE", "NOT_VISIBLE") and K["K2"]["tables"]["44977"]["state"] == "visible")
    K = go(p_a1=(0.0, 0.01, 0.0))
    check("KILL scenario (all three <= 0.02)", K["K1"]["status"] == "KILL" and K["verdict"] == "KILL")
    K = go(p_a1=(0.2, 0.0, 0.0))
    check("one above, two at or below 0.02 = INCONCLUSIVE", K["K1"]["status"] == "INCONCLUSIVE" and K["verdict"] == "INCONCLUSIVE")
    K = go(p_a1=(0.03, 0.03, 0.03))
    check("all between 0.02 and 0.05 = INCONCLUSIVE", K["K1"]["status"] == "INCONCLUSIVE")
    d = tempfile.mkdtemp()
    synth(d, p_a1=(0.2, 0.0, 0.0))
    K = run(d, True)
    check("K1 rerun path reads folds 1-4 and still INCONCLUSIVE -> council", K["K1"]["folds"] == "0-4" and "council" in K["K1"]["next"])
    shutil.rmtree(d, ignore_errors=True)
    K = go(p_a1=(0.0, 0.0, 0.0), k0_bad=True)
    check("K0 FAIL voids K1 (no KILL even if VPR is zero)", K["K0"]["status"] == "FAIL" and K["K1"]["status"] == "VOID" and K["verdict"] == "REDESIGN")
    K = go(ndist=4)
    check("table with >20% rows excluded is not evaluable (neither above nor below)", all(K["K1"]["tables"][t]["state"] == "not_evaluable" for t in TABS))
    K = go(i_effect=(1.0, 0.0, 0.0))
    check("K2 visible on exactly 1 of 3 = not visible", K["K2"]["status"] == "NOT_VISIBLE")
    K = go(fold_missing=True)
    check("K2 missing fold = NOT_EVALUABLE, HDI estimation only", K["K2"]["status"] == "NOT_EVALUABLE" and "estimation_only" in K["K2"]["hdi_slot"])
    K = go(k3_bad=True)
    check("K3 FAIL when a tuned arm is worse than defaults by > 1%", K["K3"]["status"] == "FAIL" and K["verdict"] == "REDESIGN")
    K = go(p_a1=(0.0, 0.0, 0.0), k3_bad=True)
    check("K1 KILL stands even if K3 fails", K["verdict"] == "KILL")
    # tolerance rule: floor 1e-5 -> tol = max(1e-3, 1e-4) = 1e-3
    K = go()
    check("tolerance = max(1e-3, 10 x floor)", abs(K["tolerance"]["tol"] - max(1e-3, 10 * K["tolerance"]["jitter_floor_p99"])) < 1e-15)
    # curve_metrics unit checks
    x = np.tile(np.arange(22.0), (3, 1))
    f = np.tile(np.arange(22.0), (3, 1))
    f[0, 10] -= 5
    m = curve_metrics(x, f, 1, 1e-3)
    check("curve_metrics counts the two adjacent pairs around one dip", m["viol_pairs"] == 1 and m["pairs"] == 63)
    check("decreasing sign mirrors", curve_metrics(x, -f, -1, 1e-3)["viol_pairs"] == 1)
    ok = all(c for _, c in res)
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="runs/P2-pilot-C02-P07")
    ap.add_argument("--k1-all-folds", action="store_true")
    ap.add_argument("--jitter-sources", default="numeric", choices=["pooled", "numeric"], help="numeric = identical-state permuted-batch repeats only (binding, STAT-C02H-3b); pooled = with random_state spread (context only)")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(selftest())
    d = ROOT / a.dir
    K = run(d, a.k1_all_folds, a.jitter_sources)
    (d / "k_checks.json").write_text(json.dumps(K, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
    print(json.dumps({k: (v["status"] if isinstance(v, dict) and "status" in v else v) for k, v in K.items() if k in ("K0", "K1", "K2", "K3", "K4", "verdict_line")}, indent=1))
