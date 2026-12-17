"""C-3 plan v2 (PRP4-S36, hypothesis-designer): stored-file arithmetic for CONF_PLAN_v2.md. CPU only, no model is fitted.

Stages (each writes one block of runs/C3-plan/power_v2.json):
  noise   - seed-to-seed and fold-to-fold noise in loss from runs/C02-am15-rule/results/*.json (11 tier-A tables x 3 seeds),
            the stake between the two actions of the AM-15 rule, the price of the per-row repair, and single-seed regret noise.
  extract - from the stored AM-11 overlay curves (runs/C02-am11-overlay), per tier-A table and seed: VPR(A1), DFR(A1) at the
            AM-15 primary cut (am15_flips.threshold_pair, identical code), and the S3 parts: reversals removed (= DFR(A1), since
            grid PAVA leaves no wrong-way pair) and extra decision errors of the single-feature grid PAVA read-off
            (repairs.grid_pava_readoff, the frozen A2 projection) against A1 on the same included probe rows.
            Needs the frozen modules: run with .venv-am17/Scripts/python.exe.
  power   - smoothed-bootstrap power of the C-3 family (k = 5, graphical Holm with child H4a), optimistic and pessimistic,
            K = 12, 16, 20; attainability table.

Thresholds fixed by the designer BEFORE the extract stage was first run (2026-12-10): SEPI for DFR 0.01 (H-C3.3, from v1);
net-gain threshold for S3 delta = 0.01 (one net decision per 100 rows, H-C3.5); regret bars log 1.02 (H4b) and log 1.01 (H4a).
Usage: python analysis/revamp/c3_power_v2.py noise|extract|power|all
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs" / "C3-plan" / "power_v2.json"
FROZEN = ROOT / "analysis" / "revamp" / "main"
STAGING = ROOT / "research" / "revamp" / "design" / "am15_staging"
for p in (str(FROZEN), str(STAGING)):
    if p not in sys.path:
        sys.path.insert(0, p)

SEPI_DFR = 0.01
DELTA_NG = 0.01
BAR_4B = float(np.log(1.02))
BAR_4A = float(np.log(1.01))
ALPHA = 0.05
K_GRID = (12, 16, 20)
NSIM = 2000
SIM_SEED = 20261210


def _load_out():
    return json.loads(OUT.read_text(encoding="utf-8")) if OUT.is_file() else {}


def _save(block, val):
    d = _load_out()
    d[block] = val
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(d, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ noise
def _pool(vals, counts, task):
    vals, counts = np.asarray(vals, float), np.asarray(counts, float)
    return float(np.sqrt(np.average(vals ** 2, weights=counts))) if task == "reg" else float(np.average(vals, weights=counts))


def stage_noise():
    rows = {}
    for p in sorted(glob.glob(str(ROOT / "runs" / "C02-am15-rule" / "results" / "*__s*.json"))):
        u = json.loads(Path(p).read_text(encoding="utf-8"))
        folds = sorted(u["folds"], key=lambda f: f["fold"])
        if len(folds) != 5 or any(f.get("status") != "complete" for f in folds):
            continue
        task = folds[0]["task"]
        cnt = [f["outer_n"] for f in folds]
        pooled = {a: _pool([f["outer_losses"][a] for f in folds], cnt, task) for a in ("A1", "A2", "A4", "A6", "A17")}
        pooled["R"] = _pool([f["outer_losses"][f["rule"]["R"]] for f in folds], cnt, task)
        pooled["G"] = _pool([f["outer_losses"][f["rule"]["G"]] for f in folds], cnt, task)
        fold_d = [np.log(f["outer_losses"]["A2"] / f["outer_losses"][f["rule"]["G"]]) for f in folds]
        rows.setdefault(u["table"], []).append(dict(seed=u["seed"], task=task, L=pooled, fold_logdiff=fold_d))
    per = {}
    for t, rs in rows.items():
        if len(rs) < 3:
            continue
        L = {a: np.array([r["L"][a] for r in rs]) for a in ("A1", "A2", "R", "G")}
        oracle = "A2" if L["A2"].mean() <= L["G"].mean() + 1e-12 else "G"
        reg_s = np.log(L["R"] / L[oracle])
        per[t] = dict(task=rs[0]["task"], oracle=oracle,
                      seed_sd_logloss_A2=float(np.std(np.log(L["A2"]), ddof=1)),
                      seed_sd_logloss_G=float(np.std(np.log(L["G"]), ddof=1)),
                      seed_sd_logratio_A2_G=float(np.std(np.log(L["A2"] / L["G"]), ddof=1)),
                      fold_sd_logratio_A2_G=float(np.median([np.std(r["fold_logdiff"], ddof=1) for r in rs])),
                      stake_abs_logratio_A2_G=float(abs(np.mean(np.log(L["A2"] / L["G"])))),
                      price_logratio_A2_A1=float(np.mean(np.log(L["A2"] / L["A1"]))),
                      regret_mean=float(reg_s.mean()), regret_seed0=float(reg_s[[r["seed"] for r in rs].index(0)]),
                      regret_seed_sd=float(np.std(reg_s, ddof=1)))
    keys = [k for k in next(iter(per.values())) if k not in ("task", "oracle")]
    summ = {k: dict(median=float(np.median([v[k] for v in per.values()])), min=float(min(v[k] for v in per.values())),
                    max=float(max(v[k] for v in per.values()))) for k in keys}
    summ["n_tables"] = len(per)
    summ["share_tables_seed_sd_A2_G_above_log1.01"] = float(np.mean([v["seed_sd_logratio_A2_G"] > BAR_4A for v in per.values()]))
    summ["share_tables_stake_above_log1.02"] = float(np.mean([v["stake_abs_logratio_A2_G"] > BAR_4B for v in per.values()]))
    _save("noise", dict(source="runs/C02-am15-rule/results/*__s*.json (pooling as analyze_am15_rule._series_for_unit)",
                        per_table=per, summary=summ))
    print(json.dumps(summ, indent=1))


# ------------------------------------------------------------------------------------------------ extract
def stage_extract(run_dir="runs/C02-am11-overlay", seeds=(0, 1, 2)):
    import am15_flips as F
    import analyze_main as AM
    import constants as K
    import executors as EX
    import roster as RO
    import repairs as RP
    from data_loader import load_table
    from endpoints import dedup_rows
    from engine import probe_rows
    import csv
    cfg = RO.load_config(FROZEN / "main_config.json")
    with (ROOT / cfg["sign_file"]).open(encoding="utf-8", newline="") as f:
        sign_rows = list(csv.DictReader(f))
    runs = ROOT / run_dir
    res = {}
    for table in F.TABLES:
        for seed in seeds:
            tb = load_table(cfg, table, seed, after_freeze=True, root=ROOT)
            if tb["task"] == "clf" and len(np.unique(tb["y"])) != 2:
                continue
            feats = EX.signed_features(sign_rows, table, tb["names"], verified_only=True,
                                       feature_map=(tb.get("meta") or {}).get("feature_map"))
            folds = EX.make_folds(tb["task"], tb["y"], tb["X"], seed)
            floor = float(json.loads((runs / "floors" / f"{table}.json").read_text(encoding="utf-8"))["floor_abs_p99"])
            curves = AM.load_curves(runs, table, seed, "A1")
            y = np.asarray(tb["y"], float)
            for name, col, sign in feats:
                if curves is None or name not in curves or len(curves[name]) != len(folds):
                    continue
                agg = dict(rows=0, flip_rows=0, pairs=0, viol=0, errA1=0, errA2=0)
                for fi, ((tr, te), (xg, Fc)) in enumerate(zip(folds, curves[name])):
                    pidx = probe_rows(seed * 100 + fi, len(te), K.PROBE_ROWS)
                    Xp, yp = tb["X"][te][pidx], y[te][pidx]
                    c, _ = F.threshold_pair(tb["task"], y[tr])
                    m = F.flip_counts(xg, Fc, sign, c, K.E1_TOLERANCE, floor)
                    agg["rows"] += m["rows"]; agg["flip_rows"] += m["flip_rows"]
                    agg["pairs"] += m["pairs"]; agg["viol"] += m["viol_pairs"]
                    pos = float(np.unique(y[tr][np.isfinite(y[tr])])[-1]) if tb["task"] == "clf" else None
                    for r, (xs, fs) in enumerate(dedup_rows(np.asarray(xg), np.asarray(Fc))):
                        if len(xs) - 1 < max(K.MIN_ADMISSIBLE_PAIRS, 1):
                            continue
                        if float(np.max(fs) - np.min(fs)) < 100.0 * floor:
                            continue
                        v_own = Xp[r, col]
                        if not np.isfinite(v_own):
                            # missing own value: the node is not on the ordered grid, so the projection leaves the output unchanged
                            k_nan = np.where(~np.isfinite(np.asarray(xg)[r]))[0]
                            f1 = float(np.asarray(Fc)[r][k_nan[0]]) if len(k_nan) else float("nan")
                            f2 = f1
                            agg["missing_own"] = agg.get("missing_own", 0) + 1
                        else:
                            hit = np.where(np.isclose(xs, v_own, rtol=0, atol=1e-9))[0]
                            if not len(hit):
                                raise RuntimeError(f"{table} s{seed} {name} f{fi} row {r}: own value not on grid")
                            j = int(hit[0])
                            f1 = float(fs[j])
                            f2 = float(RP.grid_pava_readoff(fs[None, :], [j], sign)[0])
                        truth = (yp[r] == pos) if pos is not None else (yp[r] >= c)
                        agg["errA1"] += int((f1 >= c) != truth)
                        agg["errA2"] += int((f2 >= c) != truth)
                n = agg["rows"]
                if n == 0:
                    continue
                res.setdefault(table, {}).setdefault(str(seed), {})[name] = dict(
                    rows=n, vpr=agg["viol"] / agg["pairs"] if agg["pairs"] else float("nan"), dfr=agg["flip_rows"] / n,
                    extra_err=(agg["errA2"] - agg["errA1"]) / n, err_A1=agg["errA1"] / n,
                    net_gain=(agg["flip_rows"] - (agg["errA2"] - agg["errA1"])) / n)
        print("done", table, flush=True)
    per = {}
    for t, bys in res.items():
        def med(seed, key):
            v = [x[key] for x in bys.get(seed, {}).values() if np.isfinite(x[key])]
            return float(np.median(v)) if v else float("nan")
        def med3(key):   # frozen aggregation: mean over seeds per feature, then median over features
            feats = set().union(*[set(bys[s]) for s in bys])
            v = [np.mean([bys[s][f][key] for s in bys if f in bys[s]]) for f in feats]
            return float(np.median(v)) if v else float("nan")
        per[t] = dict(seed0={k: med("0", k) for k in ("vpr", "dfr", "extra_err", "net_gain", "err_A1")},
                      seed_mean={k: med3(k) for k in ("vpr", "dfr", "extra_err", "net_gain")},
                      seed_sd_dfr=float(np.std([med(s, "dfr") for s in ("0", "1", "2") if s in bys], ddof=1)),
                      seed_sd_net_gain=float(np.std([med(s, "net_gain") for s in ("0", "1", "2") if s in bys], ddof=1)))
    flips = json.loads((ROOT / "runs" / "C02-am15-flips" / "flips.json").read_text(encoding="utf-8"))
    ref = flips["A1"]["dfr"]
    check = {t: dict(recomputed=per[t]["seed_mean"]["dfr"], flips_json=ref.get(t)) for t in per}
    _save("extract", dict(source=f"{run_dir} curves via am15_flips.threshold_pair/flip_counts and repairs.grid_pava_readoff",
                          per_table=per, dfr_reproduction_check=check, raw=res))
    print(json.dumps(check, indent=1))


# ------------------------------------------------------------------------------------------------ power
def _sr_p(d, alternative):
    """Exact one-sided signed-rank p (zeros dropped, midranks) by subset-sum DP on doubled ranks (exact with ties)."""
    from scipy.stats import rankdata
    d = np.asarray(d, float)
    d = d[d != 0]
    m = len(d)
    if m == 0:
        return 1.0, 0
    r2 = np.rint(2 * rankdata(np.abs(d))).astype(int)
    t = int(r2[d > 0].sum())
    tot = int(r2.sum())
    cnt = np.zeros(tot + 1)
    cnt[0] = 1.0
    for v in r2:
        cnt[v:] = cnt[v:] + cnt[:-v].copy() if v > 0 else cnt
    cnt /= 2.0 ** m
    p = float(cnt[: t + 1].sum()) if alternative == "less" else float(cnt[t:].sum())
    return p, m


def graphical_holm(p, alpha=ALPHA):
    """Bretz et al. (2009) Algorithm 1 on the C-3 graph. Nodes: H1, H2, H3, H4b, H5 weight 1/5 each, H4a weight 0.
    Edges: each of H1, H2, H3, H5 -> the other four primaries (incl. H4b) 1/4 each; H4b -> H4a 1; H4a -> H1, H2, H3, H5 1/4 each.
    Returns (rejected set, local level at which each rejected node was rejected)."""
    nodes = ["H1", "H2", "H3", "H4b", "H4a", "H5"]
    prim = ["H1", "H2", "H3", "H4b", "H5"]
    w = {n: (0.2 if n in prim else 0.0) for n in nodes}
    g = {i: {j: 0.0 for j in nodes} for i in nodes}
    for i in ("H1", "H2", "H3", "H5"):
        for j in prim:
            if j != i:
                g[i][j] = 0.25
    g["H4b"]["H4a"] = 1.0
    for j in ("H1", "H2", "H3", "H5"):
        g["H4a"][j] = 0.25
    active, rej, lvl = list(nodes), set(), {}
    while True:
        cand = [n for n in active if w[n] > 0 and p[n] <= w[n] * alpha + 1e-15]
        if not cand:
            break
        j = min(cand, key=lambda n: (p[n] / (w[n] * alpha), nodes.index(n)))
        rej.add(j)
        lvl[j] = w[j] * alpha
        active.remove(j)
        nw = {l: w[l] + w[j] * g[j][l] for l in active}
        ng = {}
        for l in active:
            ng[l] = {}
            for k in active:
                if k == l:
                    ng[l][k] = 0.0
                    continue
                den = 1.0 - g[l][j] * g[j][l]
                ng[l][k] = (g[l][k] + g[l][j] * g[j][k]) / den if den > 1e-12 else 0.0
        w = {**{n: 0.0 for n in nodes}, **nw}
        g = {i: {k: (ng[i][k] if (i in ng and k in ng[i]) else 0.0) for k in nodes} for i in nodes}
    return rej, lvl


def _self_test():
    # H4b rejected, H4a not; H4a can never be rejected without H4b.
    p = dict(H1=1e-5, H2=1e-5, H3=0.004, H4b=0.02, H4a=0.2, H5=0.004)
    rej, _ = graphical_holm(p)
    assert "H4b" in rej and "H4a" not in rej, rej
    p = dict(H1=1e-5, H2=1e-5, H3=0.004, H4b=0.3, H4a=1e-6, H5=0.004)
    rej, _ = graphical_holm(p)
    assert "H4a" not in rej and "H4b" not in rej, rej
    p = dict(H1=1e-5, H2=1e-5, H3=1e-4, H4b=1e-4, H4a=0.004, H5=1e-4)
    rej, lv = graphical_holm(p)
    assert {"H4b", "H4a"} <= rej, rej
    # H4b's weight is recycled to the others only if H4a is also rejected: with H4a not rejected, H5 keeps 0.025, not 0.05
    p = dict(H1=0.009, H2=0.012, H3=0.016, H4b=0.024, H4a=1.0, H5=0.049)
    rej, lv = graphical_holm(p)
    assert rej == {"H1", "H2", "H3", "H4b"}, rej
    # plain Holm k = 5 (0.01, 0.0125, 0.0167, 0.025, 0.05) when H4a rejects with H4b
    p = dict(H1=0.009, H2=0.012, H3=0.016, H4b=0.024, H4a=0.024, H5=0.049)
    rej, lv = graphical_holm(p)
    assert rej == {"H1", "H2", "H3", "H4b", "H4a", "H5"}, rej
    assert abs(lv["H1"] - 0.01) < 1e-12 and abs(lv["H2"] - 0.0125) < 1e-12 and abs(lv["H4b"] - 0.025) < 1e-12, lv
    return "pass (5 cases)"


def _smooth(rng, base, m, h=0.3, clip0=False):
    base = np.asarray(base, float)
    sd = float(np.std(base, ddof=1))
    idx = rng.integers(0, len(base), m)
    v = base[idx] + rng.normal(0, h * sd, m)
    return (np.clip(v, 0, None) if clip0 else v), idx


def stage_power():
    import stats_exact as SE
    d = _load_out()
    ex = d["extract"]["per_table"]
    tabs = sorted(ex)
    vpr_a1 = np.array([ex[t]["seed0"]["vpr"] for t in tabs])
    dfr = np.array([ex[t]["seed0"]["dfr"] for t in tabs])
    ee = np.array([ex[t]["seed0"]["extra_err"] for t in tabs])
    am17 = json.loads((ROOT / "runs" / "C02-am17" / "am17.json").read_text(encoding="utf-8"))["estimands"]["G1"]["per_table"]
    vpr_a13 = np.array([am17[t] for t in tabs])
    nz = d["noise"]["per_table"]
    an = json.loads((ROOT / "runs" / "C02-am15-rule" / "analysis.json").read_text(encoding="utf-8"))["per_table"]
    reg9 = np.array([an[t]["regret"] for t in sorted(an)])
    seed_sd_reg = float(np.median([nz[t]["regret_seed_sd"] for t in nz]))
    scen = {
        "optimistic": dict(vpr_scale=1.0, dfr_scale=1.0, reg_shift=0.0, reg_extra_sd=0.0),
        "pessimistic": dict(vpr_scale=0.5, dfr_scale=0.6, reg_shift=0.003, reg_extra_sd=seed_sd_reg),
    }
    rng = np.random.default_rng(SIM_SEED)
    out = {}
    for sname, s in scen.items():
        for K in K_GRID:
            cnt = {k: 0 for k in ("H1", "H2", "H3", "H4b", "H4a", "H5", "codex_H1_H5", "codex_any", "e2_any", "e1_any", "all_but_4a",
                                  "full_with_4a")}
            for _ in range(NSIM):
                idx = rng.integers(0, len(tabs), K)  # joint table draw
                def sm(arr, clip0=False, scale=1.0):
                    sd = float(np.std(arr, ddof=1))
                    v = scale * arr[idx] + rng.normal(0, 0.3 * sd * scale, K)
                    return np.clip(v, 0, None) if clip0 else v
                v1 = sm(vpr_a1, True, s["vpr_scale"])
                v2 = sm(vpr_a13, True, s["vpr_scale"])
                dd = sm(dfr, True, s["dfr_scale"])
                e = ee[idx] + rng.normal(0, 0.3 * float(np.std(ee, ddof=1)), K)
                ng = dd - e
                rg, _ = _smooth(rng, reg9, K)
                rg = rg + s["reg_shift"] + rng.normal(0, s["reg_extra_sd"], K)
                p = {"H1": _sr_p(v1 - 0.05, "greater")[0], "H2": _sr_p(v2 - 0.05, "greater")[0],
                     "H3": _sr_p(dd - SEPI_DFR, "greater")[0], "H5": _sr_p(ng - DELTA_NG, "greater")[0],
                     "H4b": _sr_p(rg - BAR_4B, "less")[0], "H4a": _sr_p(rg - BAR_4A, "less")[0]}
                rej, _ = graphical_holm(p)
                sup = {"H1": "H1" in rej and np.mean(v1 > 0.05) > 0.6, "H2": "H2" in rej and np.mean(v2 > 0.05) > 0.6,
                       "H3": "H3" in rej and np.mean(dd > SEPI_DFR) > 0.6, "H5": "H5" in rej and np.mean(ng > DELTA_NG) > 0.6,
                       "H4b": "H4b" in rej, "H4a": "H4a" in rej}
                for k in ("H1", "H2", "H3", "H4b", "H4a", "H5"):
                    cnt[k] += sup[k]
                cnt["codex_H1_H5"] += sup["H1"] and sup["H5"]
                cnt["codex_any"] += (sup["H1"] and sup["H5"]) or sup["H4a"] or (sup["H1"] and sup["H4b"])
                cnt["e2_any"] += sup["H3"] or sup["H4b"] or sup["H2"]
                cnt["e1_any"] += sup["H4b"] or sup["H3"] or sup["H5"] or sup["H2"]
                cnt["all_but_4a"] += sup["H1"] and sup["H2"] and sup["H3"] and sup["H4b"] and sup["H5"]
                cnt["full_with_4a"] += all(sup.values())
            out[f"{sname}_K{K}"] = {k: v / NSIM for k, v in cnt.items()}
            print(sname, K, out[f"{sname}_K{K}"], flush=True)
    thr = [ALPHA / (5 - i) for i in range(5)]
    attain = {str(m): dict(min_p=2.0 ** -m, reaches_first_threshold_0_01=2.0 ** -m <= 0.01 + 1e-15,
                           family_attainable_k5=bool(SE.family_attainable(m, k=5))) for m in (6, 7, 12, 16, 20)}
    _save("power", dict(method="smoothed bootstrap (h = 0.3 SD), joint table draw over the 13 tier-A tables for H1, H2, H3, H5; regret "
                        "drawn from the 9 AM-15B values independently; exact one-sided signed-rank p by DP; graphical Holm k = 5 with "
                        "child H4a; SUPPORT = rejection plus more than 60 % of tables beyond the bar (H1, H2, H3, H5); "
                        f"{NSIM} draws per cell; seed {SIM_SEED}",
                        inputs=dict(vpr_A1_seed0=dict(zip(tabs, vpr_a1.tolist())), vpr_A13_am17=dict(zip(tabs, vpr_a13.tolist())),
                                    dfr_seed0=dict(zip(tabs, dfr.tolist())), extra_err_seed0=dict(zip(tabs, ee.tolist())),
                                    regret9=dict(zip(sorted(an), reg9.tolist())), regret_seed_sd_median=seed_sd_reg),
                        scenarios=scen, holm_thresholds_k5=thr, attainability=attain, graph_self_test=_self_test(), results=out))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("noise", "all"):
        stage_noise()
    if stage in ("extract", "all"):
        stage_extract()
    if stage in ("power", "all"):
        stage_power()
