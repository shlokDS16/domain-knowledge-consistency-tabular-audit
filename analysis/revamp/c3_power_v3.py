"""C-3 plan v3 (PRP4-S36, hypothesis-designer): stored-file arithmetic for CONF_PLAN_v3.md. CPU only, no model is fitted.

Adapted from analysis/revamp/c3_power_v2.py (unchanged). Reads runs/C3-plan/power_v2.json (blocks noise, extract; read only),
runs/C02-am17/am17.json and runs/C02-am15-rule/analysis.json. Writes runs/C3-plan/power_v3.json.

Stages:
  s5     - S5 (grid-invariant end-to-end wrong-way decision share, CONF_PLAN_v3 6.4) and S6 (change in decision errors at the
           realised value, err(A1) - err(A2f)) per tier-A table at split seed 0, from the stored AM-11 overlay curves with the
           frozen exclusions of am15_flips.flip_counts. Needs the frozen modules: run with .venv-am17/Scripts/python.exe.
  power  - family k = 4 (H1, H2, H3, H4b) with children H4a (regret < 1 %) and H4c (rule beats both fixed actions,
           intersection-union), graphical Holm (Bretz et al. 2009). H-C3.5 is estimation only in v3. Power per fixed K = 7..20,
           then averaged over the accepted-table count K = min(Binomial(51, yield), 20) for yields 0.25 and 0.15; K < 7 means
           estimation only (no class). Decider routes are the binding YES routes of C3_ACCEPT_E1/E2/CODEX.md.

Fixed before this script was first run (2026-12-10, CONF_PLAN_v3): bars of v2 (0.05, 0.01, log 1.02, log 1.01); S5 route bar
0.005 is E2's (C3_ACCEPT_E2.md Q2), not the designer's; share rule 0.60 / 0.40; H4c has no margin (superiority, 0).
Usage: python analysis/revamp/c3_power_v3.py s5|power|all
"""
from __future__ import annotations

import json
import sys
from math import comb
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
V2 = ROOT / "runs" / "C3-plan" / "power_v2.json"
OUT = ROOT / "runs" / "C3-plan" / "power_v3.json"
FROZEN = ROOT / "analysis" / "revamp" / "main"
STAGING = ROOT / "research" / "revamp" / "design" / "am15_staging"
for p in (str(FROZEN), str(STAGING)):
    if p not in sys.path:
        sys.path.insert(0, p)

VPR_BAR = 0.05
SEPI_DFR = 0.01
BAR_4B = float(np.log(1.02))
BAR_4A = float(np.log(1.01))
S5_BAR_E2 = 0.005
SHARE_SUPPORT, SHARE_REFUTE = 0.60, 0.40
ALPHA = 0.05
POOL_N = 51
K_CAP = 20
K_MIN_EVAL = 7
K_DECIDER = 12
YIELDS = {"y25": 0.25, "y15": 0.15}
NSIM = 2000
SIM_SEED = 20261211


def _load(p):
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {}


def _save(block, val):
    d = _load(OUT)
    d[block] = val
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(d, indent=1, default=float), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ s5
def stage_s5(run_dir="runs/C02-am11-overlay", seed=0):
    import am15_flips as F
    import constants as K
    import executors as EX
    import roster as RO
    import analyze_main as AM
    import repairs as RP
    from data_loader import load_table
    from endpoints import dedup_rows
    from engine import probe_rows
    import csv
    cfg = RO.load_config(FROZEN / "main_config.json")
    with (ROOT / cfg["sign_file"]).open(encoding="utf-8", newline="") as f:
        sign_rows = list(csv.DictReader(f))
    runs = ROOT / run_dir
    per = {}
    for table in F.TABLES:
        tb = load_table(cfg, table, seed, after_freeze=True, root=ROOT)
        if tb["task"] == "clf" and len(np.unique(tb["y"])) != 2:
            continue
        feats = EX.signed_features(sign_rows, table, tb["names"], verified_only=True,
                                   feature_map=(tb.get("meta") or {}).get("feature_map"))
        folds = EX.make_folds(tb["task"], tb["y"], tb["X"], seed)
        floor = float(json.loads((runs / "floors" / f"{table}.json").read_text(encoding="utf-8"))["floor_abs_p99"])
        curves = AM.load_curves(runs, table, seed, "A1")
        y = np.asarray(tb["y"], float)
        fv = {}
        for name, col, sign in feats:
            if curves is None or name not in curves or len(curves[name]) != len(folds):
                continue
            agg = dict(rows=0, s5=0, flip_rows=0, errA1=0, errA2=0, rows_own=0)
            for fi, ((tr, te), (xg, Fc)) in enumerate(zip(folds, curves[name])):
                pidx = probe_rows(seed * 100 + fi, len(te), K.PROBE_ROWS)
                Xp, yp = tb["X"][te][pidx], y[te][pidx]
                c, _ = F.threshold_pair(tb["task"], y[tr])
                m = F.flip_counts(xg, Fc, sign, c, K.E1_TOLERANCE, floor)
                agg["flip_rows"] += m["flip_rows"]
                pos = float(np.unique(y[tr][np.isfinite(y[tr])])[-1]) if tb["task"] == "clf" else None
                for r, (xs, fs) in enumerate(dedup_rows(np.asarray(xg), np.asarray(Fc))):
                    if len(xs) - 1 < max(K.MIN_ADMISSIBLE_PAIRS, 1):
                        continue
                    rg = float(np.max(fs) - np.min(fs))
                    if rg < 100.0 * floor:
                        continue
                    agg["rows"] += 1
                    lo_pos, hi_pos = fs[0] >= c, fs[-1] >= c
                    wrong = (lo_pos and not hi_pos) if sign == 1 else ((not lo_pos) and hi_pos)
                    beyond = sign * (fs[-1] - fs[0]) < -K.E1_TOLERANCE * rg
                    agg["s5"] += int(wrong and beyond)
                    v_own = Xp[r, col]
                    if not np.isfinite(v_own):
                        continue        # v3 S6 rule: a row with a missing own value leaves the S6 denominator
                    hit = np.where(np.isclose(xs, v_own, rtol=0, atol=1e-9))[0]
                    if not len(hit):
                        raise RuntimeError(f"{table} s{seed} {name} f{fi} row {r}: own value not on grid")
                    j = int(hit[0])
                    f1 = float(fs[j])
                    f2 = float(RP.grid_pava_readoff(fs[None, :], [j], sign)[0])
                    truth = (yp[r] == pos) if pos is not None else (yp[r] >= c)
                    agg["rows_own"] += 1
                    agg["errA1"] += int((f1 >= c) != truth)
                    agg["errA2"] += int((f2 >= c) != truth)
            if agg["rows"] == 0:
                continue
            fv[name] = dict(rows=agg["rows"], s5=agg["s5"] / agg["rows"], dfr=agg["flip_rows"] / agg["rows"],
                            s6=((agg["errA1"] - agg["errA2"]) / agg["rows_own"]) if agg["rows_own"] else float("nan"))
        if fv:
            per[table] = dict(features=fv, s5=float(np.median([v["s5"] for v in fv.values()])),
                              dfr=float(np.median([v["dfr"] for v in fv.values()])),
                              s6=float(np.median([v["s6"] for v in fv.values() if np.isfinite(v["s6"])])))
        print("done", table, flush=True)
    v2 = _load(V2)["extract"]["per_table"]
    check = {t: dict(dfr_v3=per[t]["dfr"], dfr_v2_seed0=v2.get(t, {}).get("seed0", {}).get("dfr")) for t in per}
    import stats_exact as SE
    s5 = [per[t]["s5"] for t in sorted(per)]
    s6 = [per[t]["s6"] for t in sorted(per)]
    summ = dict(n_tables=len(per), s5_hl=SE.hl_interval(s5, 0.95), s5_share_above_0_005=float(np.mean(np.array(s5) > S5_BAR_E2)),
                s6_hl=SE.hl_interval(s6, 0.95), s6_share_below_0=float(np.mean(np.array(s6) < 0)))
    _save("extract_s5", dict(source=f"{run_dir} curves, seed {seed}; exclusions as am15_flips.flip_counts; S6 by grid_pava_readoff",
                             note="planning values from outcome-seen tier-A tables; not citable as findings",
                             per_table=per, dfr_check_against_v2=check, summary=summ))
    print(json.dumps(summ, indent=1, default=float))


# ------------------------------------------------------------------------------------------------ tests and graph
def _sr_p(d, alternative):
    """Exact one-sided signed-rank p (zeros dropped, midranks) by subset-sum DP on doubled ranks (as c3_power_v2)."""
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
        cnt[v:] = cnt[v:] + cnt[:-v].copy()
    cnt /= 2.0 ** m
    p = float(cnt[: t + 1].sum()) if alternative == "less" else float(cnt[t:].sum())
    return p, m


NODES = ["H1", "H2", "H3", "H4b", "H4a", "H4c"]


def graph_v3():
    """Initial weights and transition matrix of CONF_PLAN_v3 6.5."""
    w = {"H1": 0.25, "H2": 0.25, "H3": 0.25, "H4b": 0.25, "H4a": 0.0, "H4c": 0.0}
    g = {i: {j: 0.0 for j in NODES} for i in NODES}
    for i in ("H1", "H2", "H3"):
        for j in ("H1", "H2", "H3", "H4b"):
            if j != i:
                g[i][j] = 1 / 3
    g["H4b"]["H4a"] = 0.5
    g["H4b"]["H4c"] = 0.5
    for a, b in (("H4a", "H4c"), ("H4c", "H4a")):
        g[a][b] = 0.5
        for j in ("H1", "H2", "H3"):
            g[a][j] = 1 / 6
    return w, g


def graphical_holm(p, alpha=ALPHA):
    """Bretz et al. (2009) Algorithm 1. Returns (rejected set, local level at rejection, final weights)."""
    w, g = graph_v3()
    active, rej, lvl = list(NODES), set(), {}
    while True:
        cand = [n for n in active if w[n] > 0 and p[n] <= w[n] * alpha + 1e-15]
        if not cand:
            break
        j = min(cand, key=lambda n: (p[n] / (w[n] * alpha), NODES.index(n)))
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
        w = {**{n: 0.0 for n in NODES}, **nw}
        g = {i: {k: (ng[i][k] if (i in ng and k in ng[i]) else 0.0) for k in NODES} for i in NODES}
    return rej, lvl, w


def _self_test():
    out = []
    # 1. children never without H4b
    rej, _, _ = graphical_holm(dict(H1=1e-6, H2=1e-6, H3=1e-6, H4b=0.5, H4a=1e-9, H4c=1e-9))
    assert not ({"H4a", "H4c", "H4b"} & rej), rej
    out.append("children not rejectable without H4b")
    # 2. H4b rejected, H4a rejected, H4c not
    rej, lv, _ = graphical_holm(dict(H1=1e-6, H2=1e-6, H3=1e-6, H4b=1e-6, H4a=0.02, H4c=0.9))
    assert {"H4b", "H4a"} <= rej and "H4c" not in rej, rej
    out.append("H4b and H4a without H4c")
    # 3. first-step levels: 0.0125 for each primary
    rej, lv, _ = graphical_holm(dict(H1=0.0124, H2=0.9, H3=0.9, H4b=0.9, H4a=0.9, H4c=0.9))
    assert rej == {"H1"} and abs(lv["H1"] - 0.0125) < 1e-12, (rej, lv)
    out.append("initial level 0.0125")
    # 4. after H1, H2, H3 rejected the whole weight sits on H4b (level 0.05)
    rej, lv, _ = graphical_holm(dict(H1=1e-4, H2=1e-4, H3=1e-4, H4b=0.049, H4a=0.9, H4c=0.9))
    assert "H4b" in rej and abs(lv["H4b"] - 0.05) < 1e-12, lv
    out.append("H4b at 0.05 after H1-H3")
    # 5. weight parked on unrejected children: H3 last is held below 0.05
    rej, lv, w = graphical_holm(dict(H1=1e-4, H2=1e-4, H4b=1e-4, H3=0.04, H4a=0.9, H4c=0.9))
    assert "H3" not in rej, (rej, w)
    out.append("parking: H3 at %.4f when H4a, H4c unrejected" % (w["H3"] * ALPHA))
    # 6. FWER under the global null with p(H4a) >= p(H4b) (nested bars) and H4c independent
    rng = np.random.default_rng(7)
    hits = 0
    n = 40000
    for _ in range(n):
        u = rng.uniform(size=6)
        p = dict(H1=u[0], H2=u[1], H3=u[2], H4b=u[3], H4a=max(u[3], u[4]), H4c=u[5])
        rej, _, _ = graphical_holm(p)
        hits += bool(rej)
    fwer = hits / n
    assert fwer <= 0.055, fwer
    out.append(f"FWER global null {fwer:.4f} ({n} draws)")
    return out


def _hl(x):
    import stats_exact as SE
    return SE.hl_interval(np.asarray(x, float), 0.95), SE.hl_interval(np.asarray(x, float), 0.90)


def _classes(x, bar, rej_node, m_nonzero):
    """6.6 classes for H1, H2, H3 (greater alternative)."""
    if m_nonzero < K_MIN_EVAL:
        return "NOT_EVALUABLE"
    share = float(np.mean(np.asarray(x) > bar))
    if rej_node and share > SHARE_SUPPORT:
        return "SUPPORT"
    two, _ = _hl(x)
    if two["est"] <= bar and (two["hi"] <= bar or share <= SHARE_REFUTE):
        return "REFUTE"
    return "INCONCLUSIVE"


def _h4_class(rg, rej, m_nonzero):
    if m_nonzero < K_MIN_EVAL:
        return "NOT_EVALUABLE"
    if {"H4b", "H4a"} <= rej and np.mean(rg > BAR_4A) <= SHARE_REFUTE:
        return "BELOW_1"
    if "H4b" in rej and np.mean(rg > BAR_4B) <= SHARE_REFUTE:
        return "BELOW_2"
    return "NOT_SHOWN_BELOW_2"


def stage_power():
    import stats_exact as SE
    v2 = _load(V2)
    ex = v2["extract"]["per_table"]
    s5blk = _load(OUT).get("extract_s5", {}).get("per_table", {})
    tabs = sorted(ex)
    if sorted(s5blk) != tabs:
        raise SystemExit(f"run stage s5 first (tables {sorted(s5blk)} vs {tabs})")
    vpr_a1 = np.array([ex[t]["seed0"]["vpr"] for t in tabs])
    dfr = np.array([ex[t]["seed0"]["dfr"] for t in tabs])
    s5 = np.array([s5blk[t]["s5"] for t in tabs])
    am17 = _load(ROOT / "runs" / "C02-am17" / "am17.json")["estimands"]["G1"]["per_table"]
    vpr_a13 = np.array([am17[t] for t in tabs])
    an = _load(ROOT / "runs" / "C02-am15-rule" / "analysis.json")["per_table"]
    t9 = sorted(an)
    reg9 = np.array([an[t]["regret"] for t in t9])
    rvt9 = np.array([an[t]["R_vs_T"] for t in t9])     # log(L_R / L_always-A2)
    rvg9 = np.array([an[t]["R_vs_G"] for t in t9])     # log(L_R / L_always-tree)
    seed_sd_reg = float(v2["noise"]["summary"]["regret_seed_sd"]["median"])
    scen = {"optimistic": dict(vpr_scale=1.0, dfr_scale=1.0, reg_shift=0.0, reg_extra_sd=0.0),
            "pessimistic": dict(vpr_scale=0.5, dfr_scale=0.6, reg_shift=0.003, reg_extra_sd=seed_sd_reg)}
    keys = ["H1_SUPPORT", "H1_REFUTE", "H2_SUPPORT", "H3_SUPPORT", "H4b_rej", "H4a_rej", "H4c_rej", "H4_BELOW_2_or_1",
            "H4_BELOW_1", "S5_E2_cond", "E1_route", "E2_route", "CODEX_route_class", "CODEX_route_H4b", "all_three", "any_one"]
    rng = np.random.default_rng(SIM_SEED)
    fixed = {}
    for sname, s in scen.items():
        for K in range(K_MIN_EVAL, K_CAP + 1):
            cnt = {k: 0 for k in keys}
            for _ in range(NSIM):
                idx = rng.integers(0, len(tabs), K)

                def sm(arr, scale=1.0):
                    sd = float(np.std(arr, ddof=1))
                    return np.clip(scale * arr[idx] + rng.normal(0, 0.3 * sd * scale, K), 0, None)
                v1, v2_, dd = sm(vpr_a1, s["vpr_scale"]), sm(vpr_a13, s["vpr_scale"]), sm(dfr, s["dfr_scale"])
                e5 = sm(s5, s["dfr_scale"])
                j9 = rng.integers(0, len(t9), K)

                def sr(arr):
                    sd = float(np.std(arr, ddof=1))
                    return arr[j9] + rng.normal(0, 0.3 * sd, K) + s["reg_shift"] + rng.normal(0, s["reg_extra_sd"], K)
                rg, rt, rgg = sr(reg9), sr(rvt9), sr(rvg9)
                p1, m1 = _sr_p(v1 - VPR_BAR, "greater")
                p2, m2 = _sr_p(v2_ - VPR_BAR, "greater")
                p3, m3 = _sr_p(dd - SEPI_DFR, "greater")
                p4b, m4 = _sr_p(rg - BAR_4B, "less")
                p4a, _ = _sr_p(rg - BAR_4A, "less")
                p4c = max(_sr_p(rt, "less")[0], _sr_p(rgg, "less")[0])     # intersection-union over the two fixed actions
                rej, _, _ = graphical_holm(dict(H1=p1, H2=p2, H3=p3, H4b=p4b, H4a=p4a, H4c=p4c))
                c1 = _classes(v1, VPR_BAR, "H1" in rej, m1)
                c2 = _classes(v2_, VPR_BAR, "H2" in rej, m2)
                c3 = _classes(dd, SEPI_DFR, "H3" in rej, m3)
                c4 = _h4_class(rg, rej, m4)
                b5 = SE.hl_interval(e5, 0.90)
                s5ok = b5["est"] >= S5_BAR_E2 and b5["lo"] > 0
                h4ok = c4 in ("BELOW_2", "BELOW_1")
                e1 = K >= K_DECIDER and h4ok and c3 == "SUPPORT" and c2 == "SUPPORT" and c1 != "REFUTE"
                e2 = K >= K_DECIDER and c1 == "SUPPORT" and c2 == "SUPPORT" and c3 == "SUPPORT" and s5ok and h4ok
                cx = c1 == "SUPPORT" and h4ok
                vals = dict(H1_SUPPORT=c1 == "SUPPORT", H1_REFUTE=c1 == "REFUTE", H2_SUPPORT=c2 == "SUPPORT",
                            H3_SUPPORT=c3 == "SUPPORT", H4b_rej="H4b" in rej, H4a_rej="H4a" in rej, H4c_rej="H4c" in rej,
                            H4_BELOW_2_or_1=h4ok, H4_BELOW_1=c4 == "BELOW_1", S5_E2_cond=s5ok, E1_route=e1, E2_route=e2,
                            CODEX_route_class=cx, CODEX_route_H4b=c1 == "SUPPORT" and "H4b" in rej,
                            all_three=e1 and e2 and cx, any_one=e1 or e2 or cx)
                for k in keys:
                    cnt[k] += bool(vals[k])
            fixed[f"{sname}_K{K}"] = {k: v / NSIM for k, v in cnt.items()}
            print(sname, K, {k: round(v, 3) for k, v in fixed[f"{sname}_K{K}"].items()}, flush=True)

    def kdist(y):
        pk = np.array([comb(POOL_N, k) * y ** k * (1 - y) ** (POOL_N - k) for k in range(POOL_N + 1)])
        capped = np.zeros(K_CAP + 1)
        for k, pr in enumerate(pk):
            capped[min(k, K_CAP)] += pr
        return capped
    expected = {}
    kinfo = {}
    for yn, y in YIELDS.items():
        pk = kdist(y)
        kinfo[yn] = dict(yield_=y, mean_K=float(np.dot(np.arange(K_CAP + 1), pk)), sd_K=float(np.sqrt(np.dot((np.arange(K_CAP + 1) - np.dot(np.arange(K_CAP + 1), pk)) ** 2, pk))),
                         P_K_lt_7=float(pk[:K_MIN_EVAL].sum()), P_K_lt_12=float(pk[:K_DECIDER].sum()),
                         P_K_ge_12=float(pk[K_DECIDER:].sum()), P_K_ge_16=float(pk[16:].sum()), P_K_eq_cap20=float(pk[K_CAP]),
                         pmf={str(k): float(pk[k]) for k in range(K_CAP + 1)})
        for sname in scen:
            expected[f"{sname}_{yn}"] = {k: float(sum(pk[K] * fixed[f"{sname}_K{K}"][k] for K in range(K_MIN_EVAL, K_CAP + 1)))
                                         for k in keys}
    attain = {str(m): dict(min_p=2.0 ** -m, reaches_0_0125=2.0 ** -m <= 0.0125 + 1e-15,
                           family_attainable_k4=bool(SE.family_attainable(m, k=4))) for m in (6, 7, 8, 12, 16, 20)}
    seen = dict(R_vs_always_A2=SE.hl_interval(rvt9, 0.95), R_vs_always_tree=SE.hl_interval(rvg9, 0.95),
                p_iut_seen=max(_sr_p(rvt9, "less")[0], _sr_p(rvg9, "less")[0]))
    _save("power", dict(
        method=("smoothed bootstrap (h = 0.3 SD) over the 13 tier-A tables (VPR A1, VPR A13, DFR, S5 drawn jointly) and the 9 AM-15B "
                "tables (regret, R_vs_T, R_vs_G drawn jointly, independent of the 13); exact one-sided signed-rank p by DP; graph of "
                "CONF_PLAN_v3 6.5 (k = 4, children H4a and H4c); classes of 6.6 including the H-C3.4 share rule; H4c p = max of the "
                "two one-sided p (intersection-union); decider routes from C3_ACCEPT_E1/E2/CODEX.md; "
                f"{NSIM} draws per (scenario, K); K = min(Binomial({POOL_N}, yield), {K_CAP}); K < {K_MIN_EVAL} counts as no class"),
        seed=SIM_SEED, scenarios=scen, k_distribution=kinfo, expected_over_K=expected, fixed_K=fixed,
        attainability=attain, graph_self_test=_self_test(), seen_rule_vs_fixed=seen,
        inputs=dict(tables13=tabs, s5_seed0=dict(zip(tabs, s5.tolist())), tables9=t9, R_vs_T=rvt9.tolist(), R_vs_G=rvg9.tolist(),
                    regret9=reg9.tolist(), regret_seed_sd_median=seed_sd_reg,
                    note="VPR A1, VPR A13, DFR, regret as power_v2.json inputs; v2 file read only")))
    print(json.dumps({"k": kinfo, "expected": expected}, indent=1, default=float)[:6000])


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("s5", "all"):
        stage_s5()
    if stage in ("power", "all"):
        stage_power()
