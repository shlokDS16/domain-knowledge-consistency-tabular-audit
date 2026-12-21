"""C-3 plan v4 (PRP4-S36, hypothesis-designer): graph, FWER and power arithmetic for CONF_PLAN_v4.md. CPU only, no model.

Changes against c3_power_v3.py (imported, not edited):
  1. Graph v4 (CONF_PLAN_v4 6.5.2): H4b passes its whole weight to H4a; H4a passes 1/2 to H4c and 1/6 to each of H1-H3;
     H4c passes 1/3 to each of H1-H3. Primaries unchanged (1/4 each, 1/3 to each other primary and to H4b).
  2. H4c test (CONF_PLAN_v4 6.5.1): per contrast an exact one-sided sign test over ALL usable tables, zero differences counted
     as not favourable (H0: P(d < 0) <= 1/2); p_4c = max(p_A2, p_G) (intersection-union). Replaces the zero-dropping
     signed-rank test of v3 (red-team N4).
Stages:
  fwer   - minimum local level per node over all 720 rejection orders; null FWER over every configuration of true nulls
           consistent with the nesting (H4b null true implies H4a null true), independent and comonotone p, 40,000 draws
           per cell, 400,000-draw repeat of the worst cell; graph self-test. Output runs/C3-plan/fwer_v4.json.
  power  - the v3 power simulation with the v4 graph and H4c test, same seed and the same draw sequence as v3 (so H1-H4a
           p-values are identical draw by draw); K distribution at yields 0.10, 0.15, 0.20, 0.25 (binomial) and a
           beta-binomial sensitivity (intra-class correlation 0.10). Output runs/C3-plan/power_v4.json.
Reads runs/C3-plan/power_v3.json (extract_s5, read only), power_v2.json, am17.json, C02-am15-rule/analysis.json.
Usage: .venv-am17/Scripts/python.exe analysis/revamp/c3_power_v4.py fwer|power|all
"""
from __future__ import annotations

import itertools
import json
import sys
from math import comb, lgamma, exp
from multiprocessing import Pool
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import c3_power_v3 as V3  # noqa: E402  (adds the frozen module paths)

ROOT = V3.ROOT
OUT_FWER = ROOT / "runs" / "C3-plan" / "fwer_v4.json"
OUT_POW = ROOT / "runs" / "C3-plan" / "power_v4.json"
NODES = V3.NODES
ALPHA = V3.ALPHA


def graph_v4():
    w = {"H1": 0.25, "H2": 0.25, "H3": 0.25, "H4b": 0.25, "H4a": 0.0, "H4c": 0.0}
    g = {i: {j: 0.0 for j in NODES} for i in NODES}
    for i in ("H1", "H2", "H3"):
        for j in ("H1", "H2", "H3", "H4b"):
            if j != i:
                g[i][j] = 1 / 3
    g["H4b"]["H4a"] = 1.0
    g["H4a"]["H4c"] = 0.5
    for j in ("H1", "H2", "H3"):
        g["H4a"][j] = 1 / 6
        g["H4c"][j] = 1 / 3
    return w, g


def _update(w, g, active, j):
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
    return w, g


def graphical_holm(p, alpha=ALPHA, graph=graph_v4):
    """Bretz et al. (2009) Algorithm 1. Returns (rejected set, local level at rejection, final weights)."""
    w, g = graph()
    active, rej, lvl = list(NODES), set(), {}
    while True:
        cand = [n for n in active if w[n] > 0 and p[n] <= w[n] * alpha + 1e-15]
        if not cand:
            break
        j = min(cand, key=lambda n: (p[n] / (w[n] * alpha), NODES.index(n)))
        rej.add(j)
        lvl[j] = w[j] * alpha
        active.remove(j)
        assert abs(sum(w[n] for n in active) + w[j] - sum(w.values())) < 1e-12
        w, g = _update(w, g, active, j)
        assert sum(w.values()) <= 1.0 + 1e-12
    return rej, lvl, w


def sign_p_less(d):
    """Exact one-sided sign test, zeros counted as not favourable: H0 P(d<0) <= 1/2. Returns (p, n_usable, n_neg)."""
    d = np.asarray(d, float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        return 1.0, 0, 0
    k = int((d < 0).sum())
    p = sum(comb(n, j) for j in range(k, n + 1)) / 2.0 ** n
    return float(p), n, k


# ------------------------------------------------------------------------------------------------ fwer
def min_levels():
    """Weight at rejection of each node over every feasible rejection order of all six nodes."""
    best = {n: 1.0 for n in NODES}
    h4c_given_h4a = []
    for order in itertools.permutations(NODES):
        w, g = graph_v4()
        active = list(NODES)
        ok = True
        at = {}
        for j in order:
            if w[j] <= 0:
                ok = False
                break
            at[j] = w[j]
            active.remove(j)
            w, g = _update(w, g, active, j)
        if not ok:
            continue
        for n in NODES:
            best[n] = min(best[n], at[n])
        if order.index("H4c") == order.index("H4a") + 1:
            h4c_given_h4a.append((at["H4a"], at["H4c"]))
    # smallest H4a weight at rejection that gives H4c a level >= 2^-7 when H4c is tested right after H4a (no later inflow)
    thr = min((a for a, c in h4c_given_h4a if c * ALPHA >= 2.0 ** -7 - 1e-15), default=None)
    return {n: dict(min_weight=best[n], min_level=best[n] * ALPHA) for n in NODES}, thr


def _cell(args):
    true_set, dep, n, seed = args
    rng = np.random.default_rng(seed)
    hits = 0
    for _ in range(n):
        u = rng.uniform(size=6)
        if dep == "comonotone":
            u[:] = u[0]
        p = {k: 1e-12 for k in NODES}
        for i, k in enumerate(NODES):
            if k in true_set:
                p[k] = float(u[i])
        if "H4a" in true_set and "H4b" in true_set:
            p["H4a"] = max(p["H4a"], p["H4b"])  # nested bars: p4a >= p4b
        rej, _, _ = graphical_holm(p)
        hits += bool(rej & set(true_set))
    return sorted(true_set), dep, hits / n


def _self_test():
    out = []
    rej, _, _ = graphical_holm(dict(H1=1e-6, H2=1e-6, H3=1e-6, H4b=0.5, H4a=1e-9, H4c=1e-9))
    assert not ({"H4a", "H4c", "H4b"} & rej), rej
    out.append("children not rejectable without H4b")
    rej, _, _ = graphical_holm(dict(H1=0.9, H2=0.9, H3=0.9, H4b=1e-6, H4a=0.5, H4c=1e-9))
    assert "H4c" not in rej and "H4b" in rej, rej
    out.append("H4c not rejectable without H4a")
    rej, lv, _ = graphical_holm(dict(H1=0.9, H2=0.9, H3=0.9, H4b=1e-6, H4a=0.0124, H4c=0.9))
    assert {"H4b", "H4a"} <= rej and abs(lv["H4a"] - 0.0125) < 1e-12, lv
    out.append("H4a at 0.0125 after H4b alone (whole weight)")
    rej, lv, _ = graphical_holm(dict(H1=0.9, H2=0.9, H3=0.9, H4b=1e-6, H4a=1e-6, H4c=0.0062))
    assert "H4c" in rej and abs(lv["H4c"] - 0.00625) < 1e-12, lv
    out.append("H4c at 0.00625 after H4b, H4a alone")
    rej, lv, _ = graphical_holm(dict(H1=0.0124, H2=0.9, H3=0.9, H4b=0.9, H4a=0.9, H4c=0.9))
    assert rej == {"H1"} and abs(lv["H1"] - 0.0125) < 1e-12, (rej, lv)
    out.append("initial level 0.0125")
    rej, lv, _ = graphical_holm(dict(H1=1e-4, H2=1e-4, H3=1e-4, H4b=0.049, H4a=0.9, H4c=0.9))
    assert "H4b" in rej and abs(lv["H4b"] - 0.05) < 1e-12, lv
    out.append("H4b at 0.05 after H1-H3")
    rej, lv, w = graphical_holm(dict(H1=1e-4, H2=1e-4, H4b=1e-4, H4a=1e-4, H3=0.04, H4c=0.9))
    out.append("return: H3 last after H1, H2, H4b, H4a rejected holds level %.4f" % (w["H3"] * ALPHA))
    rej, lv, w = graphical_holm(dict(H1=1e-4, H2=1e-4, H4b=1e-4, H4a=1e-4, H3=0.04, H4c=0.9), graph=V3.graph_v3)
    out.append("v3 graph, same case: H3 holds level %.4f" % (w["H3"] * ALPHA))
    rej, lv, w = graphical_holm(dict(H1=1e-4, H2=1e-4, H4b=1e-4, H3=0.04, H4a=0.9, H4c=0.9))
    out.append("parking: H3 last with H4a unrejected holds level %.4f" % (w["H3"] * ALPHA))
    rej, lv, w = graphical_holm(dict(H1=1e-4, H2=1e-4, H4b=1e-4, H3=0.04, H4a=0.9, H4c=0.9), graph=V3.graph_v3)
    out.append("v3 graph, same case: H3 holds level %.4f" % (w["H3"] * ALPHA))
    return out


def stage_fwer():
    lv, thr = min_levels()
    cells = []
    seed = 4000
    for k in range(1, 7):
        for ts in itertools.combinations(NODES, k):
            if "H4b" in ts and "H4a" not in ts:
                continue  # H4b null (regret >= log 1.02) implies H4a null (regret >= log 1.01)
            for dep in ("independent", "comonotone"):
                seed += 1
                cells.append((ts, dep, 40000, seed))
    with Pool(min(22, len(cells))) as pool:
        res = pool.map(_cell, cells)
    res.sort(key=lambda r: -r[2])
    worst = res[0]
    with Pool(20) as pool:
        rep = pool.map(_cell, [(tuple(worst[0]), worst[1], 20000, 900000 + i) for i in range(20)])
    rep_fwer = float(np.mean([r[2] for r in rep]))
    gn = [r for r in res if len(r[0]) == 6 and r[1] == "independent"][0][2]
    with Pool(20) as pool:
        gn_rep = pool.map(_cell, [(tuple(NODES), "independent", 20000, 950000 + i) for i in range(20)])
    gn_rep = float(np.mean([r[2] for r in gn_rep]))
    attain = {str(m): dict(min_p_one_sided=2.0 ** -m,
                           reaches_0_0125=2.0 ** -m <= 0.0125 + 1e-15, reaches_0_00625=2.0 ** -m <= 0.00625 + 1e-15)
              for m in (6, 7, 8, 12, 16, 20)}
    out = dict(
        graph="CONF_PLAN_v4 6.5.2: H1-H3 1/4 each, 1/3 to each other primary and to H4b; H4b 1/4, 1 to H4a; "
              "H4a 0, 1/2 to H4c, 1/6 to each of H1-H3; H4c 0, 1/3 to each of H1-H3",
        min_level_over_720_orders=lv,
        h4a_weight_needed_for_h4c_level_ge_2pow_minus7=thr,
        attainability=attain,
        fwer_cells_n=len(res), fwer_draws_per_cell=40000,
        fwer_max_cell=dict(true_nulls=worst[0], dependence=worst[1], fwer=worst[2]),
        fwer_max_cell_repeat=dict(draws=400000, fwer=rep_fwer, se=float(np.sqrt(rep_fwer * (1 - rep_fwer) / 400000))),
        fwer_global_null_independent=gn, fwer_global_null_independent_400k=gn_rep,
        fwer_global_null_exact_independent=1 - (1 - 0.0125) ** 4,
        fwer_top10=[dict(true_nulls=r[0], dependence=r[1], fwer=r[2]) for r in res[:10]],
        mc_se_per_cell_at_0_05=float(np.sqrt(0.05 * 0.95 / 40000)),
        self_test=_self_test(),
        note="false nulls p = 1e-12; true nulls uniform (independent) or all equal (comonotone); nested p4a >= p4b when both "
             "nulls are true; H4c p uniform when its null is true (boundary of the intersection-union null)")
    OUT_FWER.parent.mkdir(parents=True, exist_ok=True)
    OUT_FWER.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("min_level_over_720_orders", "h4a_weight_needed_for_h4c_level_ge_2pow_minus7",
                                          "fwer_max_cell", "fwer_max_cell_repeat", "fwer_global_null_independent",
                                          "self_test")}, indent=1, default=float))


# ------------------------------------------------------------------------------------------------ power
def _kdist_binom(y, n=V3.POOL_N, cap=V3.K_CAP):
    pk = np.array([comb(n, k) * y ** k * (1 - y) ** (n - k) for k in range(n + 1)])
    c = np.zeros(cap + 1)
    for k, pr in enumerate(pk):
        c[min(k, cap)] += pr
    return c


def _kdist_betabinom(y, icc, n=V3.POOL_N, cap=V3.K_CAP):
    a = y * (1 - icc) / icc
    b = (1 - y) * (1 - icc) / icc

    def lbeta(x, z):
        return lgamma(x) + lgamma(z) - lgamma(x + z)
    pk = np.array([comb(n, k) * exp(lbeta(k + a, n - k + b) - lbeta(a, b)) for k in range(n + 1)])
    pk /= pk.sum()
    c = np.zeros(cap + 1)
    for k, pr in enumerate(pk):
        c[min(k, cap)] += pr
    return c


def _kinfo(pk):
    ks = np.arange(len(pk))
    mu = float(np.dot(ks, pk))
    return dict(mean_K=mu, sd_K=float(np.sqrt(np.dot((ks - mu) ** 2, pk))), P_K_lt_7=float(pk[:7].sum()),
                P_K_lt_12=float(pk[:12].sum()), P_K_ge_12=float(pk[12:].sum()), P_K_ge_16=float(pk[16:].sum()),
                P_K_eq_cap20=float(pk[-1]))


def stage_power():
    import stats_exact as SE
    v2 = V3._load(V3.V2)
    ex = v2["extract"]["per_table"]
    s5blk = V3._load(V3.OUT).get("extract_s5", {}).get("per_table", {})
    tabs = sorted(ex)
    assert sorted(s5blk) == tabs
    vpr_a1 = np.array([ex[t]["seed0"]["vpr"] for t in tabs])
    dfr = np.array([ex[t]["seed0"]["dfr"] for t in tabs])
    s5 = np.array([s5blk[t]["s5"] for t in tabs])
    am17 = V3._load(ROOT / "runs" / "C02-am17" / "am17.json")["estimands"]["G1"]["per_table"]
    vpr_a13 = np.array([am17[t] for t in tabs])
    an = V3._load(ROOT / "runs" / "C02-am15-rule" / "analysis.json")["per_table"]
    t9 = sorted(an)
    reg9 = np.array([an[t]["regret"] for t in t9])
    rvt9 = np.array([an[t]["R_vs_T"] for t in t9])
    rvg9 = np.array([an[t]["R_vs_G"] for t in t9])
    seed_sd_reg = float(v2["noise"]["summary"]["regret_seed_sd"]["median"])
    scen = {"optimistic": dict(vpr_scale=1.0, dfr_scale=1.0, reg_shift=0.0, reg_extra_sd=0.0),
            "pessimistic": dict(vpr_scale=0.5, dfr_scale=0.6, reg_shift=0.003, reg_extra_sd=seed_sd_reg)}
    keys = ["H1_SUPPORT", "H1_REFUTE", "H2_SUPPORT", "H3_SUPPORT", "H4b_rej", "H4a_rej", "H4c_rej", "H4_BELOW_2_or_1",
            "H4_BELOW_1", "S5_E2_cond", "E1_route", "E2_route", "CODEX_route_class", "CODEX_route_H4b", "all_three", "any_one",
            "H4c_rej_v3test_v4graph"]
    rng = np.random.default_rng(V3.SIM_SEED)          # same seed and same draw sequence as c3_power_v3.stage_power
    fixed = {}
    for sname, s in scen.items():
        for K in range(V3.K_MIN_EVAL, V3.K_CAP + 1):
            cnt = {k: 0 for k in keys}
            for _ in range(V3.NSIM):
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
                p1, m1 = V3._sr_p(v1 - V3.VPR_BAR, "greater")
                p2, m2 = V3._sr_p(v2_ - V3.VPR_BAR, "greater")
                p3, m3 = V3._sr_p(dd - V3.SEPI_DFR, "greater")
                p4b, m4 = V3._sr_p(rg - V3.BAR_4B, "less")
                p4a, _ = V3._sr_p(rg - V3.BAR_4A, "less")
                p4c = max(sign_p_less(rt)[0], sign_p_less(rgg)[0])
                p4c_v3 = max(V3._sr_p(rt, "less")[0], V3._sr_p(rgg, "less")[0])
                rej, _, _ = graphical_holm(dict(H1=p1, H2=p2, H3=p3, H4b=p4b, H4a=p4a, H4c=p4c))
                rej_v3t, _, _ = graphical_holm(dict(H1=p1, H2=p2, H3=p3, H4b=p4b, H4a=p4a, H4c=p4c_v3))
                c1 = V3._classes(v1, V3.VPR_BAR, "H1" in rej, m1)
                c2 = V3._classes(v2_, V3.VPR_BAR, "H2" in rej, m2)
                c3 = V3._classes(dd, V3.SEPI_DFR, "H3" in rej, m3)
                c4 = V3._h4_class(rg, rej, m4)
                b5 = SE.hl_interval(e5, 0.90)
                s5ok = b5["est"] >= V3.S5_BAR_E2 and b5["lo"] > 0
                h4ok = c4 in ("BELOW_2", "BELOW_1")
                e1 = K >= V3.K_DECIDER and h4ok and c3 == "SUPPORT" and c2 == "SUPPORT" and c1 != "REFUTE"
                e2 = K >= V3.K_DECIDER and c1 == "SUPPORT" and c2 == "SUPPORT" and c3 == "SUPPORT" and s5ok and h4ok
                cx = c1 == "SUPPORT" and h4ok
                vals = dict(H1_SUPPORT=c1 == "SUPPORT", H1_REFUTE=c1 == "REFUTE", H2_SUPPORT=c2 == "SUPPORT",
                            H3_SUPPORT=c3 == "SUPPORT", H4b_rej="H4b" in rej, H4a_rej="H4a" in rej, H4c_rej="H4c" in rej,
                            H4_BELOW_2_or_1=h4ok, H4_BELOW_1=c4 == "BELOW_1", S5_E2_cond=s5ok, E1_route=e1, E2_route=e2,
                            CODEX_route_class=cx, CODEX_route_H4b=c1 == "SUPPORT" and "H4b" in rej,
                            all_three=e1 and e2 and cx, any_one=e1 or e2 or cx, H4c_rej_v3test_v4graph="H4c" in rej_v3t)
                for k in keys:
                    cnt[k] += bool(vals[k])
            fixed[f"{sname}_K{K}"] = {k: v / V3.NSIM for k, v in cnt.items()}
            print(sname, K, {k: round(v, 3) for k, v in fixed[f"{sname}_K{K}"].items()}, flush=True)
    yields = {"y10": 0.10, "y15": 0.15, "y20": 0.20, "y25": 0.25}
    kinfo, expected = {}, {}
    for yn, y in yields.items():
        pk = _kdist_binom(y)
        kinfo[yn] = dict(yield_=y, model="binomial", **_kinfo(pk), pmf={str(k): float(pk[k]) for k in range(len(pk))})
        for sname in scen:
            expected[f"{sname}_{yn}"] = {k: float(sum(pk[K] * fixed[f"{sname}_K{K}"][k] for K in range(V3.K_MIN_EVAL, V3.K_CAP + 1)))
                                         for k in keys}
    for yn, y in (("y25", 0.25), ("y15", 0.15)):
        pk = _kdist_betabinom(y, 0.10)
        kinfo[f"{yn}_betabinom_icc0.10"] = dict(yield_=y, model="beta-binomial, intra-class correlation 0.10", **_kinfo(pk))
    # comparison with v3 (same draws): differences per cell
    v3p = V3._load(V3.OUT)["power"]
    diff = {}
    for cell, d in fixed.items():
        for k in ("H1_SUPPORT", "H2_SUPPORT", "H3_SUPPORT", "H4b_rej", "H4a_rej", "H4c_rej", "E1_route", "E2_route", "CODEX_route_class"):
            diff.setdefault(k, []).append(d[k] - v3p["fixed_K"][cell][k])
    g2 = dict(max_abs_diff_H4b_rej_vs_class_fixedK=max(abs(d["H4b_rej"] - d["H4_BELOW_2_or_1"]) for d in fixed.values()),
              argmax_cell=max(fixed, key=lambda c: abs(fixed[c]["H4b_rej"] - fixed[c]["H4_BELOW_2_or_1"])),
              max_abs_diff_expected=max(abs(d["H4b_rej"] - d["H4_BELOW_2_or_1"]) for d in expected.values()))
    out = dict(method="as c3_power_v3.stage_power (same seed, same draw sequence) with graph v4 and the H4c sign test "
                      "(zeros not favourable, all usable tables); fixed-K cells K = 7..20, 2,000 draws each",
               seed=V3.SIM_SEED, k_distribution=kinfo, expected_over_K=expected, fixed_K=fixed,
               change_vs_v3_fixedK=dict({k: dict(min=float(min(v)), max=float(max(v))) for k, v in diff.items()}),
               G2_share_rule_effect=g2)
    OUT_POW.write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    print(json.dumps(dict(k=kinfo and {k: {kk: vv for kk, vv in v.items() if kk != "pmf"} for k, v in kinfo.items()},
                          change=out["change_vs_v3_fixedK"], g2=g2), indent=1, default=float))


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("fwer", "all"):
        stage_fwer()
    if stage in ("power", "all"):
        stage_power()
