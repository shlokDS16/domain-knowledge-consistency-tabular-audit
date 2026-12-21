"""Secondary and exploratory quantities of the C02 main study (plan research/revamp/topic/C02_HELDOUT_PLAN.md s3, s4, s5, s10;
audits/STAT_SIGNOFF_S20.md finding F-2). Reads runs/<id>/results/*.json (same loader as analyze_main), writes secondary.json and SECONDARY.md.

Everything here is labelled `exploratory` or `secondary` (estimation only): no Holm slot, no verdict word. Exact Hodges-Lehmann intervals come
from analyze_main.estimate / stats_exact; the F8 missing-arm rule (every arm of a contrast needs a finite value on every seed of its tier, else the
table is dropped from that quantity and listed) is analyze_main.table_loss_ratio / table_vpr, or `combo` below, which applies the same rule to
contrasts of more than two cells. Tier B is the 15 evaluable tables of DV-TB2 (spambase 44 and fps_benchmark 44992 are excluded from the design,
research/revamp/reports/DEVIATIONS_POST_C02.md; they are not missing-arm drops and nothing is imputed for them).
Quantities the plan names but the stored results cannot support are listed under `not_implemented` with the reason.

AM-10 (staged): works on any run directory (`--run`, e.g. the frozen runs/C02-main or the AM-11 overlay runs/C02-am11-overlay) and writes to `--out`
(default: the run directory); it refuses to overwrite an existing secondary.json / SECONDARY.md unless `--overwrite` is given, so a frozen run's outputs are
never touched by accident. Every seed-0 table value goes through analyze_main.table_vpr, which since AM-11 (D0029) averages only the requested seeds. The E7 block
(simulated monotone truth) reads results/SIM__s0__e7_sim.json of the run (or `--e7-file`) and records which file it read. Output carries a `provenance` block.
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import analyze_main as AM  # noqa: E402
import constants as K  # noqa: E402

SEEDS = K.TIER_A_SEEDS
TIER_B_EXCLUDED = ("44", "44992")        # DV-TB2 (owner decision 2026-11-21)
PLAN = "C02_HELDOUT_PLAN.md"
ONE_PCT, TWO_PCT, EQUIV_03 = 0.01, 0.02, 0.003   # s4 line 166 (price words), s4 line 167 (A15b/A5 and A2/A8a equivalence, +-0.3% of loss)

# H2 ranking families (s4 line 162): (repair arm, unconstrained base arm of the price E2, s3 line 141)
FAMILIES = {
    "TabPFN/TabICLv2": [("A2", "A1"), ("A8a", "A1"), ("A15a", "A1"), ("A13r_pava", "A13")],
    "LightGBM": [("A5", "A3"), ("A8b", "A3"), ("A15b", "A3"), ("A4", "A3")],
    "other": [("A6", "A6u"), ("A17", "A17u"), ("A9", "A9u"), ("A9m", "A9u")],
}
OWN_COLUMN = [("A16a_a01", "A1"), ("A16a_a05", "A1"), ("A16b_a01", "A3"), ("A16b_a05", "A3")]   # s4 line 162: A16 ranked in its own column
STUDENT = ("A22", "A21")                  # s4 line 162: A22 listed beside A2; its constraint price is T1 against T0 (s3 line 141, s2.2)
NO_BASE = ("A10", "A11a", "A11b", "A11c", "A11d")   # no unconstrained same-library base is named for these in s3 line 141


# --------------------------------------------------------------------------------------------------------------------
# generic helpers
# --------------------------------------------------------------------------------------------------------------------
def metric_index(df, metric):
    """(table, arm, seed) -> first finite value of `metric` (same 'first finite row' choice as analyze_main.table_loss_ratio)."""
    sub = df[(df.metric == metric) & df.value.notna()]
    out = {}
    for t, a, s, v in zip(sub.table, sub.arm, sub.seed, sub.value):
        out.setdefault((str(t), a, int(s)), float(v))
    return out


def combo(idx, arms, fn, tables, seeds=SEEDS):
    """Table value = mean over `seeds` of fn({arm: value}); F8: a table lacking a finite value of any arm on any seed is dropped and listed.
    Returns (dict table -> value, dropped list of dict(table, arm, seed), dict table -> per-seed values)."""
    out, dropped, per_seed = {}, [], {}
    for t in tables:
        miss = [dict(table=t, arm=a, seed=s) for s in seeds for a in arms if (t, a, s) not in idx]
        if miss:
            dropped += miss
            continue
        vals = [fn({a: idx[(t, a, s)] for a in arms}) for s in seeds]
        out[t] = float(np.mean(vals))
        per_seed[t] = vals
    return out, dropped, per_seed


def log_ratio(num, den):
    return lambda L: math.log(L[num] / L[den])


def summ(vals, null=0.0, alternative=None, count_above=None, per_seed=None, dropped=None):
    """Estimate block of a table-level quantity: exact HL interval (analyze_main.estimate), sign counts, the values, seed SD, dropped tables."""
    out = dict(m=len(vals))
    if vals:
        out.update(AM.estimate(vals, null, alternative, count_above))
        out["sign_counts"] = AM.sign_counts(vals, null)
        out["values"] = {t: float(v) for t, v in sorted(vals.items())}
    if per_seed:
        out["seed_sd_median"] = AM.seed_sd_of_table_values(per_seed)
        out["seed_sd_above_0.005"] = bool(out["seed_sd_median"] > K.SEED_SD_PRINT)
    if dropped:
        out["dropped"] = dropped
    return out


def table_mean(df, arm, metric, tables, seeds=None):
    """Table -> mean of the finite `metric` rows of `arm` over the given seeds (all seeds present when None)."""
    sub = df[(df.arm == arm) & (df.metric == metric) & df.value.notna() & df.table.isin(list(tables))]
    if seeds is not None:
        sub = sub[sub.seed.isin(list(seeds))]
    return {str(t): float(v) for t, v in sub.groupby("table").value.mean().items()}


def feature_median(df, arm, metric, tables, seeds):
    """Table value of a per-feature metric by the VPR rule (mean over seeds per feature, median over features; analyze_main.table_vpr)."""
    d = df[df.metric == metric].copy()
    d["metric"] = "vpr"
    return AM.table_vpr(d, arm, list(tables), seeds=tuple(seeds))


def section(title, plan_ref, label, items=None, note=None):
    return dict(title=title, plan_ref=plan_ref, label=label, items=items or {}, note=note)


# --------------------------------------------------------------------------------------------------------------------
# blocks
# --------------------------------------------------------------------------------------------------------------------
def block_tier_b(df, idx, tabs_b, null_h1=K.VPR_ANCHOR):
    """Tier B (s5 line 182; s10.5 line 295-296; s10.20 item 5): seed 0 only, estimates with exact intervals, no test, no Holm family."""
    s0 = (0,)
    h1, d1 = AM.table_vpr(df, "A1", tabs_b, seeds=s0)
    a3, d3 = AM.table_vpr(df, "A3", tabs_b, seeds=s0)
    h1c = {t: h1[t] - a3[t] for t in h1 if t in a3}
    h2b, d2 = AM.table_loss_ratio(df, "A2", ["A4", "A6", "A17"], tabs_b, seeds=s0)
    pi, dp, _ = combo(idx, ["A2", "A1"], lambda L: L["A2"] / L["A1"] - 1.0, tabs_b, s0)
    items = {
        "H1-analogue VPR(A1), count above 0.05": summ(h1, null_h1, None, K.VPR_ANCHOR, dropped=d1),
        "VPR(A3)": summ(a3, null_h1, None, K.VPR_ANCHOR, dropped=d3),
        "H1c-analogue VPR(A1)-VPR(A3)": summ(h1c),
        "H2b-analogue log(L_A2 / min(L_A4, L_A6, L_A17))": summ(h2b, dropped=d2),
        "E2 price Pi of A2 against A1": summ(pi, dropped=dp),
    }
    return section("Tier B exploratory estimates (15 evaluable tables, seed 0)", f"{PLAN} s5 line 182; s10.5 line 295; s10.20 item 5 (line 380); DV-TB2",
                   "exploratory", items,
                   "Signs of tier B are not verified. VPR is the engine's own per-arm value (A1 and A3 flat sets are not recomputed on a common floor, "
                   "unlike tier A). No p-value, no verdict word. Excluded by DV-TB2: " + ", ".join(TIER_B_EXCLUDED) + ".")


def block_h2a(df, idx, tabs):
    d, dr, ps = combo(idx, ["A5", "A4"], log_ratio("A5", "A4"), tabs)
    e = summ(d, 0.0, "less", None, ps, dr)
    if d:
        e["cond_hl_lt_0_and_p_lt_0.05"] = bool(e["est"] < 0 and e["p"] < 0.05)
        e["cond_hl_gt_0.01_and_lo_gt_0"] = bool(e["est"] > K.PRICE_MARGIN and e["lo"] > 0)
    v5, _ = AM.table_vpr(df, "A5", tabs, seeds=(0,))
    v4, _ = AM.table_vpr(df, "A4", tabs, seeds=(0,))
    beside = {"E1 table VPR of A5 (seed 0)": summ(v5), "E1 table VPR of A4 (seed 0)": summ(v4)}
    return section("H2a: A5 (LightGBM + grid PAVA) against A4 (native LightGBM), log loss ratio", f"{PLAN} s4 line 163, s2 / s10.1", "exploratory",
                   dict({"d = mean over seeds of log(L_A5 / L_A4), one-sided exact p of d < 0 (unadjusted)": e}, **beside),
                   "No Holm slot since the OI-022 merge. Conditions are the plan's arithmetic checks, not a verdict.")


def block_factorial(idx, tabs):
    """HDI (estimation only, s10.1 line 253-255, s4 line 172, s10.8), S, D1, distillation gain, constraint prices, R0 against A3 (s10.8)."""
    items = {}

    def add(name, arms, fn, seeds=SEEDS, null=0.0, alternative=None):
        v, dr, ps = combo(idx, arms, fn, tabs, seeds)
        items[name] = summ(v, null, alternative, None, ps, dr)
        return items[name]

    i = add("HDI: I = [log L(A22) - log L(A21)] - [log L(R1) - log L(R0)] (T1,T0,R1,R0), no p-value (estimation only)",
            ["A22", "A21", "R1", "R0"], lambda L: (math.log(L["A22"]) - math.log(L["A21"])) - (math.log(L["R1"]) - math.log(L["R0"])))
    if i["m"]:
        i["cond_hl_gt_0.01_and_lo_gt_0"] = bool(i["est"] > K.PRICE_MARGIN and i["lo"] > 0)
    add("S = log L(A22) - log L(A24) (T1 against G1, TFM specificity), one-sided exact p of S < 0 (unadjusted)", ["A22", "A24"],
        log_ratio("A22", "A24"), alternative="less")
    d1 = add("D1 = log L(A22) - log L(A2) (student against TabPFN + grid PAVA)", ["A22", "A2"], log_ratio("A22", "A2"))
    if d1["m"]:
        d1["upper_exp_minus_1"] = math.expm1(d1["hi"])
        d1["upper_le_1pct"] = bool(math.expm1(d1["hi"]) <= ONE_PCT)
    add("distillation gain log L(A21) - log L(R0) (T0 against R0)", ["A21", "R0"], log_ratio("A21", "R0"))
    add("constraint price, raw labels: log L(R1) - log L(R0)", ["R1", "R0"], log_ratio("R1", "R0"))
    add("constraint price, TFM teacher labels: log L(A22) - log L(A21)", ["A22", "A21"], log_ratio("A22", "A21"))
    add("constraint price, CatBoost teacher labels: log L(A24) - log L(A23)", ["A24", "A23"], log_ratio("A24", "A23"))
    add("protocol diagnostic: log L(R0) - log L(A3) (hold-out tuned R0 against CV tuned A3)", ["R0", "A3"], log_ratio("R0", "A3"))
    add("protocol diagnostic: log L(R1) - log L(A4) (hold-out tuned R1 against CV tuned A4)", ["R1", "A4"], log_ratio("R1", "A4"))
    # E9 no-augmentation ablation (s3 line 144, s4 line 172): T0n, T1n at tier A seed 0, same R cells
    idx_n = dict(idx)
    for (t, a, s), v in list(idx.items()):
        if a == "T1n":
            idx_n[(t, "A22n", s)] = v
        if a == "T0n":
            idx_n[(t, "A21n", s)] = v
    v, dr, ps = combo(idx_n, ["A22n", "A21n", "R1", "R0"],
                      lambda L: (math.log(L["A22n"]) - math.log(L["A21n"])) - (math.log(L["R1"]) - math.log(L["R0"])), tabs, (0,))
    items["E9 ablation without augmentation: I_n with T1n, T0n (seed 0)"] = summ(v, 0.0, None, None, None, dr)
    return section("Distillation factorial: HDI, S, D1, gain, constraint prices", f"{PLAN} s3 line 144; s4 lines 167 and 172; s10.1; s10.8 (line 316)",
                   "exploratory", items,
                   "HDI is estimation only (K2, s10.1): no p-value and no Holm slot. R0 and R1 are hold-out tuned (s10.8), not A3 and A4. "
                   "Table value = mean over 3 seeds (seed 0 for the ablation).")


def price_block(idx, tabs, pairs):
    out = {}
    for arm, base in pairs:
        v, dr, ps = combo(idx, [arm, base], lambda L, a=arm, b=base: L[a] / L[b] - 1.0, tabs)
        out[arm] = dict(base=base, prices=v, dropped=dr, per_seed=ps)
    return out


def rank_family(prices):
    """Mean rank of price (1 = cheapest) and number of tables where each arm is cheapest, over the tables where every arm has a price."""
    from scipy.stats import rankdata
    arms = list(prices)
    common = sorted(set.intersection(*[set(p) for p in prices.values()])) if arms else []
    if not common:
        return dict(m=0)
    M = np.array([[prices[a][t] for a in arms] for t in common])
    R = np.apply_along_axis(rankdata, 1, M)
    cheapest = (M == M.min(axis=1, keepdims=True)).sum(axis=0)
    return dict(m=len(common), tables=common,
                arms={a: dict(mean_rank=float(R[:, i].mean()), n_cheapest=int(cheapest[i])) for i, a in enumerate(arms)})


def zero_violation(df, arm, tabs):
    """s3 line 140: zero-violation on a table = E1 VPR exactly 0 and E1b(a) at most 1 % (E1b(a) defined for k >= 2 only). Seed 0."""
    v, _ = AM.table_vpr(df, arm, tabs, seeds=(0,))
    e = table_mean(df, arm, "e1b_rate", tabs, seeds=(0,))
    zv = [t for t, x in v.items() if x == 0.0 and (t not in e or e[t] <= 0.01)]
    return dict(m_vpr=len(v), n_vpr_zero=int(sum(1 for x in v.values() if x == 0.0)), m_e1b=len(e),
                n_e1b_le_1pct=int(sum(1 for x in e.values() if x <= 0.01)), n_zero_violation=len(zv), vpr_median=(float(np.median(list(v.values()))) if v else None))


def block_h2_ranking(df, idx, tabs):
    """s4 line 162: per repair HL median price with exact interval, mean rank, tables where cheapest, zero-violation count. E4 is not available."""
    items = {}
    for fam, pairs in FAMILIES.items():
        pb = price_block(idx, tabs, pairs)
        rk = rank_family({a: b["prices"] for a, b in pb.items()})
        fam_items = {}
        for a, b in pb.items():
            e = summ(b["prices"], 0.0, None, None, b["per_seed"], b["dropped"])
            e["base"] = b["base"]
            e["rank"] = rk.get("arms", {}).get(a)
            e["zero_violation"] = zero_violation(df, a, tabs)
            fam_items[a] = e
        items[fam] = dict(arms=fam_items, ranked_tables=rk.get("tables"), m_common=rk["m"])
    own = {}
    for arm, base in OWN_COLUMN:
        pb = price_block(idx, tabs, [(arm, base)])[arm]
        e = summ(pb["prices"], 0.0, None, None, pb["per_seed"], pb["dropped"])
        e["base"] = base
        own[arm] = e
    items["A16 (tolerance-based, own column, not ranked against the others)"] = dict(arms=own)
    sb = price_block(idx, tabs, [STUDENT])["A22"]
    e = summ(sb["prices"], 0.0, None, None, sb["per_seed"], sb["dropped"])
    e["base"] = "A21 (constraint price T1 against T0, s2.2)"
    e["zero_violation"] = zero_violation(df, "A22", tabs)
    items["student A22 (listed beside A2)"] = dict(arms={"A22": e})
    return section("H2 ranking table: price Pi = mean over seeds of L_repair / L_base - 1", f"{PLAN} s3 line 141; s4 line 162",
                   "exploratory", items,
                   "No price is defined for " + ", ".join(NO_BASE) + " (no unconstrained same-library base is named in s3 line 141); their loss against A4 is in the "
                   "contrasts block. E4 (predict-time multiple) is not available in the stored results.")


def block_price_level(idx, tabs):
    """s4 line 166: median Pi of A2 with exact interval; the plan's price lines are reported as arithmetic checks, not as words."""
    pb = price_block(idx, tabs, [("A2", "A1")])["A2"]
    e = summ(pb["prices"], 0.0, None, None, pb["per_seed"], pb["dropped"])
    if e["m"]:
        e["upper_le_0.01"] = bool(e["hi"] <= ONE_PCT)
        e["lower_gt_0.02"] = bool(e["lo"] > TWO_PCT)
    return section("Price level of A2 (E2): Pi = L_A2 / L_A1 - 1", f"{PLAN} s3 line 141; s4 line 166", "secondary",
                   {"median Pi of A2 (HL) with exact 95% interval": e},
                   "The seed SD of the table value is printed when above 0.5% (s4 line 166). The tables dropped by the F8 rule are listed.")


def pair_contrasts(df, idx, tabs, k_of):
    """Exploratory contrasts of s4 line 167 as table-level log loss ratios (mean over seeds, F8)."""
    items = {}

    def add(name, num, den, tbs, seeds=SEEDS, equiv=False):
        v, dr = AM.table_loss_ratio(df, num, [den], tbs, seeds=seeds)
        e = summ(v, 0.0, None, None, None, dr)
        if e["m"] and equiv:
            e["equiv_within_0.3pct"] = bool(math.expm1(e["lo"]) >= -EQUIV_03 and math.expm1(e["hi"]) <= EQUIV_03)
        items[name] = e
        return e
    add("A13r (TabICLv2 + PAVA) against A2", "A13r_pava", "A2", tabs)
    for a, b in itertools.combinations(["A4", "A6", "A9", "A9m", "A17"], 2):
        add(f"{a} against {b}", a, b, tabs)
    for a in ("A11a", "A11b", "A11c", "A11d"):
        add(f"{a} (monotone net / lattice) against A4, seed 0", a, "A4", tabs, (0,))
    add("A15b against A5, all tier-A tables", "A15b", "A5", tabs, equiv=True)
    k2 = [t for t in tabs if k_of.get(t, 1) >= 2]
    add("A15b against A5, tables with k >= 2", "A15b", "A5", k2, equiv=True)
    add("A5 against A15b, tables with k >= 2 (the plan's listing; the sign-reversed contrast above)", "A5", "A15b", k2, equiv=True)
    add("A2 against A4", "A2", "A4", tabs)
    add("A2 against A6", "A2", "A6", tabs)
    e = add("A2 against A8a (rearrangement against grid PAVA)", "A2", "A8a", tabs, equiv=True)
    rel, dr, _ = combo(idx, ["A2", "A8a"], lambda L: L["A2"] / L["A8a"] - 1.0, tabs)
    if rel:
        e["median_relative_loss_difference"] = float(np.median(list(rel.values())))
        e["abs_median_below_0.003"] = bool(abs(e["median_relative_loss_difference"]) < EQUIV_03)
    add("A2 against A15a (the TabPFN family)", "A2", "A15a", tabs)
    add("A8b against A5", "A8b", "A5", tabs)
    return section("Exploratory loss contrasts (log L_first / L_second)", f"{PLAN} s4 line 167", "exploratory", items,
                   "No adjustment. 'equiv_within_0.3pct' (only A15b/A5 and A2/A8a, the contrasts the plan words this way): the exact interval, converted to a loss ratio, lies within +-0.3% (s4 line 167).")


def block_secondary(df, data, tabs, tabs_b, task_of):
    """s3 line 146 and s5 line 183: violation mass, tier A against B, classification against regression, feature-wise heterogeneity."""
    items = {}
    for arm in ("A1", "A3"):
        mass, md = feature_median(df, arm, "vpr_mass", tabs, SEEDS)
        items[f"violation mass (share of range), table value, {arm}, tier A"] = summ(mass, dropped=md or None)
        massb, mdb = feature_median(df, arm, "vpr_mass", tabs_b, (0,))
        items[f"violation mass, {arm}, tier B seed 0"] = summ(massb, dropped=mdb or None)
    items["tier A against tier B, VPR(A1): descriptive, no interaction test"] = dict(
        tier_A=summ(data.get("H1", {}), K.VPR_ANCHOR, None, K.VPR_ANCHOR),
        tier_B=summ(AM.table_vpr(df, "A1", tabs_b, seeds=(0,))[0], K.VPR_ANCHOR, None, K.VPR_ANCHOR))
    for h, label in (("H1", "VPR(A1)"), ("H1c", "VPR(A1) - VPR(A3)"), ("H2b", "log(L_A2 / min native)")):
        vals = data.get(h, {})
        split = {}
        for tk in ("reg", "clf"):
            sub = {t: v for t, v in vals.items() if task_of.get(t) == tk}
            split[tk] = summ(sub, K.VPR_ANCHOR if h == "H1" else 0.0, None, K.VPR_ANCHOR if h == "H1" else None)
        items[f"{label} by task (descriptive, no interaction test)"] = split
    het = {}
    for arm in ("A1", "A3"):
        sub = df[(df.arm == arm) & (df.metric == "vpr") & df.value.notna() & df.table.isin(tabs)]
        pf = sub.groupby(["table", "feature"]).value.mean()
        het[arm] = {str(t): dict(n_features=int(len(g)), min=float(g.min()), median=float(g.median()), max=float(g.max()))
                    for t, g in pf.groupby(level=0)}
    items["feature-wise heterogeneity: per table, min / median / max over documented features of the seed-mean VPR (tier A)"] = het
    return section("Secondary endpoints", f"{PLAN} s3 line 146 (secondary), s5 line 183", "secondary", items,
                   "Not computable from the stored results: rows with any violation, wrong-sign cost per family (see not_implemented).")


def block_e1_sensitivities(df, run, tabs, data):
    """41-point grid agreement (s3 line 135 (iv)) and tolerance 1e-6 (s3 line 135, s10.9). The (i) marginal grid, (ii) density rule and (iii) 20 or
    100 neighbours were not run (no arm in the results)."""
    items = {}
    v41, _ = AM.table_vpr(df, "A1_41", tabs, seeds=(0,))
    v21, _ = AM.table_vpr(df, "A1", tabs, seeds=(0,))
    common = sorted(set(v41) & set(v21))
    if common:
        diff = np.array([v41[t] - v21[t] for t in common])
        items["41-point against 21-point grid, A1 seed 0, tables with both"] = dict(
            m=len(common), tables=common, mean_abs_difference=float(np.abs(diff).mean()), mean_signed_difference=float(diff.mean()),
            mean_abs_within_0_01=bool(np.abs(diff).mean() <= 0.01), values={t: dict(g41=v41[t], g21=v21[t]) for t in common})
    if run is not None:
        h1, h1c = {}, {}
        for t in data.get("H1", {}):
            fl = AM.read_floor_json(run, t)
            fa = fl["floor_abs_p99"] if fl else None
            a = AM.vpr_from_curves(run, t, "A1", K.E1_TOLERANCE_SENS[0], fa)
            b = AM.vpr_from_curves(run, t, "A3", K.E1_TOLERANCE_SENS[0], fa)
            if a is not None:
                h1[t] = a
                if b is not None:
                    h1c[t] = a - b
        items["tolerance 1e-6: H1 table VPR(A1), count above 0.05"] = summ(h1, K.VPR_ANCHOR, None, K.VPR_ANCHOR)
        items["tolerance 1e-6: H1c VPR(A1) - VPR(A3)"] = summ(h1c)
    return section("E1 sensitivities that the stored results support", f"{PLAN} s3 line 135 (iv); s10.9 line 289", "secondary", items,
                   "Tolerance 1e-2 is already in analysis.json (sensitivity tol_1e-2).")


def block_e5(df, tabs):
    """s3 line 139 (E5): VPR and violation mass against n_train, A1 / A3 / A13, tier A seed 0; 'full' is the seed-0 primary arm."""
    out = {}
    for base, label in (("A1", "TabPFN"), ("A13", "TabICLv2"), ("A3", "LightGBM")):
        arms = [(f"{base}_n{n}", n) for n in K.E5_N_TRAIN] + [(base, "full")]
        per = {}
        for arm, n in arms:
            v, _ = AM.table_vpr(df, arm, tabs, seeds=(0,))
            mass, _ = feature_median(df, arm, "vpr_mass", tabs, (0,))
            per[str(n)] = (v, mass)
        common = sorted(set.intersection(*[set(p[0]) for p in per.values()])) if per else []
        out[label] = dict(
            m_common=len(common), tables=common,
            by_n={n: dict(m=len(p[0]), median_vpr_all=(float(np.median(list(p[0].values()))) if p[0] else None),
                          median_vpr_common=(float(np.median([p[0][t] for t in common])) if common else None),
                          median_mass_common=(float(np.median([p[1][t] for t in common if t in p[1]])) if common and any(t in p[1] for t in common) else None))
                  for n, p in per.items()})
    return section("E5 context size: VPR against n_train", f"{PLAN} s3 line 139", "exploratory", {"E5": out},
                   "Pre-stated expectation, not a hypothesis. Table value = VPR rule of s4 line 156 at seed 0; 'common' = tables with every n.")


def e7_arm(arm):
    """'A1_n300' -> ('A1', 300); None when the arm name has no _n<digits> suffix."""
    m = re.fullmatch(r"(.+)_n(\d+)", str(arm))
    return (m.group(1), int(m.group(2))) if m else None


def block_e7(sim_rows, source=None):
    """s3 line 139 (E7): VPR of a truly monotone truth (floor of estimator noise) by model and n_train; rows of results/SIM__s0__e7_sim.json.
    Per arm (model_n<n_train>): per-repeat VPR (rows of the same repeat averaged), summary over repeats, mean violation mass and mean loss per repeat;
    non-finite values are counted, never imputed; a repeat count different from constants.E7_REPEATS is flagged in the item and in the note."""
    if not sim_rows:
        return None
    by, mass, loss, bad = {}, {}, {}, {}
    for r in sim_rows:
        try:
            v = float(r.get("value", float("nan")))
        except (TypeError, ValueError):
            v = float("nan")
        arm, rep_, met = r.get("arm"), int(r.get("repeat", 0)), r.get("metric")
        tgt = {"vpr": by, "vpr_mass": mass, "loss": loss}.get(met)
        if tgt is None:
            continue
        if not math.isfinite(v):
            bad[arm] = bad.get(arm, 0) + 1
            continue
        tgt.setdefault(arm, {}).setdefault(rep_, []).append(v)

    def order(kv):
        ma = e7_arm(kv[0])
        return (ma[0], ma[1]) if ma else (str(kv[0]), 0)

    summary, off = {}, []
    for arm, reps in sorted(by.items(), key=order):
        x = np.array([np.mean(v) for _, v in sorted(reps.items())])
        ma = e7_arm(arm)
        summary[arm] = dict(model=(ma[0] if ma else None), n_train=(ma[1] if ma else None), repeats=int(len(x)), repeats_expected=int(K.E7_REPEATS),
                            mean=float(x.mean()), median=float(np.median(x)), q05=float(np.quantile(x, .05)), q95=float(np.quantile(x, .95)), max=float(x.max()),
                            n_repeats_with_violation=int((x > 0).sum()), n_nonfinite_rows_dropped=int(bad.get(arm, 0)))
        if arm in mass:
            summary[arm]["mass_mean"] = float(np.mean([np.mean(v) for v in mass[arm].values()]))
        if arm in loss:
            summary[arm]["loss_mean"] = float(np.mean([np.mean(v) for v in loss[arm].values()]))
        if len(x) != int(K.E7_REPEATS):
            off.append(arm)
    note = "y = tanh(2 x1) + noise, one constrained feature; per-repeat VPR averaged over folds. Descriptive floor for a truly monotone truth; no test, no verdict word."
    if off:
        note += " Repeat count differs from constants.E7_REPEATS for: " + ", ".join(off) + "."
    if source:
        note += f" Source file: {source}."
    return section("E7 simulated monotone truth: VPR by n_train (the estimator-noise floor)", f"{PLAN} s3 line 139; constants.E7_REPEATS", "exploratory",
                   {"E7": summary}, note)


def block_e10(df, tabs):
    """s3 line 145 (E10): VPR on the in-support path and on the pure counterfactual path for the constrained models, tier A seed 0."""
    items = {}
    vals = {}
    for arm in ("A4", "A6", "A17", "A9", "A9m", "A11a", "A11b", "A11c", "A11d", "A22"):
        ins, _ = feature_median(df, arm, "e10_vpr_insupport", tabs, (0,))
        cf, _ = feature_median(df, arm, "e10_vpr_counterfactual", tabs, (0,))
        vals[arm] = (ins, cf)
        items[arm] = dict(in_support=summ(ins), counterfactual=summ(cf))
    both = sorted(set(vals["A9"][0]) & set(vals["A9m"][0]))
    if both:
        items["A9 against A9m, in-support VPR difference (A9 - A9m): the direct test of the plan, descriptive"] = summ({t: vals["A9"][0][t] - vals["A9m"][0][t] for t in both})
    bothc = sorted(set(vals["A9"][1]) & set(vals["A9m"][1]))
    if bothc:
        items["A9 against A9m, counterfactual VPR difference (A9 - A9m), descriptive"] = summ({t: vals["A9"][1][t] - vals["A9m"][1][t] for t in bothc})
    return section("E10 ceteris-paribus probe", f"{PLAN} s3 line 145", "exploratory", items,
                   "A table has a value only where the e10_cp unit produced a finite VPR.")


def block_e1b(df, tabs):
    """s3 lines 138, 140: E1b(a) rate, diagonal (b) and pairwise grid (c) per arm; harness unit test (A4, A6, A17, A10, A22 exactly 0)."""
    arms = sorted(a for a in set(df[df.metric == "e1b_rate"].arm) if "_K64" not in a and "_n" not in a)
    items = {}
    for a in arms:
        e = table_mean(df, a, "e1b_rate", tabs)
        if e:
            s = summ(e)
            s["n_le_1pct"] = int(sum(1 for x in e.values() if x <= 0.01))
            items[f"E1b(a) rate {a}"] = s
    for metric, label in (("e1b_diag_vpr", "E1b(b) diagonal-path VPR"), ("e1b_grid_rate", "E1b(c) pairwise-grid rate")):
        for a in sorted(set(df[df.metric == metric].arm)):
            e = table_mean(df, a, metric, tabs)
            if e:
                items[f"{label} {a}"] = summ(e)
    unit = {}
    for a in ("A4", "A6", "A17", "A10", "A22"):
        v = df[(df.arm == a) & (df.metric == "vpr") & df.value.notna() & df.table.isin(tabs)].value
        e = df[(df.arm == a) & (df.metric == "e1b_rate") & df.value.notna() & df.table.isin(tabs)].value
        unit[a] = dict(max_vpr=(float(v.max()) if len(v) else None), n_vpr_nonzero=int((v > 0).sum()), max_e1b=(float(e.max()) if len(e) else None),
                       n_e1b_nonzero=int((e > 0).sum()))
    items["harness unit test: arms that must give exactly 0 (s3 lines 138 and 140), tier A rows"] = unit
    return section("E1b joint monotonicity", f"{PLAN} s3 lines 138 and 140; s10.18 (line 351)", "exploratory", items,
                   "Per-table mean of the stored rows (A1 and natives 3 seeds where run; repaired arms at k >= 2 seed 0 by s10.18). No test, no verdict word.")


def block_checks(df, tabs):
    """S2 nested against additive A2 (s10.18 line 352), A15 reference stability (s10.20 item 3, line 376)."""
    items = {}
    sub = df[(df.arm == "A2-nest") & df.table.isin(tabs)]
    items["S2 nested A2 against additive A2, k = 2 tables, seed 0"] = {
        str(t): {m: float(g[g.metric == m].value.mean()) for m in ("median_abs_diff_share", "rel_loss_diff", "loss_s2") if (g.metric == m).any()}
        for t, g in sub.groupby("table")}
    a15 = {}
    ref_tabs = sorted(set(AM.table_vpr(df, "A15a_ref1", tabs, seeds=(0,))[0]) | set(table_mean(df, "A15a_ref1", "loss", tabs, seeds=(0,))))
    for tag in ("A15a", "A15a_ref1", "A15a_ref2"):
        v, _ = AM.table_vpr(df, tag, ref_tabs, seeds=(0,))
        lo = table_mean(df, tag, "loss", ref_tabs, seeds=(0,))
        a15[tag] = dict(vpr=v, loss=lo)
    items["A15a reference-draw stability, 5 smallest tier-A tables, seed 0 (main draw beside two alternatives)"] = a15
    return section("Pre-set checks S2 and A15 reference stability", f"{PLAN} line 352 (S2); line 376", "exploratory", items,
                   "A relative loss difference above 0.5% is stated in one sentence in the paper (line 352); no decision rule.")


def block_h2b_beside(df, idx, tabs, data):
    """s10.18 estimand (line 350) and s10.19 (line 354): A2 E1 VPR and E1b(a) beside each table's d; A2 loss on all probe rows, loss inside the node
    range, share outside (the s10.19 descriptive quantities); non-finite A2 loss is flagged, not repaired."""
    h2b = data.get("H2b", {})
    v2, _ = AM.table_vpr(df, "A2", tabs, seeds=(0,))
    e2 = table_mean(df, "A2", "e1b_rate", tabs, seeds=(0,))
    rows = {}
    for t in tabs:
        ls = [idx.get((t, "A2", s)) for s in SEEDS]
        inside = table_mean(df, "A2", "loss_inside", [t])
        outside = table_mean(df, "A2", "outside_share", [t])
        rows[t] = dict(d=h2b.get(t), in_h2b=t in h2b, a2_vpr_seed0=v2.get(t), a2_e1b_seed0=e2.get(t),
                       a2_loss_all_rows_finite_seeds=int(sum(1 for x in ls if x is not None)), a2_loss_inside=inside.get(t), a2_outside_share=outside.get(t))
    return section("H2b beside-quantities: A2 VPR, E1b(a), loss on all rows, loss inside the node range, share outside", f"{PLAN} line 350; line 354 (s10.19)",
                   "secondary", {"per table": rows},
                   "a2_loss_all_rows_finite_seeds below 3 means the A2 loss is non-finite on a seed (F8 drop from H2b); see SECONDARY_AND_NAN_S20.md for the cause.")


def block_floors(run, tabs, tabs_b):
    """s10.12 (line 331): jitter floor per table, context only."""
    if run is None:
        return None
    out = {}
    for t in list(tabs) + list(tabs_b):
        fl = AM.read_floor_json(run, t)
        if fl:
            out[t] = dict(floor_rel_p99=fl.get("floor_rel_p99"), tier="A" if t in tabs else "B", above_1e_4=bool(fl.get("floor_rel_p99", 0) > K.JITTER_FLOOR_FLAG))
    return section("Numeric jitter floor per table (context)", f"{PLAN} line 331; s10.9", "secondary", {"floors": out})


NOT_IMPLEMENTED = [
    dict(quantity="E4 predict-time multiple per repair", plan_ref=f"{PLAN} s3 line 143; s4 line 162 and 168", reason="no timing metric or E4 unit in the stored results"),
    dict(quantity="E3 and H3 admission check (documented, stress, flipped units)", plan_ref=f"{PLAN} s3 line 142; s4 H3", reason="dropped by small cut c1 (s10.5); no rows"),
    dict(quantity="E1 sensitivities (i) marginal grid, (ii) density rule, (iii) 20 and 100 neighbours, logit scale", plan_ref=f"{PLAN} s3 lines 135 and 137",
         reason="no arm for them in the results"),
    dict(quantity="Rows with any violation; wrong-sign cost per family", plan_ref=f"{PLAN} s3 line 146", reason="needs row-level probe output and flipped-sign runs; not stored"),
    dict(quantity="E9 ablations: in-sample teacher labels, EBM-monotone and Lipschitz student, teacher A13", plan_ref=f"{PLAN} s3 line 144", reason="no arms in the results (only T0n and T1n exist)"),
    dict(quantity="Price of A10, A11a-A11d (no same-library unconstrained base)", plan_ref=f"{PLAN} s3 line 141", reason="the plan names no base; their loss against A4 is reported"),
    dict(quantity="Selected tuned hyper-parameters / A19, A20, A18 floor contrasts", plan_ref=f"{PLAN} s4 line 162", reason="the plan defines no quantity for them beyond the H2 table"),
]


# --------------------------------------------------------------------------------------------------------------------
def compute(df, cfg, data, run=None, sim_rows=None, task_of=None, e7_source=None):
    """All sections. data: analyze_main.build_data output (H1, H1c, H2b, k_of, ...)."""
    from roster import tier_a_tables, tier_b_tables
    tabs = [t for t, _ in tier_a_tables(cfg)]
    tabs_b = [t for t in tier_b_tables(cfg) if t not in TIER_B_EXCLUDED]
    task_of = task_of or {}
    k_of = data.get("k_of", {})
    idx = metric_index(df, "loss")
    secs = [block_tier_b(df, idx, tabs_b), block_h2a(df, idx, tabs), block_factorial(idx, tabs), block_price_level(idx, tabs),
            block_h2_ranking(df, idx, tabs), pair_contrasts(df, idx, tabs, k_of), block_secondary(df, data, tabs, tabs_b, task_of),
            block_e1_sensitivities(df, run, tabs, data), block_e5(df, tabs), block_e10(df, tabs), block_e1b(df, tabs), block_checks(df, tabs),
            block_h2b_beside(df, idx, tabs, data), block_floors(run, tabs, tabs_b)]
    e7 = block_e7(sim_rows, e7_source)
    secs = [s for s in secs + [e7] if s]
    ni = list(NOT_IMPLEMENTED)
    if e7 is None:
        ni.append(dict(quantity="E7 simulation summary", plan_ref=f"{PLAN} s3 line 139", reason="results/SIM__s0__e7_sim.json not found for this run"))
    return dict(sections=secs, not_implemented=ni, tier_a_tables=tabs, tier_b_tables=tabs_b, tier_b_excluded=list(TIER_B_EXCLUDED),
                note="Every item is exploratory or secondary: no Holm slot, no verdict word. F8 drops are listed per item.")


# --------------------------------------------------------------------------------------------------------------------
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, float)):
        return None if not math.isfinite(float(o)) else float(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.bool_):
        return bool(o)
    return o


def fmt_est(e):
    s = f"HL {e['est']:.4f} [{e['lo']:.4f}, {e['hi']:.4f}] (exact coverage {e['coverage'] * 100:.1f}%), m={e['m']}"
    if "p" in e:
        s += f", exact p={e['p']:.4g} (unadjusted)"
    if "n_above" in e:
        s += f", above 0.05 on {e['n_above']}"
    sc = e.get("sign_counts")
    if sc:
        s += f", above/below 0: {sc['above']}/{sc['below']}"
    for k in ("seed_sd_median", ):
        if k in e and e[k] == e[k]:
            s += f", seed SD {e[k]:.4f}"
    flags = [f"{k}={v}" for k, v in e.items() if k.startswith(("cond_", "upper_", "lower_", "equiv_", "abs_median"))]
    if flags:
        s += "; " + ", ".join(flags)
    if e.get("dropped"):
        s += "; dropped (F8): " + ", ".join(sorted({d["table"] if isinstance(d, dict) else str(d) for d in e["dropped"]}))
    return s


def render(o, indent=0):
    pad = "  " * indent
    L = []
    if isinstance(o, dict) and "est" in o and "lo" in o:
        return [pad + fmt_est(o)]
    if isinstance(o, dict) and o.get("m") == 0 and "est" not in o:
        return [pad + "m=0 (no table has every arm on every seed)" + (("; dropped (F8): " + ", ".join(sorted({d['table'] for d in o['dropped']}))) if o.get("dropped") else "")]
    if isinstance(o, dict) and indent > 0 and o and all(not isinstance(v, (dict, list)) for v in o.values()):
        return [pad + "; ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in o.items())]
    if isinstance(o, dict):
        for k, v in o.items():
            if k in ("values", "tables", "dropped", "per_seed", "ranked_tables"):
                continue
            if isinstance(v, (dict, list)):
                L.append(f"{pad}- {k}:")
                L += render(v, indent + 1)
            else:
                L.append(f"{pad}- {k}: {v:.4g}" if isinstance(v, float) else f"{pad}- {k}: {v}")
        return L
    if isinstance(o, list):
        return [pad + f"- {json.dumps(x)}" for x in o]
    return [pad + str(o)]


def to_markdown(res):
    L = ["# C02 main study: secondary and exploratory quantities", "",
         "Script analysis/revamp/main/analyze_secondary.py. Every item is exploratory or secondary (estimation only; no Holm slot, no verdict word). "
         "Plan references are lines of research/revamp/topic/C02_HELDOUT_PLAN.md. Exact Hodges-Lehmann intervals; F8 missing-arm drops are listed beside each item. "
         f"Tier B is the 15 evaluable tables (DV-TB2: {', '.join(res['tier_b_excluded'])} excluded from the design, not missing-arm drops).", ""]
    pv = res.get("provenance")
    if pv:
        L += [f"Provenance (AM-10): run {pv['run']}; E7 file {pv.get('e7_file')}; {pv['table_vpr_seed_subset']}.", ""]
    for s in res["sections"]:
        L.append(f"## {s['title']}")
        L.append(f"Label: {s['label']}. Plan: {s['plan_ref']}.")
        if s.get("note"):
            L.append(f"Note: {s['note']}")
        L.append("")
        L += render(s["items"])
        L.append("")
    L.append("## Not implemented (named in the plan, not supported by the stored results)")
    for n in res["not_implemented"]:
        L.append(f"- {n['quantity']} ({n['plan_ref']}): {n['reason']}")
    return "\n".join(L)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Secondary and exploratory quantities of a C02 run (AM-10). Writes secondary.json and SECONDARY.md.")
    ap.add_argument("--run", required=True, help="run directory holding results/ (frozen runs/C02-main or the AM-11 overlay runs/C02-am11-overlay)")
    ap.add_argument("--out", default=None, help="directory for secondary.json / SECONDARY.md (default: --run)")
    ap.add_argument("--e7-file", default=None, help="E7 result file (default: <run>/results/SIM__s0__e7_sim.json)")
    ap.add_argument("--overwrite", action="store_true", help="allow replacing an existing secondary.json / SECONDARY.md in --out (never in runs/C02-main)")
    ap.add_argument("--config", default=str(HERE / "main_config.json"))
    a = ap.parse_args(argv)
    out = Path(a.out) if a.out else Path(a.run)
    targets = [out / "secondary.json", out / "SECONDARY.md"]
    exist = [str(t) for t in targets if t.exists()]
    # AM-10 F1 (REVIEW_AM10_STAGED_S25): the frozen run's outputs are never replaced, even with --overwrite.
    if exist and out.resolve().name == "C02-main" and out.resolve().parent.name == "runs":
        raise SystemExit("refusing to write into the frozen run runs/C02-main (use another --out): " + ", ".join(exist))
    if exist and not a.overwrite:
        raise SystemExit("refusing to overwrite (use --overwrite or another --out): " + ", ".join(exist))
    from roster import load_config
    cfg = load_config(a.config)
    df = AM.load_rows(a.run)
    df["table"] = df.table.astype(str)
    sf = Path(cfg["sign_file"]) if Path(cfg["sign_file"]).is_absolute() else HERE.parents[2] / cfg["sign_file"]
    sign_rows = list(csv.DictReader(open(sf, encoding="utf-8"))) if sf.is_file() else []
    data = AM.build_data(df, a.run, cfg, sign_rows)
    tmf = HERE.parents[2] / cfg.get("table_meta_file", "")
    tm = json.loads(tmf.read_text(encoding="utf-8")).get("table_meta", {}) if tmf.is_file() else {}
    task_of = {str(t): m.get("task") for t, m in tm.items()}
    simp = Path(a.e7_file) if a.e7_file else Path(a.run) / "results" / "SIM__s0__e7_sim.json"
    sim_rows = json.loads(simp.read_text(encoding="utf-8")).get("rows") if simp.is_file() else None
    res = clean(compute(df, cfg, data, a.run, sim_rows, task_of, str(simp) if sim_rows else None))
    res["provenance"] = dict(amendment="AM-10", script="analysis/revamp/main/analyze_secondary.py", run=str(a.run), out=str(out),
                             e7_file=(str(simp) if sim_rows else None), label="secondary and exploratory: no Holm slot, no verdict word",
                             table_vpr_seed_subset="AM-11 (D0029): only the requested seeds are averaged")
    out.mkdir(parents=True, exist_ok=True)
    targets[0].write_text(json.dumps(res, indent=1), encoding="utf-8")
    md = to_markdown(res)
    targets[1].write_text(md, encoding="utf-8")
    print(md[:3000])


if __name__ == "__main__":
    main()
