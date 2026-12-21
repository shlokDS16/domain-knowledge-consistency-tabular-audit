"""Analysis of the C02 main study (plan s3-s5, s10.1-s10.9, red-team F1-F10). Reads runs/<id>/results/*.json, writes
analysis.json and ANALYSIS.md. Every verdict word comes from verdicts.verdict(); every threshold from constants.py.

Result rows (tidy, written by the runner): table, seed, arm, feature, metric, value. Metrics used here: 'vpr' (per documented feature,
pooled over the 5 folds) and 'loss' (arm level, pooled over folds on the shared probe rows). Extra arms read when present:
  A1_ne_default, A1_rs1, A1_rs2   E6 (F1);  A1_41   41-point grid;  A4_K64/A6_K64/A17_K64 not used for verdicts (K=64 given as numbers).
No p-value is computed for HDI (estimation only, s10.1).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import constants as K  # noqa: E402
import stats_exact as SE  # noqa: E402
import verdicts as V  # noqa: E402

SEEDS = K.TIER_A_SEEDS


# --------------------------------------------------------------------------------------------------------------------
# table-level values (plan s4 line 146 and 150), with the missing-arm rule F8
# --------------------------------------------------------------------------------------------------------------------
def load_rows(run_dir):
    import pandas as pd
    rows = []
    for p in sorted((Path(run_dir) / "results").glob("*.json")):
        js = json.loads(p.read_text(encoding="utf-8"))
        rows += js.get("rows", [])
    return pd.DataFrame(rows, columns=["table", "seed", "arm", "feature", "metric", "value"]) if rows else \
        pd.DataFrame(columns=["table", "seed", "arm", "feature", "metric", "value"])


def _has_all_seeds(sub, seeds):
    return all(len(sub[(sub.seed == s) & sub.value.notna()]) > 0 for s in seeds)


def table_vpr(df, arm, tables, features=None, seeds=SEEDS):
    """VPR per table: for each documented feature the mean over the seeds, then the median over the features (plan s4 line 146).
    A table needs every seed (F8: seeds are never averaged over fewer than three). Returns (dict table->value, dropped list)."""
    out, dropped = {}, []
    for t in tables:
        sub = df[(df.table == t) & (df.arm == arm) & (df.metric == "vpr")]
        if features is not None:
            sub = sub[sub.feature.isin(features.get(t, []))]
        sub = sub[sub.seed.isin(list(seeds))]   # AM-11: average only the requested seeds (before, every seed present entered the mean)
        missing = [s for s in seeds if not _has_all_seeds(sub, [s])]
        if missing:
            dropped.append(dict(table=t, arm=arm, seeds=missing))
            continue
        per_feat = sub.groupby("feature").value.mean().dropna()
        if len(per_feat) == 0:   # no auditable feature (flat-row exclusion): treated as dropped (D5)
            dropped.append(dict(table=t, arm=arm, seeds=[]))
            continue
        out[t] = float(np.median(per_feat.values))
    return out, dropped


def table_loss_ratio(df, num_arm, den_arms, tables, seeds=SEEDS, drop_arm_for=None):
    """d_t = mean over seeds of log(L_num / min_k L_den_k) (plan s4 line 150; H2b: den = A4, A6, A17). Every arm in the contrast must have
    completed every seed (F8), except A17 where `drop_arm_for[table]` lists arms removed from the minimum by the documented-error rule only
    (never by a MEMCAP, never by loss). Returns (dict, dropped list of dict(table, arm, seed))."""
    out, dropped = {}, []
    drop_arm_for = drop_arm_for or {}
    for t in tables:
        den = [a for a in den_arms if a not in drop_arm_for.get(t, [])]
        miss = []
        ls = {}
        for a in [num_arm] + den:
            for s in seeds:
                v = df[(df.table == t) & (df.arm == a) & (df.seed == s) & (df.metric == "loss") & df.value.notna()].value
                if len(v) == 0:
                    miss.append(dict(table=t, arm=a, seed=s))
                else:
                    ls[(a, s)] = float(v.iloc[0])
        if miss:
            dropped += miss
            continue
        out[t] = float(np.mean([np.log(ls[(num_arm, s)] / min(ls[(a, s)] for a in den)) for s in seeds]))
    return out, dropped


def seed_sd_of_table_values(per_seed):
    """Seed SD of a table-level value, printed beside a price verdict when above 0.5 % (plan s4 line 163)."""
    return float(np.median([np.std(v, ddof=1) for v in per_seed.values() if len(v) > 1])) if per_seed else float("nan")


def rs_sd(vpr_by_state):
    """F1: median over tables of the SD of the table VPR across random_state draws. vpr_by_state: table -> list of VPR."""
    sds = [np.std(v, ddof=1) for v in vpr_by_state.values() if len(v) > 1]
    return float(np.median(sds)) if sds else float("nan")


def substitute_tolerance(primary_vals, alt_vals, floors, thr=1e-4):
    """F5: tables whose jitter floor exceeds 1e-4 of range take their VPR at 10 x floor; all others keep the primary value."""
    return {t: (alt_vals[t] if (floors.get(t, 0) > thr and t in alt_vals) else v) for t, v in primary_vals.items()}


# --------------------------------------------------------------------------------------------------------------------
# estimates and tests
# --------------------------------------------------------------------------------------------------------------------
def estimate(vals, null=0.0, alternative=None, count_above=None):
    """HL estimate + exact interval (+ exact signed-rank p of vals - null when `alternative` is given). vals: dict table -> value."""
    x = np.array(list(vals.values()), float)
    ci = SE.hl_interval(x, K.CI_LEVEL)
    out = dict(est=ci["est"], lo=ci["lo"], hi=ci["hi"], coverage=ci["coverage"], m=int(len(x)))
    if alternative:
        t = SE.signed_rank_exact(x, alternative, null)
        out.update(p=t["p"], m_nonzero=t["m"], n_zero_dropped=t["n_dropped"], min_p=t["min_p"])
    if count_above is not None:
        out["n_above"] = int(np.sum(x > count_above))
    return out


def subset(vals, keep=None, drop=()):
    return {t: v for t, v in vals.items() if (keep is None or t in keep) and t not in drop}


def sens_estimate(hyp, vals, null):
    return estimate(vals, null, None, count_above=(K.VPR_ANCHOR if hyp == "H1" else None))


def sign_counts(vals, null):
    x = np.array(list(vals.values()), float) - null
    return dict(above=int((x > 0).sum()), below=int((x < 0).sum()), zero=int((x == 0).sum()), m=int(len(x)))


def adverse_imputation(hyp, vals, prim_est, dropped_tables):
    """10.13 / D4: H2b dropped table d = max(+0.01, largest d among completed); H1 dropped table VPR = 0; H1c dropped table d with the sign
    opposite to the primary HL median and magnitude = largest |d| among completed (primary median exactly 0: both signs run, the one
    whose HL median is farther from the primary is used). Returns the estimate dict of the imputed set (est, lo, hi, coverage, m)."""
    x = list(vals.values())
    if hyp == "H2b":
        fill = [max(K.PRICE_MARGIN, max(x))]
    elif hyp == "H1":
        fill = [0.0]
    else:
        mag = max(abs(v) for v in x)
        fill = [-mag, mag] if prim_est == 0 else [(-1 if prim_est > 0 else 1) * mag]
    best = None
    for f in fill:
        v = dict(vals)
        for t in dropped_tables:
            v[f"imputed_{t}"] = f
        e = estimate(v, 0.0)
        if best is None or abs(e["est"] - prim_est) > abs(best["est"] - prim_est):
            best = e
    best["dropped"] = list(dropped_tables)
    return best


def analyze(data, meta):
    """data: dict with per-table dicts
         'H1' (VPR A1), 'A3_vpr', 'H1c' (VPR A1 - VPR A3), 'H2b', 'HDI' (I), and optional
         'H1_e6' (default-ensemble VPR A1 at seed 0; a table without an E6 run is simply absent and counts as not above 0.05),
         'H1_seed0' (primary seed-0 VPR, printed beside E6; D9), 'H1_tol' / 'H1c_tol' (values at 1e-2), 'H1_alt' / 'H1c_alt' (D7 vectors
         with 10 x floor for high-floor tables), 'H2b_minA4A6', 'H1_rs' (table -> VPR over random_state), 'dropped' (dict hyp -> list of
         dict(table, ...); F8), 'k64' (dict med16, med64).
       meta: dict(class_of={table: 'D'|'B'}, capped=[tables], terms_restricted=[...]).
       Returns the full result dict."""
    cls = meta["class_of"]
    tabs = {h: data[h] for h in ("H1", "H1c", "H2b", "HDI") if h in data}
    res = dict(hypotheses={}, sensitivities={}, family={}, notes=[])
    null = {"H1": K.VPR_ANCHOR, "H1c": 0.0, "H2b": 0.0, "HDI": 0.0}
    alt = {"H1": "greater", "H1c": "two-sided", "H2b": "less"}
    prim = {}
    for h, v in tabs.items():
        prim[h] = estimate(v, null[h], alt.get(h), count_above=(K.VPR_ANCHOR if h == "H1" else None))
    fam = [h for h in K.CONFIRMATORY_FAMILY if h in prim]
    attain = {h: prim[h]["m_nonzero"] >= V.min_m_attainable(h) for h in fam}      # D5: per test, 6 one-sided / 7 two-sided
    holm = SE.holm({h: prim[h]["p"] for h in fam}) if fam else {}                  # family never re-sized after outcomes (D5)
    res["family"] = dict(members=fam, attainable=attain, holm=holm,
                         thresholds=[round(K.ALPHA / (len(fam) - i), 4) for i in range(len(fam))] if fam else [],
                         m_nonzero={h: prim[h]["m_nonzero"] for h in fam})
    for h in fam:
        if not attain[h]:
            res["notes"].append(f"{h}: m={prim[h]['m_nonzero']} non-zero tables < {V.min_m_attainable(h)}: estimation only")
    for h in prim:
        prim[h]["holm_reject"] = bool(holm.get(h, {}).get("reject", False)) and attain.get(h, False)

    def bundle(h, v):
        out, s = {}, {}
        for name in K.SENS_WITHOUT:
            s["without_" + name] = subset(v, drop=(name,))
        s["leave_one_out"] = {f"loo_{t}": subset(v, drop=(t,)) for t in v}
        s["D_only"] = subset(v, keep=[t for t in v if cls.get(t) == "D"])
        s["B_only"] = subset(v, keep=[t for t in v if cls.get(t) == "B"])
        s["without_terms_restricted"] = subset(v, drop=tuple(meta.get("terms_restricted", [])))   # F10, descriptive
        if h == "H2b" and meta.get("capped") is not None:
            s["uncapped_only"] = subset(v, drop=tuple(meta["capped"]))                              # F6 / D8, descriptive
        for name, vv in s.items():
            if name == "leave_one_out":
                out[name] = {k: sens_estimate(h, x, null[h]) for k, x in vv.items()}
            elif name == "uncapped_only" and len(vv) < 6:
                out[name] = dict(sign_counts=sign_counts(vv, null[h]), m=len(vv))             # D8: fewer than 6 -> sign counts only
            elif len(vv):
                out[name] = dict(sens_estimate(h, vv, null[h]), sign_counts=sign_counts(vv, null[h]))
        return out
    for h, v in tabs.items():
        sens = bundle(h, v)
        if h == "H1" and "H1_tol" in data:
            sens["tol_1e-2"] = sens_estimate(h, data["H1_tol"], null[h])
        if h == "H1c" and "H1c_tol" in data:
            sens["tol_1e-2"] = sens_estimate(h, data["H1c_tol"], null[h])
        if h == "H2b" and "H2b_minA4A6" in data:
            sens["minA4A6"] = sens_estimate(h, data["H2b_minA4A6"], null[h])
        res["sensitivities"][h] = sens
    # ---- D4 adverse imputation (a member whenever a table was dropped from that contrast) ----
    imp = {}
    for h in ("H1", "H1c", "H2b"):
        dl = data.get("dropped", {}).get(h, []) if isinstance(data.get("dropped"), dict) else []
        drops = sorted({d["table"] for d in dl})
        if h in tabs and drops:
            imp[h] = adverse_imputation(h, tabs[h], prim[h]["est"], drops)
    res["imputation_sensitivity"] = imp
    s_names = {"H1": ["without_46929", "without_46919", "without_UCI-304", "tol_1e-2"],
               "H1c": ["without_46929", "without_46919", "without_UCI-304", "tol_1e-2"],
               "H2b": ["without_46929", "without_46919", "without_UCI-304", "minA4A6"]}
    # ---- plan s10.18: residual-violation qualifier (H2b, wording only) from A2's table-level E1b(a) rate; S3 strata by k (descriptive) ----
    residual = None
    if "A2_e1b" in data and len(data["A2_e1b"]):
        residual = hl_est(list(data["A2_e1b"].values()))
        res["A2_e1b_table_median_HL"] = residual
    if "H2b" in tabs and "k_of" in data:
        res["S3_k_strata"] = k_strata(tabs["H2b"], data["k_of"])
    for h in prim:
        sens = res["sensitivities"][h]
        conc = {n: {k: sens[n][k] for k in ("est", "lo", "hi")} for n in s_names.get(h, []) if n in sens and "est" in sens[n]}
        strata = {"B": dict(est=sens["B_only"]["est"])} if "B_only" in sens and "est" in sens["B_only"] else None
        alts = None
        if h in ("H1", "H1c") and f"{h}_alt" in data:
            alts = [estimate(data[f"{h}_alt"], null[h], alt[h], count_above=(K.VPR_ANCHOR if h == "H1" else None))]
        e6 = None
        if h == "H1" and "H1_e6" in data:
            x = np.array(list(data["H1_e6"].values()), float)
            e6 = dict(estimate(data["H1_e6"], K.VPR_ANCHOR, None), n_above=int((x > K.VPR_ANCHOR).sum()))   # missing tables absent = not above
            e6["m"] = prim["H1"]["m"]
            if "H1_seed0" in data:
                e6["primary_seed0_median"] = float(np.median(list(data["H1_seed0"].values())))              # D9
        v = V.verdict(h, prim[h], attainable=attain.get(h, True), e6=e6, strata=strata, concordance=conc,
                      k64=data.get("k64") if h == "H2b" else None, alt_tolerance=alts, imputation=imp.get(h),
                      residual=residual if h == "H2b" else None)
        extra = {}
        if h == "H1" and "H1_rs" in data:
            extra["random_state_sd"] = rs_sd(data["H1_rs"])   # prints only; never enters a rule (D9)
        if h == "H1c":
            n3 = int(np.sum(np.array(list(data["A3_vpr"].values())) > K.VPR_ANCHOR)) if "A3_vpr" in data else None
            extra["lgbm_above_0.05"] = n3
            extra["title_wording"] = ("tabular learners" if (n3 or 0) >= V.h1c_title_min(prim[h]["m"])
                                      else "tabular foundation models and boosted trees")
        res["hypotheses"][h] = dict(primary=prim[h], verdict=v, e6=e6, **extra)
    res["dropped"] = data.get("dropped", {})
    return res


def k_strata(h2b, k_of):
    """S3 (plan s10.18), descriptive only, no interaction test: H2b table values d by stratum of k (1, 2, >= 3): m, median, HL median
    (m >= 2) and sign counts."""
    out = {}
    for name, ok in (("k=1", lambda k: k == 1), ("k=2", lambda k: k == 2), ("k>=3", lambda k: k >= 3)):
        v = {t: d for t, d in h2b.items() if t in k_of and ok(k_of[t])}
        if not v:
            out[name] = dict(m=0)
            continue
        x = np.array(list(v.values()), float)
        out[name] = dict(m=len(v), median=float(np.median(x)), hl=(hl_est(x) if len(x) >= 2 else float(x[0])), sign_counts=sign_counts(v, 0.0),
                         tables=sorted(v))
    return out


def to_markdown(res):
    L = ["# C02 main analysis", ""]
    f = res["family"]
    L.append(f"Family {f['members']}, m (non-zero) {f['m_nonzero']}, attainable {f['attainable']}, Holm thresholds {f['thresholds']}")
    for h, r in res["hypotheses"].items():
        p, v = r["primary"], r["verdict"]
        pp = f", p={p['p']:.4g} (m={p['m_nonzero']}, zeros dropped {p['n_zero_dropped']})" if "p" in p else " (no p-value: estimation only)"
        L.append(f"- {h}: HL {p['est']:.4f} [{p['lo']:.4f}, {p['hi']:.4f}] exact coverage {p['coverage']*100:.1f}%{pp} -> {v['label']} "
                 f"(base {v['base_word']}; {'; '.join(v['reasons']) or 'no flags'})")
        if "random_state_sd" in r:
            L.append(f"  random_state SD of table VPR: {r['random_state_sd']:.4f}")
        if r.get("e6") and "primary_seed0_median" in r["e6"]:
            L.append(f"  primary seed-0 median VPR {r['e6']['primary_seed0_median']:.4f} beside default-ensemble median {r['e6']['est']:.4f}")
    if "A2_e1b_table_median_HL" in res:
        L.append(f"A2 table-level HL median E1b(a) rate: {res['A2_e1b_table_median_HL']:.4f} (residual-violation qualifier above 0.01; H2b wording only)")
    if "S3_k_strata" in res:
        L.append("S3 H2b d by k stratum (descriptive, no interaction test):")
        for n, e in res["S3_k_strata"].items():
            L.append(f"  {n}: m={e['m']}" + (f", median {e['median']:.4f}, HL {e['hl']:.4f}, below 0 on {e['sign_counts']['below']} of {e['m']}" if e["m"] else ""))
    L.append("")
    L.append("Sensitivities (descriptive except the closed set S):")
    for h, s in res["sensitivities"].items():
        for n, e in s.items():
            if n == "leave_one_out" or "est" not in e:
                continue
            L.append(f"  {h} {n}: {e['est']:.4f} [{e['lo']:.4f}, {e['hi']:.4f}] m={e['m']} coverage {e['coverage']*100:.1f}%")
    return "\n".join(L)


# --------------------------------------------------------------------------------------------------------------------
# wiring of the exploratory and rule inputs from result rows and saved curves (S15 pre-freeze, MAIN_CODE_REPORT line 81)
# --------------------------------------------------------------------------------------------------------------------
CURVE_ITEM = {"A1": "tfm_grid", "A3": "gbdt_lgb"}   # item whose results/<unit>.curves.npz holds the base-arm grid curves of that arm
SIGNS = {}   # (table, feature) -> +1 / -1, filled by build_data from the sign file


def hl_est(x):
    """Hodges-Lehmann point estimate: median of the Walsh averages (i <= j)."""
    x = np.asarray(list(x), float)
    return float(np.median([(x[i] + x[j]) / 2.0 for i in range(len(x)) for j in range(i, len(x))]))


def load_curves(run, table, seed, arm):
    """{feature: [(grid, curve) per fold]} of the base arm `arm` from results/<table>__s<seed>__<item>.curves.npz; None when the file is absent."""
    p = Path(run) / "results" / f"{table}__s{seed}__{CURVE_ITEM[arm]}.curves.npz"
    if not p.is_file():
        return None
    z = np.load(p)
    acc = {}
    for k in z.files:
        parts = k.split("__")
        if parts[0] != arm or parts[-1] != "x":
            continue
        name, fold = "__".join(parts[1:-2]), parts[-2]
        acc.setdefault(name, {})[fold] = (z[k], z["__".join(parts[:-1] + ["f"])])
    return {n: [v[f] for f in sorted(v)] for n, v in acc.items()}


def read_floor_json(run, table):
    p = Path(run) / "floors" / f"{table}.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None


def vpr_from_curves(run, table, arm, tol, floor_abs, seeds=SEEDS):
    """Table VPR of `arm` recomputed from the saved grid curves at tolerance `tol` and the flat-row floor `floor_abs` (the A1 floor, applied to
    A1 and A3 alike, plan s10.12). Same rule as table_vpr: pool folds, mean over seeds per feature, median over features; None when a seed's
    curves are missing or no feature is auditable."""
    from endpoints import curve_vpr
    per = {}
    for sd in seeds:
        cv = load_curves(run, table, sd, arm)
        if cv is None:
            return None
        got = 0
        for name, parts in cv.items():
            pairs = viol = 0
            for xg, F in parts:
                m = curve_vpr(xg, F, SIGNS.get((table, name), 1), tol, flat_abs_floor=floor_abs)
                pairs += m["pairs"]
                viol += m["viol_pairs"]
            if pairs:
                per.setdefault(name, []).append(viol / pairs)
                got += 1
        if not got:
            return None
    return float(np.median([np.mean(v) for v in per.values()])) if per else None


def k64_medians(df, tabs, a17_unsupported=()):
    """Plan s10.16 (D3): tier A seed 0, tables where A4, A6 and A17 completed both budgets (A17 left out of both minima on the documented
    A17-unsupported tables, as in the primary H2b [interpretation]); HL median of d = log(L_A2 / min native loss) at K = 16 and at K = 64."""
    def L(t, a):
        v = df[(df.table == t) & (df.arm == a) & (df.seed == 0) & (df.metric == "loss") & df.value.notna()].value
        return float(v.iloc[0]) if len(v) else None
    d16, d64 = {}, {}
    for t in tabs:
        den = [a for a in ("A4", "A6", "A17") if not (a == "A17" and t in a17_unsupported)]
        l2, x16, x64 = L(t, "A2"), [L(t, a) for a in den], [L(t, a + "_K64") for a in den]
        if l2 is None or any(v is None for v in x16 + x64):
            continue
        d16[t], d64[t] = float(np.log(l2 / min(x16))), float(np.log(l2 / min(x64)))
    if not d16:
        return None
    return dict(med16=hl_est(d16.values()), med64=hl_est(d64.values()), m=len(d16), tables=sorted(d16))


def build_data(df, run, cfg, sign_rows=None):
    """All inputs of analyze() from the result rows and the saved curves (nothing is read from outside runs/<id>/ except the config and the
    sign file). Primary H1 / A3_vpr / H1c come from the rows; where the curves and the A1 floor of a table exist they are recomputed with the
    A1 floor on both arms so the flat set is identical (H1c paired, s10.12). E6: H1_e6 (A1_ne_default seed 0), H1_rs (A1 seed 0, A1_rs1, A1_rs2),
    H1_seed0. K64: k64. Tolerance 1e-2: H1_tol, H1c_tol. 10 x floor on tables whose floor exceeds 1e-4: H1_alt, H1c_alt."""
    from roster import tier_a_tables
    tabs = [t for t, _ in tier_a_tables(cfg)]
    for r in sign_rows or []:
        SIGNS[(str(r["table_id"]), r["feature"])] = 1 if str(r["sign"]).strip() in ("+", "1", "+1") else -1
    h1, d1 = table_vpr(df, "A1", tabs)
    a3, d3 = table_vpr(df, "A3", tabs)
    floors = {t: read_floor_json(run, t) for t in tabs}
    for t in tabs:   # flat-set recomputation: the A1 floor applied to A1 and A3 alike, from the saved curves
        fl = floors[t]
        if fl is None:
            continue
        r1 = vpr_from_curves(run, t, "A1", K.E1_TOLERANCE, fl["floor_abs_p99"])
        r3 = vpr_from_curves(run, t, "A3", K.E1_TOLERANCE, fl["floor_abs_p99"])
        if r1 is not None and t in h1:
            h1[t] = r1
        if r3 is not None and t in a3:
            a3[t] = r3
    h1c = {t: h1[t] - a3[t] for t in h1 if t in a3}
    h2b, d2 = table_loss_ratio(df, "A2", ["A4", "A6", "A17"], tabs, drop_arm_for={t: ["A17"] for t in cfg.get("a17_unsupported_tables", [])})
    h2b46, _ = table_loss_ratio(df, "A2", ["A4", "A6"], tabs)
    data = dict(H1=h1, A3_vpr=a3, H1c=h1c, H2b=h2b, H2b_minA4A6=h2b46, dropped=dict(H1=d1, H1c=d1 + d3, H2b=d2))
    e1b = {}   # A2 E1b(a) rate per table (seed 0, tables with k >= 2 where it is defined)
    for t in tabs:
        sub = df[(df.table == t) & (df.arm == "A2") & (df.metric == "e1b_rate") & (df.seed == 0)].value.dropna()
        if len(sub):
            e1b[t] = float(sub.mean())
    if e1b:
        data["A2_e1b"] = e1b
    if sign_rows:   # k per tier-A table = number of VERIFIED rows, capped at MAX_CONSTRAINED_FEATURES (s2 line 100)
        data["k_of"] = {t: min(sum(1 for r in sign_rows if str(r["table_id"]) == t and str(r.get("verdict", "")).upper() == "VERIFIED"),
                               K.MAX_CONSTRAINED_FEATURES) for t in tabs}
    e6, _ = table_vpr(df, "A1_ne_default", tabs, seeds=(0,))     # E6 (F1, D9): a table without an E6 run is simply absent
    if e6:
        data["H1_e6"] = e6
    s0, _ = table_vpr(df, "A1", tabs, seeds=(0,))
    if s0:
        data["H1_seed0"] = s0
    r1v, _ = table_vpr(df, "A1_rs1", tabs, seeds=(0,))
    r2v, _ = table_vpr(df, "A1_rs2", tabs, seeds=(0,))
    rs = {t: [s0[t], r1v[t], r2v[t]] for t in tabs if t in s0 and t in r1v and t in r2v}
    if rs:
        data["H1_rs"] = rs
    k = k64_medians(df, tabs, cfg.get("a17_unsupported_tables", []))
    if k:
        data["k64"] = k
    tol1, tol1c, alt1, alt1c = {}, {}, {}, {}
    high = {t: floors[t] for t in tabs if floors[t] is not None and floors[t]["floor_rel_p99"] > K.JITTER_FLOOR_FLAG}
    for t in h1:
        fa = floors[t]["floor_abs_p99"] if floors[t] else None
        v1 = vpr_from_curves(run, t, "A1", K.E1_TOLERANCE_SENS[1], fa)
        v3 = vpr_from_curves(run, t, "A3", K.E1_TOLERANCE_SENS[1], fa) if t in a3 else None
        if v1 is not None:
            tol1[t] = v1
            if v3 is not None:
                tol1c[t] = v1 - v3
        if t in high:
            u1 = vpr_from_curves(run, t, "A1", high[t]["tol_10x"], fa)
            u3 = vpr_from_curves(run, t, "A3", high[t]["tol_10x"], fa) if t in a3 else None
            if u1 is not None:
                alt1[t] = u1
                if u3 is not None:
                    alt1c[t] = u1 - u3
    if tol1:
        data["H1_tol"] = {t: tol1.get(t, h1[t]) for t in h1}        # a table without curves keeps its primary value
    if tol1c:
        data["H1c_tol"] = {t: tol1c.get(t, h1c[t]) for t in h1c}
    if high:
        rel = {t: (floors[t]["floor_rel_p99"] if floors[t] else 0.0) for t in h1}
        data["H1_alt"] = substitute_tolerance(h1, alt1, rel)
        data["H1c_alt"] = substitute_tolerance(h1c, alt1c, rel)
    return data


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--config", default=str(HERE / "main_config.json"))
    a = ap.parse_args(argv)
    from roster import load_config, tier_a_tables
    cfg = load_config(a.config)
    df = load_rows(a.run)
    cls = dict(tier_a_tables(cfg))
    import csv
    sf = Path(cfg["sign_file"]) if Path(cfg["sign_file"]).is_absolute() else HERE.parents[2] / cfg["sign_file"]
    sign_rows = list(csv.DictReader(open(sf, encoding="utf-8"))) if sf.is_file() else []
    data = build_data(df, a.run, cfg, sign_rows)
    tmf = Path(__file__).resolve().parents[3] / cfg.get("table_meta_file", "")
    capped = json.loads(tmf.read_text(encoding="utf-8")).get("capped_tables") if tmf.is_file() else None
    res = analyze(data, dict(class_of=cls, terms_restricted=["46929", "42192", "46932"], capped=capped))
    Path(a.run, "analysis.json").write_text(json.dumps(res, indent=1, default=float), encoding="utf-8")
    Path(a.run, "ANALYSIS.md").write_text(to_markdown(res), encoding="utf-8")
    print(to_markdown(res))


if __name__ == "__main__":
    main()
